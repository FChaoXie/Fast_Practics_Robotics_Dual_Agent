"""E's guarded assembly adapter. No controller or trajectory token is exposed to R."""
from dataclasses import asdict
from time import perf_counter
import numpy as np

from .monitor import current
from .toolmaking import ToolError
from .session_vision import rigid

ACTIONS = ("move_j","move_l","move_relative","rotate_relative","grip","adjust_view","look_at","stop_motion")
PHYSICAL_ACTIONS = ("move_j","move_l","grip","stop_motion")
FEEDBACK = ("get_end_pose","get_joint_velocities","get_gripper_feedback")
QUERIES = ("get_robot_state","get_joints","get_tcp","get_gripper","get_workcell","get_transform","preview_motion",*FEEDBACK)
SIM_VISION = ("measure_assembly","check_ram_edges")
VISION = ("evaluate_view","compare_views","capture_after_move",*SIM_VISION)


class Rejected(ToolError):
    """A rejected plan has not been sent for execution."""


def numeric(x,shape):
    a = np.asarray(x)
    if a.shape!=shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("invalid_numeric_target")
    return a.astype(float)


def pack(s):
    result = dict(q=s.q.tolist(),dq=None if s.dq is None else s.dq.tolist(),
                  width=s.width,base_T_tcp=None if s.base_T_tcp is None else s.base_T_tcp.tolist(),
                  stamp=s.stamp)
    if s.base_T_end is not None:
        result["base_T_end"] = s.base_T_end.tolist()
    if s.gripper is not None:
        result["gripper"] = dict(width_m=s.width, **asdict(s.gripper))
    if s.status is not None:
        result["status"] = s.status
    if s.dq_source:
        result["dq_source"] = s.dq_source
    return result


class Motion:
    def __init__(self,session,cell,enabled,access):
        self.session,self.cell,self.enabled = session,cell,enabled
        self.access = access
        self.actions = PHYSICAL_ACTIONS if access.physical else ACTIONS
        self.last = None
        self.unconfirmed = False
        self.stopped = False
        self.description = cell.describe()
        if self.description["backend"] != access.backend:
            raise ToolError("untrusted_driver")

    def register(self):
        add = self.session.registry.add
        for name in QUERIES:
            if name == "preview_motion" and not self.access.guarded:
                continue
            if name not in FEEDBACK or self.access.physical:
                add(name,getattr(self,name))
        if self.access.capture:
            add("evaluate_view",self.evaluate_view)
            add("compare_views",self.compare_views)
            if self.enabled and not self.access.physical:
                add("capture_after_move",self.capture_after_move)
            if not self.access.physical:
                from .sim_measurements import SimMeasurements
                helpers = SimMeasurements(self.session,self._array)
                for name in SIM_VISION:
                    add(name,getattr(helpers,name))
        if self.enabled:
            for name in self.actions:
                add(name,getattr(self,name))

    def _state(self,arm):
        if arm not in self.description["arms"]:
            raise Rejected("unknown_arm")
        return self.cell.state(arm)

    def get_robot_state(self,arm=None):
        if arm is not None:
            return pack(self._state(arm))
        if self.access.physical:
            return {role:pack(state) for role,state in self.cell.states().items()}
        return {role:pack(self._state(role)) for role in self.description["arms"]}

    def get_joints(self,arm):
        return self._state(arm).q.tolist()

    def get_tcp(self,arm):
        pose = self._state(arm).base_T_tcp
        if pose is None:
            raise ToolError("tcp_calibration_unavailable")
        return pose.tolist()

    def get_end_pose(self,arm):
        pose = self._state(arm).base_T_end
        if pose is None:
            raise ToolError("end_pose_unavailable")
        return pose.tolist()

    def get_joint_velocities(self,arm):
        state = self._state(arm)
        if state.dq is None:
            raise ToolError("joint_velocity_unavailable")
        return dict(dq=state.dq.tolist(),source=state.dq_source,stamp=state.stamp)

    def get_gripper_feedback(self,arm):
        state = self._state(arm)
        if state.gripper is None:
            raise ToolError("gripper_feedback_unavailable")
        return dict(width_m=state.width, **asdict(state.gripper))

    def get_gripper(self,arm):
        width = self._state(arm).width
        if width is None:
            raise ToolError("gripper_width_unavailable")
        return float(width)

    def get_workcell(self):
        info = self.cell.describe()
        info["motion_tools"] = [a for a in self.actions if self.enabled and not self.stopped and not self.unconfirmed and
            (self.session.registry.allowed is None or a in self.session.registry.allowed)]
        info["reference_frame"] = "operator_base"
        return info

    def _local_pose(self,frame,states):
        """Return (base role, base_T_frame), even for an unregistered second base."""
        info = self.description
        if frame in info["cameras"]:
            parent = info["cameras"][frame]
            mount = info["mounts"][frame]
            if mount is None:
                raise ToolError("camera_extrinsics_unavailable")
            if not parent:
                return "operator",np.array(mount)
            anchor = parent+"_"+info.get("wrist_mount_frame","tcp")
            role,pose = self._local_pose(anchor,states)
            return role,pose @ np.array(mount)
        for arm in info["arms"]:
            if frame==arm+"_base":
                return arm,np.eye(4)
            if frame in (arm+"_tcp",arm+"_end"):
                if arm not in states:
                    states[arm] = self._state(arm)
                tcp = frame.endswith("_tcp")
                t = states[arm].base_T_tcp if tcp else states[arm].base_T_end
                if t is None:
                    raise ToolError("tcp_calibration_unavailable" if tcp else "end_pose_unavailable")
                return arm,t
        raise ToolError("unknown_coordinate_frame")

    def _world(self,role,pose):
        base = self.description["arms"][role]["operator_T_base"]
        if base is None:
            raise ToolError("base_calibration_unavailable")
        return np.array(base) @ pose

    def _pose(self,frame):
        return self._world(*self._local_pose(frame,{}))

    def get_transform(self,source,target="operator_base"):
        states = {}
        if self.access.physical:
            # Sample both arms together only if both endpoints are moving frames.
            roles = {self.description["cameras"].get(f) or f.rsplit("_",1)[0]
                     for f in (source,target) if not f.endswith("_base")}
            if len(roles.intersection(self.description["arms"])) > 1:
                states = self.cell.states()
        a,x = self._local_pose(source,states)
        b,y = self._local_pose(target,states)
        if a != b:
            x,y = self._world(a,x),self._world(b,y)
        return np.linalg.solve(y,x).tolist()

    def _array(self,x,shape):
        if isinstance(x,str):
            x = self.session.artifacts.get(x,"matrix")
        return numeric(x,shape)

    def _target(self,action,arm,target,speed):
        if arm not in self.description["arms"]:
            raise ValueError("unknown_arm")
        if action=="grip":
            if arm!="operator":
                raise ValueError("observer_no_grip")
            return float(numeric(target,())),None
        if action not in ("move_j","move_l"):
            raise ValueError("unknown_motion")
        if speed is None:
            speed = .4 if action=="move_j" else .03
        speed = float(numeric(speed,()))
        if action=="move_j":
            dof = self.description["arms"][arm]["dof"]
            return self._array(target,(dof,)).tolist(),speed
        return rigid(self._array(target,(4,4))).tolist(),speed

    def _log(self,kind,**data):
        trace = current.get()
        if trace:
            trace.emit(kind,**data)

    def _run(self,action,arm,target,speed=None,preview=False):
        if self.unconfirmed or self.stopped:
            raise Rejected("motion_stop_requested")
        if not preview:
            if not self.enabled or not self.session._active:
                raise ToolError("motion_not_authorized")
            self.session.registry.resolve(action)
        start = perf_counter()
        try:
            target,speed = self._target(action,arm,target,speed)
            report = self.cell.prepare(action,arm,target,speed,preview)
        except (OSError,RuntimeError,ValueError,TypeError,OverflowError) as exc:
            self._log("preflight",name=action,arm=arm,status="rejected",error=str(exc)[:200])
            error = Rejected(str(exc)[:200])
            if not self.access.physical and action=="move_l" and "IK solution" in str(exc):
                error.candidates = self._reachable(arm,target,speed)
                self._log("ik_search",name=action,arm=arm,candidates=error.candidates)
            raise error from exc
        ticket = report.pop("ticket",None)
        self._log("preflight",name=action,**report)
        if preview:
            return report
        if not ticket or report["arm"]!=arm or report["action"]!=action or report["status"]!="previewed":
            raise ToolError("invalid_driver_preview")
        self._log("moving",name=action,arm=arm)
        try:
            self.unconfirmed = True
            receipt = pack(self.cell.commit(ticket))
        except (OSError,RuntimeError,EOFError) as exc:
            self.last = None
            self._log("motion",name=action,arm=arm,error=str(exc))
            raise ToolError("motion_interrupted: "+str(exc)) from exc
        self.last = receipt["stamp"]
        self.unconfirmed = False
        self.session.sensors.motion_stamp = self.last
        result = dict(status="completed",arm=arm,action=action,actual=receipt,
                      preflight=report,ms=round(1000*(perf_counter()-start),2),
                      requires_observation=True)
        if action=="move_j":
            result["max_error_rad"] = float(max(abs(np.array(target)-receipt["q"])))
        if action=="move_l":
            result["position_error_m"] = float(np.linalg.norm(
                np.array(target)[:3,3]-np.array(receipt["base_T_tcp"])[:3,3]))
        self._log("motion",name=action,arm=arm,ms=result["ms"],**receipt)
        return result

    def _reachable(self,arm,target,speed):
        """Search only alternative pre-approach heights. Never issue or commit tickets."""
        s = self.session
        try:
            s.registry.resolve("preview_motion")
        except ToolError:
            return []
        from .config import CONFIG
        if not CONFIG.recovery.max_recoveries:
            return []
        found = []
        for dz in (.005,-.005,.015,-.015,.035,-.035,.070,-.070):
            if self.stopped or self.unconfirmed or s._budget<=1:
                break
            pose = np.array(target,float)
            pose[2,3] += dz
            s._budget -= 1
            s.state.calls += 1
            try:
                report = self.cell.prepare("move_l",arm,pose.tolist(),speed,True)
            except (ValueError,RuntimeError) as exc:
                if "IK solution" in str(exc) or "collision" in str(exc):
                    continue
                break
            if report.get("status")=="previewed" and "ticket" not in report:
                found.append(dict(arm=arm,base_T_tcp=pose.tolist(),delta_z_m=dz,
                                  preview_only=True,requires_new_preflight=True))
            if len(found)>=2:
                break
        return found

    def preview_motion(self,action,arm,target,speed=None):
        return self._run(action,arm,target,speed,True)

    def move_j(self,arm,q,speed=.4):
        return self._run("move_j",arm,q,speed)

    def move_l(self,arm,base_T_tcp,speed=.03):
        return self._run("move_l",arm,base_T_tcp,speed)

    def grip(self,arm,width):
        return self._run("grip",arm,width)

    def move_relative(self,arm,delta_m,speed=.03):
        goal = self._state(arm).base_T_tcp.copy()
        goal[:3,3] += self._array(delta_m,(3,))
        return self.move_l(arm,goal,speed)

    def rotate_relative(self,arm,rotvec_rad,speed=.03):
        import cv2
        goal = self._state(arm).base_T_tcp.copy()
        goal[:3,:3] = cv2.Rodrigues(self._array(rotvec_rad,(3,)))[0] @ goal[:3,:3]
        return self.move_l(arm,goal,speed)

    def adjust_view(self,delta_rad,speed=.3):
        q = self._state("observer").q.copy()
        q[0] += float(numeric(delta_rad,()))
        return self.move_j("observer",q,speed)

    def look_at(self,xyz,speed=.03):
        import cv2
        camera = next(name for name,parent in self.description["cameras"].items() if parent=="observer")
        pose = self._pose(camera)
        direction = self._array(xyz,(3,)) - pose[:3,3]
        if np.linalg.norm(direction)<1e-6:
            raise Rejected("target_at_camera")
        direction /= np.linalg.norm(direction)
        axis = np.cross(pose[:3,2],direction)
        sine = np.linalg.norm(axis)
        cosine = float(pose[:3,2]@direction)
        if sine<1e-9 and cosine<0:
            raise Rejected("ambiguous_turn")
        if sine>1e-9:
            pose[:3,:3] = cv2.Rodrigues(axis*np.arctan2(sine,cosine)/sine)[0] @ pose[:3,:3]
        tcp_T_camera = self.get_transform(camera,"observer_tcp")
        goal = np.linalg.solve(self._pose("observer_base"),pose) @ np.linalg.inv(tcp_T_camera)
        return self.move_l("observer",goal,speed)

    def stop_motion(self):
        self.stopped = True
        report = self.cell.stop_motion()
        trace = current.get() or self.session.trace
        if trace:
            trace.emit("stop",name="stop_motion",status="latched", **(
                {"confirmed":report["confirmed"]} if self.access.physical else {}))
        if self.access.physical:
            return report
        return dict(status="latched",restart_required=True)

    def capture_after_move(self,cameras=None):
        if self.last is None:
            raise ToolError("no_motion_receipt")
        ids = self.session._dispatch("capture_multi",dict(cameras=cameras),{})
        if any(self.session.sensors.get_camera(f)["stamp"]<self.last for f in ids.values()):
            raise ToolError("stale_capture")
        return ids

    def evaluate_view(self,frame):
        self.session.registry.resolve("get_depth")
        self.session.registry.resolve("get_rgb")
        d = self.session.sensors.data(frame)
        return dict(valid_fraction=float((d.depth_m>0).mean()),contrast=float(d.rgb.std()),
                    stale=self.session.sensors.get_camera(frame)["stale"])

    def compare_views(self,first,second):
        a,b = self.evaluate_view(first),self.evaluate_view(second)
        return dict(first=a,second=b,valid_fraction_change=b["valid_fraction"]-a["valid_fraction"])
