"""E's guarded assembly adapter. No controller or trajectory token is exposed to R."""
from time import perf_counter
import numpy as np

from .monitor import current
from .toolmaking import ToolError
from .session_vision import rigid

ACTIONS = ("move_j","move_l","move_relative","rotate_relative","grip","adjust_view","look_at","stop_motion")
QUERIES = ("get_robot_state","get_joints","get_tcp","get_gripper","get_workcell","get_transform","preview_motion")
VISION = ("evaluate_view","compare_views","capture_after_move","measure_assembly","check_ram_edges")


class Rejected(ToolError):
    """A rejected plan has not been sent for execution."""


def numeric(x,shape):
    a = np.asarray(x)
    if a.shape!=shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("invalid_numeric_target")
    return a.astype(float)


def pack(s):
    return dict(q=s.q.tolist(),dq=s.dq.tolist(),width=float(s.width),
                base_T_tcp=s.base_T_tcp.tolist(),stamp=s.stamp)


class Motion:
    def __init__(self,session,cell,enabled):
        self.session,self.cell,self.enabled = session,cell,enabled
        self.last = None
        self.unconfirmed = False
        self.stopped = False
        self.description = cell.describe()
        if self.description["backend"]!="mujoco_piper":
            raise ToolError("untrusted_driver")

    def register(self):
        for name in (*QUERIES,*VISION):
            if name!="capture_after_move" or self.enabled:
                self.session.registry.add(name,getattr(self,name))
        if self.enabled:
            for name in ACTIONS:
                self.session.registry.add(name,getattr(self,name))

    def _state(self,arm):
        if arm not in ("operator","observer"):
            raise Rejected("unknown_arm")
        return self.cell.state(arm)

    def get_robot_state(self,arm=None):
        if arm is not None:
            return pack(self._state(arm))
        return {role:pack(self._state(role)) for role in self.description["arms"]}

    def get_joints(self,arm):
        return self._state(arm).q.tolist()

    def get_tcp(self,arm):
        return self._state(arm).base_T_tcp.tolist()

    def get_gripper(self,arm):
        return float(self._state(arm).width)

    def get_workcell(self):
        info = self.cell.describe()
        info["motion_tools"] = [a for a in ACTIONS if self.enabled and
            (self.session.registry.allowed is None or a in self.session.registry.allowed)]
        info["reference_frame"] = "operator_base"
        return info

    def _pose(self,frame):
        info = self.description
        if frame in info["cameras"]:
            parent = info["cameras"][frame]
            mount = np.array(info["mounts"][frame])
            return self._pose(parent+"_tcp") @ mount if parent else mount
        for arm,spec in info["arms"].items():
            base = np.array(spec["operator_T_base"])
            if frame==arm+"_base":
                return base
            if frame==arm+"_tcp":
                return base @ self._state(arm).base_T_tcp
        raise ToolError("unknown_coordinate_frame")

    def get_transform(self,source,target="operator_base"):
        return np.linalg.solve(self._pose(target),self._pose(source)).tolist()

    def _array(self,x,shape):
        if isinstance(x,str):
            x = self.session.artifacts.get(x,"matrix")
        return numeric(x,shape)

    def _target(self,action,arm,target,speed):
        if arm not in ("operator","observer"):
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
            return self._array(target,(6,)).tolist(),speed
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
        except (RuntimeError,ValueError,TypeError,OverflowError) as exc:
            self._log("preflight",name=action,arm=arm,status="rejected",error=str(exc)[:200])
            error = Rejected(str(exc)[:200])
            if action=="move_l" and "IK solution" in str(exc):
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
        goal = np.linalg.solve(self._pose("observer_base"),pose) @ np.linalg.inv(self.description["mounts"][camera])
        return self.move_l("observer",goal,speed)

    def stop_motion(self):
        self.stopped = True
        self.cell.stop_motion()
        trace = current.get() or self.session.trace
        if trace:
            trace.emit("stop",name="stop_motion",status="latched")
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

    def check_ram_edges(self,views,fixture_xy):
        """Measure two visible top edges using calibrated depth. No success oracle."""
        for tool in ("get_camera","get_depth","get_rgb"):
            self.session.registry.resolve(tool)
        x,y = self._array(fixture_xy,(2,))
        sensors = self.session.sensors
        groups,heights = set(),{}
        for name,ref in views.items():
            meta = sensors.get_camera(ref)
            if meta["name"]!=name or meta["stale"]:
                raise ToolError("wrong_or_stale_view")
            groups.add(meta["group"])
            f = sensors.data(ref)
            r,g,b = np.moveaxis(f.rgb,2,0)
            v,u = np.where((g>1.25*b)&(g>1.5*r)&(f.depth_m>0))
            k,t = sensors.intrinsics(ref)
            rays = np.linalg.solve(k,np.stack([u,v,np.ones_like(u)]))
            p = (rays*f.depth_m[v,u]).T @ t[:3,:3].T + t[:3,3]
            ends = []
            for sign in (-1,1):
                dx = sign*(p[:,0]-x)
                top = p[(dx>.038)&(dx<.064)&(abs(p[:,1]-y)<.004)&(p[:,2]>.016),2]
                if len(top)>=30:
                    ends.append(float(np.percentile(top,95)))
            if len(ends)==2:
                heights[name] = ends
        if len(groups)!=1:
            raise ToolError("different_capture_groups")
        if len(heights)<2:
            return dict(status="insufficient_views",per_view_m=heights)
        left,right = np.median(list(heights.values()),axis=0)
        return dict(status="measured_only",left_m=float(left),right_m=float(right),
                    difference_mm=float(1000*abs(left-right)),per_view_m=heights)

    def measure_assembly(self,views,part):
        """Existing axis-aligned bench estimator. Use synchronized measured RGB-D only."""
        from assembly.demo import patches
        from assembly.ports import Frame
        if part not in ("ram","peg","lpeg"):
            raise ToolError("unsupported_part")
        for tool in ("get_camera","get_depth","get_rgb"):
            self.session.registry.resolve(tool)
        frames,groups = {},set()
        for name in ("left_wrist","right_wrist"):
            if name not in views:
                raise ToolError("need_both_wrists")
            f = views[name]
            meta = self.session.sensors.get_camera(f)
            if meta["name"]!=name or meta["stale"]:
                raise ToolError("wrong_or_stale_view")
            groups.add(meta["group"])
            data = self.session.sensors.data(f)
            frames[name] = Frame(data.rgb,data.depth_m,data.K,meta["stamp"],np.array(meta["operator_T_camera"]))
        if len(groups)!=1:
            raise ToolError("different_capture_groups")
        start,target = patches(frames,part)
        return dict(pick_xy=start.tolist(),fixture_xy=target.tolist(),frame="operator_base")
