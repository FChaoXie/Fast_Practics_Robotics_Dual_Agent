"""Driver-side single-use trajectories. Preview has no fixture or workpiece model."""
import json
from uuid import uuid4
import numpy as np
import mujoco as mj
from .piper import ROOT, LIMITS, transform
from .scene import build


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def contact_pair(model,geom):
    # Only device components and the fixed support may leave the driver.
    def component(g):
        body = model.body(int(model.geom_bodyid[g])).name
        if body.startswith(("operator_","observer_")) or body.endswith("_housing"):
            return body
        if not model.geom_bodyid[g]:
            return "table_or_world"
        return "external_contact"
    return " / ".join(component(g) for g in geom)


class MotionGuard:
    def __init__(self,engine):
        self.e = engine
        self.stop = None
        self.limits = json.loads((ROOT/"rig.json").read_text())["guard"]
        self.limits.update(engine.cfg.get("guard",{}))
        self.pending = self.probe = None
        self.executing = False
        self.fault = False
        self.parents = {n:c["parent"] for n,c in engine.cfg["cameras"].items()}
        self.robot = {}
        for i in range(engine.m.nbody):
            name = engine.m.body(i).name
            owner = next((a for a in engine.arms if name.startswith(a+"_")),None)
            if name.endswith("_housing"):
                owner = self.parents.get(name[:-8])
            if owner:
                self.robot[i] = owner
        self.tips = {engine.m.body("operator_link"+str(i)).id for i in (7,8)}

    def describe(self):
        e = self.e
        return dict(backend="mujoco_piper",cameras=self.parents,
                    mounts={n:transform(c["tcp_T_camera" if c["parent"] else "operator_T_camera"]).tolist()
                            for n,c in e.cfg["cameras"].items()},arms={
            name:dict(role="manipulation" if name=="operator" else "active_vision",
                      model="PiPER",dof=len(LIMITS),operator_T_base=transform(s["operator_T_base"]).tolist())
            for name,s in e.arms.items()},joint_limits=LIMITS.tolist(),
            max_rad_s=e.motion["vmax"],max_m_s=e.motion["cartesian_max"],
            observer_floor_m=self.limits["observer_floor_m"],fault=self.fault or self.stopped())

    def stopped(self):
        return self.stop is not None and self.stop.is_set()

    def check_contact(self):
        check(not self.stopped(),"motion_stop_requested")
        # Runtime interlock only. No scene poses or contact locations leave the driver.
        e = self.e
        for contact in e.d.contact:
            a,b = (int(e.m.geom_bodyid[g]) for g in contact.geom)
            if a not in self.robot and b not in self.robot:
                continue
            if a not in self.robot:
                a,b = b,a
            if a in self.tips and b not in self.robot and b!=0 and e.m.body(b).name!="main_housing":
                continue
            raise RuntimeError("unexpected_robot_contact "+contact_pair(e.m,contact.geom))

    def snapshot(self):
        check(not self.stopped(),"motion_stop_requested")
        check(not self.fault,"motion_fault_latched")
        state = {a:self.e.state(a) for a in self.e.arms}
        for s in state.values():
            check(np.isfinite(np.r_[s.q,s.dq,s.width,s.stamp]).all(),"invalid_state")
            check(max(abs(s.dq))<=self.limits["rest_rad_s"],"arm_not_settled")
        return state

    def preview(self,arm,plan):
        if self.probe is None:
            model = build(self.e.cfg,None,0,0)
            self.probe = model,mj.MjData(model)
        m,d = self.probe
        path,duration,jaw = plan
        check(np.isfinite(duration) and 0<=duration<=60,"trajectory_duration")
        for ids in self.e.ids.values():
            d.qpos[ids] = self.e.d.qpos[ids]
        idx = self.e.ids[arm][6:] if jaw else self.e.ids[arm][:6]
        spacing = self.limits["sample_jaw_m" if jaw else "sample_rad"]
        check(spacing>0,"preview_spacing")
        tcp = m.site("observer_tcp").id
        samples = 0
        for a,b in zip(path,path[1:]):
            n = max(1,int(np.ceil(max(abs(b-a))/spacing)))
            check(n+samples<=10000,"preview_budget")
            for i in range(0 if samples==0 else 1,n+1):
                d.qpos[idx] = a+(b-a)*(i/n)
                mj.mj_fwdPosition(m,d)
                if d.ncon:
                    pair = contact_pair(m,d.contact[0].geom)
                    raise ValueError(f"robot_or_table_collision {pair} sample={samples}")
                check(d.site_xpos[tcp,2]>=self.limits["observer_floor_m"],"observer_too_low")
                samples += 1
        return samples

    def prepare(self,action,arm,target,speed,preview_only):
        self.pending = None
        e = self.e
        check(arm in ("observer","operator") and arm in e.arms,"arm_role")
        check(action in ("move_l","move_j","grip"),"invalid_action")
        check(action!="grip" or arm=="operator","observer_no_grip")
        before = self.snapshot()
        if action=="grip":
            plan = e._plan_grip(arm,target)
            path = plan[0]
            path[0] = e.d.qpos[e.ids[arm][6:]].copy()
            plan = path,3*max(abs(path[1]-path[0]))/e.motion["gripper_mps"],True
        elif action=="move_j":
            plan = e._plan_j(arm,target,speed)
        else:
            plan = e._plan_l(arm,target,speed)
        count = self.preview(arm,plan)
        report = dict(status="previewed",action=action,arm=arm,samples=count,
                      duration_s=float(plan[1]),stamp=before[arm].stamp)
        if not preview_only:
            ticket = uuid4().hex
            self.pending = ticket,arm,before,plan
            report["ticket"] = ticket
        return report

    def commit(self,ticket):
        pending,self.pending = self.pending,None
        check(pending and ticket==pending[0],"invalid_or_consumed_ticket")
        _,arm,before,plan = pending
        now = self.snapshot()
        for a,s in before.items():
            check(max(abs(now[a].q-s.q))<=self.limits["state_rad"] and
                  abs(now[a].width-s.width)<=self.limits["state_m"],"preview_state_changed")
        self.executing = True
        try:
            self.check_contact()
            result = self.e._follow(arm,*plan)
            if not plan[2]:
                check(max(abs(result.q-plan[0][-1]))<=self.limits["tracking_rad"],"final_tracking_error")
            check(np.isfinite(np.r_[result.q,result.dq,result.width]).all(),"invalid_receipt")
            return result
        except Exception:
            self.fault = True
            for idx in self.e.ids.values():
                self.e.ref[idx] = self.e.d.qpos[idx]
            raise
        finally:
            self.executing = False
