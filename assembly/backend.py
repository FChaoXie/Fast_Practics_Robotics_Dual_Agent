"""MuJoCo driver. Instantiated in a separate process, never passed to the planner."""
import json
import numpy as np
import cv2
import mujoco as mj
from .scene import build
from .guard import MotionGuard
from .piper import ROOT, LIMITS, transform, difference, ik, fk
from .ports import ArmState
from .sensors import Optics


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Engine:
    def __init__(self, task="peg", rig=None, seed=42, jitter=.005, noise=True, clearance_mm=None):
        cfg = json.loads((rig or ROOT / 'rig.json').read_text(encoding='utf8'))
        if clearance_mm is not None:
            cfg['diametral_clearance_mm'] = clearance_mm
        self.cfg, self.motion, self.dt = cfg, cfg['motion'], cfg["dt"]
        self.arms, self.renderers = cfg['arms'], {}
        require(0 <= jitter <= .012 and 0 < cfg["diametral_clearance_mm"] <= 3, "fixture range")
        self.noise = np.random.default_rng(seed+1) if noise else None
        self.optics = {n: Optics(cfg["profiles"][s["device"]],s,cfg['depth_quantum_m'])
                       for n,s in cfg["cameras"].items()}
        self.m = build(cfg,task,seed,jitter)
        self.d = mj.MjData(self.m)
        self.ids = {}
        self.tcp = {}
        self.ref = np.zeros(self.m.nu)
        for arm,s in self.arms.items():
            idx = np.array([self.m.actuator(arm+'_joint'+str(i)).id for i in range(1,9)])
            self.ids[arm] = idx
            self.tcp[arm] = transform(s["flange_T_tcp"])
            self.check(s["home"])
            # Only initialization writes generalized positions.
            self.d.qpos[idx] = self.ref[idx] = s["home"] + [.022,-.022]
        self.kp = np.tile(self.motion["kp"]+[5500,5500],len(self.arms))
        self.period = 1/min(o.profile["fps"] for o in self.optics.values())
        self.last = -np.inf
        mj.mj_forward(self.m,self.d)
        self.advance(.25)
        self.guard = MotionGuard(self)

    def _tick(self):
        # Bias feed-forward in a force-limited position servo. Never attach the object.
        self.d.ctrl[:] = self.ref + self.d.qfrc_bias[:len(self.ref)]/self.kp
        mj.mj_step(self.m,self.d)
        if getattr(self,'guard',None) and self.guard.executing:
            self.guard.check_contact()
        if not np.isfinite(self.d.qpos).all():
            raise RuntimeError("invalid physics state")

    def advance(self, seconds):
        require(0 <= seconds <= 30, "invalid wait")
        for _ in range(int(np.ceil(seconds/self.dt))):
            self._tick()

    def state(self, arm):
        idx = self.ids[arm]
        a = self.d.qpos[idx]
        q = a[:6].copy()
        return ArmState(q, self.d.qvel[idx[:6]].copy(),float(a[6]-a[7]),
                        fk(q,self.tcp[arm]), self.d.time)

    def capture(self):
        self.advance(max(0., self.last+self.period-self.d.time))
        mj.mj_forward(self.m,self.d)
        self.last = self.d.time
        states = {a:self.state(a) for a in self.arms}
        frames = {}
        for n,o in self.optics.items():
            size = tuple(o.profile["size"])
            if size not in self.renderers:
                self.renderers[size] = mj.Renderer(self.m,height=size[1],width=size[0])
            frames[n] = o.read(self.renderers[size],self.d,n,states,self.arms,self.noise)
        return frames

    def close(self):
        for r in self.renderers.values():
            r.close()

    @staticmethod
    def check(q):
        a = np.asarray(q,float)
        require(a.shape==(6,) and np.all((LIMITS[:,0]<=a)&(a<=LIMITS[:,1])), "PiPER joint limits")
        return a

    def _follow(self, arm, path, duration, jaw=False):
        self.guard.pending = None
        idx = self.ids[arm][6:] if jaw else self.ids[arm][:6]
        require(duration <= 60, "trajectory too long")
        count = max(1, int(np.ceil(duration/self.dt)))
        for i in range(1,count+1):
            u = i/count
            x = (u*u*(3-2*u))*(len(path)-1)
            k = min(int(x),len(path)-2)
            self.ref[idx] = path[k]+(x-k)*(path[k+1]-path[k])
            self._tick()
            if not jaw and np.max(abs(self.ref[idx]-self.d.qpos[idx]))>.08:
                self.ref[idx] = self.d.qpos[idx]
                raise RuntimeError("tracking error, interrupted")
        self.advance(.12)
        return self.state(arm)

    def grip(self, arm, width):
        return self._follow(arm,*self._plan_grip(arm,width))

    def move_j(self, arm, q, speed=.4):
        return self._follow(arm,*self._plan_j(arm,q,speed))

    def move_l(self, arm, base_T_tcp, speed=.03):
        return self._follow(arm,*self._plan_l(arm,base_T_tcp,speed))

    def _plan_grip(self, arm, width):
        require(0 <= width <= .07, "opening outside 0..70 mm")
        a = self.ref[self.ids[arm][6:]]
        b = np.array([width/2,-width/2])
        return [a.copy(),b],3*max(abs(b-a))/self.motion['gripper_mps'],True

    def _plan_j(self, arm, q, speed=.4):
        require(.001 <= speed <= self.motion["vmax"],"invalid joint speed")
        a,b = self.state(arm).q,self.check(q)
        span = max(abs(b-a))
        return [a,b],max(1.5*span/speed,np.sqrt(6*span/self.motion['amax'])),False

    def _plan_l(self, arm, base_T_tcp, speed=.03):
        require(.0001 <= speed <= self.motion['cartesian_max'],"invalid linear speed")
        b = np.asarray(base_T_tcp,float)
        require(b.shape==(4,4) and np.isfinite(b).all() and np.allclose(b[3],[0,0,0,1])
                and np.allclose(b[:3,:3].T@b[:3,:3],np.eye(3)) and np.linalg.det(b[:3,:3])>0,
                "invalid rigid transform")
        state = self.state(arm)
        a = state.base_T_tcp
        delta = difference(b,a)
        dist,angle = np.linalg.norm(delta[:3]),np.linalg.norm(delta[3:])
        require(dist<1.3,"out of reach")
        count = max(2,int(np.ceil(max(dist/.001,angle/.01))))
        path = [state.q]
        for u in np.linspace(0,1,count+1)[1:]:
            goal = a.copy()
            goal[:3,3] += delta[:3]*u
            goal[:3,:3] = cv2.Rodrigues(delta[3:]*u)[0] @ a[:3,:3]
            path.append(ik(goal,path[-1],self.tcp[arm]))
        # Bound rates along the Cartesian path, including near singularities.
        v = np.max(abs(np.diff(path,axis=0)))*count
        acc = np.max(abs(np.diff(path,2,axis=0)))*count**2
        duration = max(1.5*dist/speed,1.5*v/self.motion["vmax"],
                       np.sqrt((6*v+2.25*acc)/self.motion["amax"]))
        return path,duration,False
