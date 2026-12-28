"""Long-lived mission runner plus single-pass perception and simulation calls."""
from threading import Lock
from pathlib import Path
from uuid import uuid4
from .config import CONFIG
from .monitor import episode
from .execution import ExecuteAgent
from .vision_tools import LocalModels,ROOT,RGBD
from .service import ServiceModels
from .reasoning import ReasoningAgent,VISUAL,planner_provider
from .runtime import RECIPES
from .sim import VirtualStation
from .autonomy import MissionControl

class DualAgent:
    def __init__(self, *, runs=None, model_root=None, device="auto", provider=None, models=None,
                 backend="service",planner="auto",monitor=None):
        self.monitor=monitor
        if backend not in ("service","inprocess"):
            raise ValueError("Unknown vision backend")
        model_class=ServiceModels if backend=="service" else LocalModels
        self.reasoning=ReasoningAgent(provider if provider is not None else planner_provider(planner))
        self.execution=ExecuteAgent(Path(runs or ROOT/"runs"),models or model_class(model_root,device),
                                    reasoner=self.reasoning)
        self.lock=Lock()
        self.control=MissionControl(self.execution.root)

    def _session(self, cell=None, **options):
        """Long-lived sensor and tool session. Movement is unavailable by default."""
        from .session import _ToolSession
        options.setdefault("monitor",self.monitor)
        return _ToolSession(self.execution, cell, lock=self.lock, **options)

    def run(self,brief="",*,task=None,station=None,frame=None,job=None,target=None,
            threshold=CONFIG.vision.segment.threshold,on_pause=None,resume=False,dynamic=False):
        if frame is None and station is None:
            station=VirtualStation()
        with self.lock, episode(self.execution.root,brief or task,self.monitor,frame):
            return self.execution.run(job=job,brief=brief,task=task,station=station,frame=frame,
                                      target=target,threshold=threshold,on_pause=on_pause,resume=resume,dynamic=dynamic)

    def simulate(self,*,task=None,brief="",job=None,station=None,dynamic=False,once=True,on_pause=None):
        if not once or on_pause is not None:
            return self.run(brief,task=task,job=job,station=station,dynamic=dynamic,on_pause=on_pause)
        if (task is None)==(not brief.strip()):
            raise ValueError("Supply exactly one of task and brief")
        with self.lock, episode(self.execution.root,brief or task,self.monitor):
            plan=self.reasoning.plan(brief,RECIPES,task,dynamic=dynamic)
            return self.execution.execute(job or uuid4().hex,plan,station=station or VirtualStation(),
                                          brief=brief,dynamic=dynamic)

    def observe(self,frame: RGBD,*,task=None,brief="",target=None,threshold=CONFIG.vision.segment.threshold,job=None,resume=False,dynamic=False,
                once=True,on_pause=None):
        if not once or on_pause is not None:
            return self.run(brief,task=task,frame=frame,target=target,threshold=threshold,
                            job=job,resume=resume,dynamic=dynamic,on_pause=on_pause)
        if resume and not job:
            raise ValueError("resume requires job")
        if (task is None)==(not brief.strip()):
            raise ValueError("Supply exactly one of task and brief")
        available=set(VISUAL)
        if frame.depth_m is None or frame.K is None:
            available&={"segment"}
        if not target:
            available-={"segment","locate"}
        with self.lock, episode(self.execution.root,brief or task,self.monitor,frame):
            plan=self.reasoning.plan(brief,available,task,dynamic=dynamic)
            return self.execution.execute(job or uuid4().hex,plan,frame=frame,target=target,
                                          threshold=threshold,brief=brief,resume=resume,dynamic=dynamic)
