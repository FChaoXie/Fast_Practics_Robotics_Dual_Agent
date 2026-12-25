"""Local Execute Agent. Demo recipes never issue external or hardware commands."""
from dataclasses import asdict,dataclass
from time import monotonic
from math import isfinite
import json
from .config import CONFIG
from .journal import Journal,encode
from .dynamic import StepRejected, SIM_SINGLE
from .perception import Issue,Vision
from .supervision import ProgressSupervisor,RecoveryManager,NeedsRepair,diagnose,ReasoningRounds
from .ports import Camera,Planner,Snapshot,ViewStation

PROBE = CONFIG.recipes.probe_sim
REFRAME = CONFIG.recipes.reframe_sim

# Only the simulation domain registers movement skills.
RECIPES={
    "inspect": ("measure","check_quality"),
    "preview": ("measure","check_view"),
    "reframe_sim": ("measure","follow_view","verify_frame"),
    "probe_sim": ("measure","probe_cycle","verify_return"),
}

@dataclass(frozen=True)
class Report:
    status: str
    note: str
    planner_calls: int
    max_context_bytes: int
    captures: int
    measurements: int
    cache_hits: int
    submissions: int

class Halt(Exception):
    def __init__(self,status,note):
        super().__init__(note)
        self.status=status
        self.note=note

def no_duplicates(pairs):
    obj=dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("duplicate fields")
    return obj

class LocalExecutor:
    """One instance per job. Local skills own dispatch, feedback and retreat."""
    def __init__(self,station: ViewStation,camera: Camera,ledger: Journal,*,planner: Planner|None=None,
                 now=monotonic,context_limit=CONFIG.planning.max_plan_bytes,max_commands=None,reasoner=None):
        self.station=station
        self.vision=Vision(camera,now)
        self.now=now
        self.ledger=ledger
        self.planner=planner
        self.context_limit=context_limit
        self.max_commands=max_commands
        self.calls=self.peak=self.commands=0
        self.started=False
        self.method="standard"
        self.reasoner=reasoner
        self.rounds=reasoner.rounds if reasoner else ReasoningRounds()
        self.progress=None
        self.stage="preflight"
        self.allow_bearing=False
        self.scanned=False
        self.motion_policy=None
        self.motion_need=""
        self.policy_repaired=False

    def read(self,method,operation):
        # Never use for submit, settlement, receipt checks or the journal.
        return self.recovery.read(self.stage,method,operation,nested=True,repairable=(Issue,Halt))

    def log(self,kind,**fields):
        self.ledger.log(self.job,kind,**fields)

    def report(self,status,note):
        calls=self.rounds.round if self.reasoner else self.calls
        peak=max(self.peak,self.rounds.max_context_bytes)
        return Report(status,note,calls,peak,self.vision.captures,self.vision.calculations,
                      self.vision.hits,self.commands)

    def snapshot(self,writing=False):
        s=self.station.snapshot()
        if not s.healthy:
            raise Halt("SAFETY_HOLD","unhealthy")
        if s.occupied:
            raise Halt("WAIT_HANDOFF","occupied")
        if (s.station,s.epoch)!=(self.initial.station,self.initial.epoch):
            raise Halt("BLOCKED","station_changed")
        if writing and not s.permit:
            raise Halt("BLOCKED","no_permission")
        return s

    def choose_recipe(self,snapshot,brief):
        from .sim import VirtualStation
        if self.planner is None or self.calls:
            raise Halt("BLOCKED","planning_unavailable")
        options=["inspect","review"]
        if "preview" in self.station.capabilities:
            options.append("preview")
            if isinstance(self.station,VirtualStation) and "simulate" in self.station.capabilities:
                options.append("reframe_sim")
                if {"probe","force"}<=self.station.capabilities:
                    options.append("probe_sim")
        data=encode(self.rounds.prompt({"goal":self.goal,"phase":"select_recipe",
                     "brief":brief,"allowed":options,"remaining_requests":0}))
        n=len(data.encode("utf8"))
        if n>self.context_limit:
            raise Halt("BLOCKED","context_budget")
        self.calls+=1
        self.peak=n
        self.rounds.max_context_bytes=max(self.rounds.max_context_bytes,n)
        self.log("plan_request",data=json.loads(data),bytes=n)
        try:
            raw=self.planner.choose(data)
            if not isinstance(raw,str) or len(raw.encode("utf8"))>192:
                raise ValueError()
            response=self.rounds.accept(json.loads(raw,object_pairs_hook=no_duplicates))
            if not isinstance(response,dict) or set(response)!={"choice"} or response["choice"] not in options:
                raise ValueError()
        except (ValueError,TypeError,TimeoutError,OSError):
            raise Halt("BLOCKED","invalid_or_unavailable_planner") from None
        if self.snapshot()!=snapshot:
            raise Halt("BLOCKED","stale_advice")
        self.log("plan_reply",**response)
        if response["choice"]=="review":
            raise Halt("BLOCKED","review_needed")
        return response["choice"]

    def localize(self,origin,*,fine):
        refreshed=False
        attempts = CONFIG.recipes.measure.max_attempts
        for attempt in range(attempts):
            try:
                evidence=self.read(self.method,lambda:self.vision.get(origin,self.method,bearing=self.allow_bearing))
                if self.snapshot()!=origin or not self.vision.valid(origin):
                    raise Halt("BLOCKED","stale_measurement")
                self.log("measurement",**asdict(evidence))
                if fine and evidence.precision!="fine":
                    raise Issue("coarse_only")
                return evidence
            except Issue as err:
                self.log("measurement_issue",code=err.code)
                option=None
                if err.code in {"no_depth","stale_frame","coarse_only"} and not refreshed:
                    option="refresh"
                elif err.code=="no_target" and self.method=="standard":
                    option="contrast"
                p=self.progress
                if not option or attempt + 1 >= attempts or not p.remaining_recovery(self.stage):
                    raise Halt("BLOCKED",err.code) from err
                advice=p.advise(self.stage,err.code,[option],err)
                option=self.recovery.select(advice)
                if self.snapshot()!=origin:
                    raise Halt("BLOCKED","stale_advice")
                p.charge_recovery(self.stage)
                p.begin(self.stage,option)
                self.log("recovery",stage=self.stage,reason=err.code,strategy=option)
                if option=="refresh":
                    self.vision.clear()
                    refreshed=True
                else:
                    self.method="contrast"
                    self.log("local_fallback",method=self.method)
        raise Halt("BLOCKED","observation_limit")

    def preview(self,origin,destination,writing):
        t=self.read("preview",lambda:self.station.preview(origin,destination))
        self.log("preview",**asdict(t))
        if not t.approved or t.origin!=origin or t.destination!=destination or t.motion!="view":
            raise Halt("BLOCKED","rejected_preview")
        self.check_ticket(t,writing)
        return t

    def check_ticket(self,t,writing):
        if not (self.snapshot(writing)==t.origin and self.now()<t.expires
                and (self.vision.valid(t.origin) or (t.motion=="retreat" and t.origin.extended))):
            raise Halt("BLOCKED","expired_or_changed")

    def commit(self,t):
        if self.commands>=self.max_commands:
            raise Halt("BLOCKED","command_limit")
        action=f"{self.job}:{self.commands+1}"
        self.ledger.reserve(self.job,action,asdict(t))
        try:
            self.check_ticket(t,True)
        except Halt:
            self.ledger.settle(action,"not_sent")
            raise
        self.commands+=1
        try:
            receipt=self.station.submit(t,action)
            self.log("receipt",**asdict(receipt))
            post=self.station.snapshot()
        except Exception as err:  # Anything after dispatch may have physical side effects.
            self.ledger.settle(action,"unknown")
            raise Halt("RECONCILE",type(err).__name__) from None
        self.vision.clear()
        if (receipt.station,receipt.epoch,receipt.action)!=(t.origin.station,t.origin.epoch,action):
            self.ledger.settle(action,"unknown")
            raise Halt("RECONCILE","unexpected_receipt")
        if not post.healthy or post.occupied or not post.permit:
            self.ledger.settle(action,"unknown")
            raise Halt("SAFETY_HOLD","interrupted")
        if receipt.outcome=="not_sent" and post==t.origin:
            self.ledger.settle(action,"not_sent")
            raise Halt("BLOCKED","rejected")
        if (receipt.outcome!="completed" or post.slot!=t.destination or post.extended!=(t.motion=="probe")
                or post.state_version<=t.origin.state_version
                or (post.station,post.epoch,post.scene,post.calibration)!=
                   (t.origin.station,t.origin.epoch,t.origin.scene,t.origin.calibration)):
            self.ledger.settle(action,"unknown")
            raise Halt("RECONCILE","unverified_effect")
        self.ledger.settle(action,"verified")
        self.log("checkpoint",action=action,state=asdict(post))
        return post

    def view_goal(self,origin,*,fine):
        m=self.localize(origin,fine=fine)
        if m.xyz_camera_m is None:
            goal=self.read("candidate_bearing",lambda:self.station.candidate_bearing(origin,m.offset_px))
        else:
            goal=self.read("candidate_view",lambda:self.station.candidate_view(origin,m.xyz_camera_m))
        if goal is None:
            raise Halt("BLOCKED","no_candidate_view")
        return goal

    def propose(self,origin,options,evidence,**kw):
        proposal=self.progress.propose(self.reasoner,self.stage,options,evidence,**kw)
        if self.snapshot(True)!=origin:
            raise Halt("BLOCKED","stale_advice")
        return proposal["action"]

    def initial_observation(self,origin):
        visited=set()
        while True:
            visited.add(origin.slot)
            try:
                return origin,self.localize(origin,fine=False)
            except Halt as err:
                if err.note not in ("no_target","ambiguous") or not self.allow_bearing or len(visited)==4:
                    raise
                self.scanned=True
                goal=min(set(range(4))-visited,key=lambda s:(abs(s-origin.slot),s))
                self.propose(origin,["move_view"],dict(current=origin.slot,candidate=goal,reason=err.note,
                             visited=sorted(visited)),attempt=len(visited),remaining=4-len(visited))
                while origin.slot!=goal:
                    destination=self.read("next_view",lambda:self.station.next_view(origin,goal))
                    if abs(destination-goal)>=abs(origin.slot-goal):
                        raise Halt("BLOCKED","no_progress")
                    if not self.vision.valid(origin):
                        self.read("capture",lambda:self.vision.capture_for_view(origin))
                    self.progress.begin(self.stage,"move_view")
                    origin=self.commit(self.preview(origin,destination,True))

    def follow_view(self,origin,*,suggest=True):
        # An unanticipated change invalidates this recipe instead of chasing a moving target.
        goal=self.view_goal(origin,fine=False)
        if suggest and goal!=origin.slot and not self.motion_policy:
            self.propose(origin,["move_view"],dict(current=origin.slot,candidate=goal,
                         observation=self.progress.evidence.get("measure")))
            if not self.vision.valid(origin) and self.view_goal(origin,fine=False)!=goal:
                raise Halt("BLOCKED","target_changed")
        while origin.slot!=goal:
            if self.snapshot(True)!=origin:
                raise Halt("BLOCKED","invalid_start")
            if self.commands and self.view_goal(origin,fine=False)!=goal:
                raise Halt("BLOCKED","target_changed")
            if self.motion_policy:
                limit=abs(goal-origin.slot) if "checked_route" in self.station.capabilities else 1
                observation=self.localize(origin,fine=False)
                state=dict(current=origin.slot,goal=goal,max_step=limit,offset_px=observation.offset_px,
                           step=self.commands+1)
                valid={origin.slot+i*(1 if goal>origin.slot else -1) for i in range(1,limit+1)}
                dest=self.evaluate_policy(state,{},valid,"waypoint")
                if not self.vision.valid(origin) and self.view_goal(origin,fine=False)!=goal:
                    raise Halt("BLOCKED","target_changed")
            else:
                dest=self.read("next_view",lambda:self.station.next_view(origin,goal))
            if not 0<abs(dest-origin.slot)<=abs(goal-origin.slot) or (goal-origin.slot)*(dest-origin.slot)<0:
                raise Halt("BLOCKED","no_progress")
            if abs(dest-origin.slot)>1 and "checked_route" not in self.station.capabilities:
                raise Halt("BLOCKED","no_group_capability")
            t=self.preview(origin,dest,True)
            origin=self.commit(t)
        return origin

    def probe_ticket(self,origin,dest,kind):
        t=self.read("preview_probe",lambda:self.station.preview_probe(origin,dest,kind))
        self.log("preview",**asdict(t))
        if not t.approved or (t.origin,t.destination,t.motion)!=(origin,dest,kind):
            raise Halt("BLOCKED","rejected_preview")
        self.check_ticket(t,True)
        return t

    def feedback(self,origin):
        def read_sample():
            f=self.station.force()
            if (f.source!=origin or not 0<=self.now()-f.captured<PROBE.force_max_age_s
                    or not all(map(isfinite,(f.normal,f.lateral))) or f.normal<0):
                raise ValueError("invalid_force_sample")
            return f
        sample=self.read("force",read_sample)
        if self.snapshot(True)!=origin:
            raise Halt("BLOCKED","force_state_changed")
        self.log("force",slot=origin.slot,extended=origin.extended,normal=sample.normal,
                 lateral=sample.lateral,state_version=origin.state_version)
        return sample

    def policy_candidate(self,origin,visual,tried,feedback):
        import numpy as np
        values=dict(start=origin.slot,visual=visual,attempt=len(tried)+1,
                    previous=tried[-1] if tried else -1,
                    normal=(feedback or {}).get("normal",0.),lateral=(feedback or {}).get("lateral",0.))
        arrays={"tried":np.asarray(tried,dtype=np.int64)}
        return self.evaluate_policy(values,arrays,set(range(4))-set(tried),"candidate")

    def evaluate_policy(self,values,arrays,valid,field):
        from .creation import Admission
        from .toolmaking import ToolError
        while True:
            policy=self.motion_policy
            try:
                candidate=policy.compute(values,arrays)[field]
                if candidate not in valid:
                    raise ToolError("expected_one_of_"+str(sorted(valid)))
                self.log("motion_policy",name=policy.name,version=policy.version(),
                         candidate=int(candidate),field=field,attempt=values.get("attempt",values.get("step")))
                return int(candidate)
            except ToolError as exc:
                self.log("motion_policy_failed",reason=str(exc))
                if self.policy_repaired or not self.reasoner.provider:
                    raise Halt("WAITING_FOR_INPUT","motion_policy_failed") from exc
                self.policy_repaired=True
                gate=Admission("missing",(field,),"Repair failed simulation policy")
                self.motion_policy=self.reasoner.design(self.motion_need,[policy.source],admission=gate,
                                    previous=policy.spec(),error=str(exc))

    def probe_cycle(self,origin,*,bundled=False):
        # All positions and responses here are dimensionless simulation values.
        tried=[]
        feedback=None
        correction=0
        while len(tried) < PROBE.max_trials:
            m=self.localize(origin,fine=False)
            visual=self.view_goal(origin,fine=False)
            candidate=(self.policy_candidate(origin,visual,tried,feedback)
                       if self.motion_policy else visual+correction)
            if candidate not in range(4) or candidate in tried:
                candidate=min(set(range(4))-set(tried),key=lambda s:(abs(s-visual),s))
            attempt=len(tried)+1
            options=["adjust_probe"] if tried else ["probe"]
            if not self.scanned and not tried and origin.slot!=visual:
                options.append("move_view")
            facts=dict(frame=m.frame,precision=m.precision,visual=visual,candidate=candidate,
                       start=origin.slot,previous_force=feedback,tried=list(tried))
            if self.motion_policy or bundled:
                # The selected policy or full skill already delegates the local trial loop.
                choice=options[0]
                if self.snapshot(True)!=origin:
                    raise Halt("BLOCKED","stale_advice")
            else:
                choice=self.propose(origin,options,facts,attempt=attempt,remaining=PROBE.max_trials-len(tried))
            if not self.vision.valid(origin) and self.view_goal(origin,fine=False)!=visual:
                raise Halt("BLOCKED","stale_advice")
            if choice=="move_view":
                self.scanned=True
                origin=self.follow_view(origin,suggest=False)
                continue
            while ("checked_route" not in self.station.capabilities
                   and abs(candidate-origin.slot)>1):
                if self.commands+3>self.max_commands:
                    raise Halt("REVIEW_PENDING","probe_return_budget")
                dest=origin.slot+(1 if candidate>origin.slot else -1)
                origin=self.commit(self.preview(origin,dest,True))
                if self.view_goal(origin,fine=False)!=visual:
                    raise Halt("BLOCKED","target_changed")
            if self.commands+2>self.max_commands:
                raise Halt("REVIEW_PENDING","probe_return_budget")
            if tried:
                self.progress.begin(self.stage,choice)
            self.log("trial",attempt=attempt,action=choice,**facts)
            contact=self.commit(self.probe_ticket(origin,candidate,"probe"))
            tried.append(candidate)
            # A paired retreat is local, including when sampling raises. No model RPC in contact.
            try:
                force=self.feedback(contact)
            finally:
                if self.snapshot(True)!=contact:
                    raise Halt("RECONCILE","contact_state_changed")
                origin=self.commit(self.probe_ticket(contact,origin.slot,"retreat"))
                self.log("retreated",attempt=attempt,slot=origin.slot)
            released=self.feedback(origin)
            if released.normal!=0. or released.lateral!=0. or origin.extended:
                raise Halt("RECONCILE","return_unverified")
            feedback=dict(normal=force.normal,lateral=force.lateral)
            if force.normal >= PROBE.min_normal and abs(force.lateral) < PROBE.max_abs_lateral:
                return origin,dict(attempts=attempt,tried=tried,accepted_slot=candidate,force=feedback)
            shift=1 if force.lateral>0 else (-1 if force.lateral<0 else 0)
            correction=(candidate-visual)+shift
            self.log("recalculate",previous=candidate,previous_visual=visual,correction=correction,
                     feedback=feedback)
        raise Halt("REVIEW_PENDING","trial_limit")

    def run(self,job,goal,*,brief="",scheduler=None):
        if self.started:
            raise RuntimeError("Use a fresh executor for each job")
        self.started=True
        standalone = scheduler and goal in SIM_SINGLE
        if (not standalone and goal not in RECIPES and goal!="survey") or not isinstance(job,str) or not 1<=len(job)<=64:
            raise ValueError("Invalid job or unknown recipe")
        if not isinstance(brief,str) or len(brief)>CONFIG.planning.max_plan_bytes or (goal=="survey")!=bool(brief.strip()):
            raise ValueError("A bounded brief is required only for survey")
        self.job,self.goal=job,goal
        self.initial=self.station.snapshot()
        previous=self.ledger.open_job(job,encode([goal,brief]),self.initial.station)
        if previous:
            return self.report(*previous)
        def supervise(steps):
            self.progress=ProgressSupervisor(steps,self.log,now=self.now,reasoning=self.rounds)
            self.recovery=RecoveryManager(self.progress,self.reasoner)
        if goal in RECIPES or standalone:
            required_steps = SIM_SINGLE[goal] if standalone else RECIPES[goal]
            if scheduler and goal == "reframe_sim":
                required_steps = ("measure", "verify_frame")  # already centered may skip motion
            supervise(required_steps)
        try:
            origin=self.snapshot()
            if "observe" not in self.station.capabilities:
                raise Halt("BLOCKED","missing_capability")
            recipe=self.choose_recipe(origin,brief) if goal=="survey" else goal
            self.allow_bearing=recipe in ("reframe_sim","probe_sim")
            if self.max_commands is None:
                self.max_commands = PROBE.max_commands if recipe == "probe_sim" else REFRAME.max_commands
            if not self.progress:
                supervise(RECIPES[recipe])
            required={"observe"}
            if recipe not in ("inspect", "measure"):
                required.add("preview")
            if self.allow_bearing:
                from .sim import VirtualStation
                if not isinstance(self.station,VirtualStation) or origin.extended:
                    raise Halt("BLOCKED","simulation_start_required")
                required.add("simulate")
            if recipe=="probe_sim":
                required.update(("probe","force"))
            if not required<=self.station.capabilities:
                raise Halt("BLOCKED","missing_capability")
            self.log("bound_recipe",name=recipe)
            if standalone:
                self.allow_bearing = True
            steps = scheduler.simulation(self.progress, self.station, RECIPES) if scheduler else RECIPES[recipe]
            for step in steps:
                if scheduler:
                    if self.snapshot() != origin:
                        raise Halt("BLOCKED", "stale_advice")
                    if step == "measure" and "measure" in self.progress.completed:
                        self.vision.clear()
                self.stage=step
                method=self.method if step in ("measure","check_quality","verify_frame") else step
                self.progress.begin(step,method)
                facts={}
                self.log("skill",name=step)
                if step in ("measure","check_quality","verify_frame"):
                    if step=="measure":
                        if scheduler and scheduler.choices[-1] not in ("reframe_sim", "probe_sim"):
                            # A read-only choice must never scan by moving the station.
                            observation=self.localize(origin,fine=False)
                        else:
                            origin,observation=self.initial_observation(origin)
                    else:
                        observation=self.localize(origin,fine=step=="check_quality")
                    method=observation.method
                    facts=dict(frame=observation.frame,precision=observation.precision,
                               center_error_px=observation.center_error_px)
                    if step=="verify_frame" and observation.center_error_px > REFRAME.max_center_error_px:
                        raise Halt("REVIEW_PENDING","target_not_centered")
                elif step=="check_view":
                    ticket=self.preview(origin,self.view_goal(origin,fine=False),False)
                    facts=dict(destination=ticket.destination,approved=ticket.approved)
                elif step=="follow_view":
                    origin=self.follow_view(origin,suggest=scheduler is None)
                    facts=dict(slot=origin.slot,verified_commands=self.commands)
                elif step=="probe_cycle":
                    bundled = scheduler is not None and scheduler.choices[-1] == "probe_sim"
                    origin,facts=self.probe_cycle(origin,bundled=bundled)
                elif step=="verify_return":
                    if self.snapshot(True)!=origin or origin.extended:
                        raise Halt("RECONCILE","return_unverified")
                    facts=dict(returned_slot=origin.slot,extended=origin.extended,verified_commands=self.commands)
                else:
                    raise Halt("BLOCKED","unknown_skill")
                self.progress.confirm(step,method,**facts)
            self.stage="final_check"
            if self.snapshot()!=origin or (recipe!="probe_sim" and not self.vision.valid(origin)):
                raise Halt("REVIEW_PENDING","stale_at_review")
            status,note="VERIFIED_SIM",recipe
        except StepRejected as err:
            status,note="BLOCKED",str(err)
        except Halt as err:
            status,note=err.status,err.note
            if self.progress:
                advice={"RECONCILE":"reconcile","SAFETY_HOLD":"hold","WAIT_HANDOFF":"hold"}
                self.progress.advise(self.stage,note,[advice.get(status,"review")],err,final=True)
        except NeedsRepair as err:
            status,note="WAITING_FOR_INPUT",err.code
        except Exception as err:
            pending=self.ledger.unsettled(job)
            status,note=("RECONCILE" if pending else "WAITING_FOR_INPUT"),diagnose(err)
            if self.progress:
                self.progress.advise(self.stage,note,["reconcile" if pending else "repair"],err,final=True)
        self.log("end",status=status,note=note)
        self.ledger.finish(job,status,note)
        return self.report(status,note)
