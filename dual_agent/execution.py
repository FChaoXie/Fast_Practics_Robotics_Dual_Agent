"""Execute Agent: capability binding, dispatch, audit, and factual validation."""
from dataclasses import asdict, replace
from copy import copy
from io import BytesIO
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import hashlib
import json
import re
import numpy as np
from .config import CONFIG
from .journal import Journal,encode
from .dynamic import DynamicSteps, SIM_SINGLE, VISION_SINGLE
from .runtime import LocalExecutor,RECIPES
from .reasoning import ALL,PlanError,ReasoningAgent,wants_contact,ToolPlan
from .toolmaking import ToolStore,ToolError,validate,visual_inputs,SOURCES,SIM_SOURCES,POLICIES
from .supervision import ProgressSupervisor,RecoveryManager,NeedsRepair,diagnose
from .vision_tools import fingerprint,analyze

def digest(path):
    hasher=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            hasher.update(block)
    return hasher.hexdigest()

def atomic_file(dest,write):
    tmp=dest.with_name("."+uuid4().hex+".tmp")
    output=tmp.open("xb")
    try:
        with output:
            write(output)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

class ExecuteAgent:
    def __init__(self,root,models,*,reasoner=None):
        self.root=Path(root)
        self.root.mkdir(exist_ok=True,parents=True)
        self.models=models
        self.reasoner=reasoner or ReasoningAgent()
        self.reasoner.store=ToolStore(self.root)

    def run(self,**mission):
        """Supervise a goal through completion, including paused intervals."""
        from .autonomy import run
        return run(self,**mission)

    def execute(self,job,plan,*,frame=None,target=None,station=None,threshold=CONFIG.vision.segment.threshold,brief="",resume=False,rounds=None,dynamic=False):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",job):
            raise ValueError("Invalid job ID")
        derived=isinstance(plan,ToolPlan)
        if derived:
            supported=SIM_SOURCES if station is not None else set(SOURCES)-SIM_SOURCES
            tool=validate(plan.tool.spec(),supported)
            if (plan.recipe!="derived" or plan.steps!=tool.steps() or not set(plan.sources)<=supported
                    or tool.source not in plan.sources):
                raise PlanError("invalid_derived_plan")
            if plan.source=="cache":
                if self.reasoner.store.get(plan.need,plan.sources)!=tool:
                    raise PlanError("tool_cache_changed")
            elif (not plan.admission or plan.admission.basis!="missing" or not plan.admission.requested
                  or not set(plan.admission.requested)<=dict(tool.outputs).keys()):
                raise PlanError("tool_creation_unapproved")
        elif dynamic:
            registry = {**ALL, **SIM_SINGLE, **VISION_SINGLE}
            if plan.recipe not in registry:
                raise PlanError("unregistered_steps")
            plan = replace(plan, steps=registry[plan.recipe])  # canonical input requirements
        elif plan.recipe not in ALL or plan.steps!=ALL[plan.recipe]:
            raise PlanError("unregistered_steps")
        reasoner=copy(self.reasoner)
        reasoner.rounds=rounds or replace(plan.reasoning)
        # In dynamic mode the recipe identifies the goal. Never dispatch supplied steps.
        scheduler = None
        if dynamic and not derived:
            scheduler = DynamicSteps(reasoner, plan.recipe, brief, getattr(plan, "first", None))

        def plan_record():
            record = asdict(plan)
            if scheduler:
                record.update(dynamic=True, steps=list(scheduler.history), choices=list(scheduler.choices))
            return record

        if plan.recipe in RECIPES or plan.recipe in SIM_SINGLE or (derived and station is not None):
            if resume:
                raise PlanError("motion_resume_not_allowed")
            from .sim import VirtualStation
            if not isinstance(station,VirtualStation) or frame is not None:
                raise PlanError("simulation_station_required")
            journal=Journal(self.root/"simulation.sqlite")
            try:
                binding={"profile":sorted(station.capabilities),"sensor":station.sensor,
                         "contact_slot":station.contact_slot,
                         "target_slot":station.target_slot,"fault":station.fault,"occupied":station.state.occupied,
                         "initial_slot":station.state.slot,"brief":brief}
                if scheduler:
                    binding["dynamic"] = True
                if derived and tool.source not in POLICIES:
                    return self._measurement(journal,job,plan,station,binding,reasoner)
                if derived:
                    binding["motion_policy"]=tool.version()
                station.state=replace(station.state,station=encode(binding))
                reasoner.tool_log=lambda event,**kw:journal.log(job,event,**kw)
                runner=LocalExecutor(station,station,journal,reasoner=reasoner)
                if derived:
                    runner.motion_policy=tool
                    runner.motion_need=plan.need
                    if plan.admission:
                        journal.log(job,"tool_gate",**asdict(plan.admission))
                recipe=plan.recipe if not derived else ("probe_sim" if tool.source=="motion" else "reframe_sim")
                report=runner.run(job,recipe,scheduler=scheduler)
                if derived and report.status=="VERIFIED_SIM" and runner.commands:
                    try:
                        reasoner.store.put(plan.need,plan.sources,runner.motion_policy)
                    except OSError:
                        journal.log(job,"tool_cache_error",name=tool.name)
                events = journal.events(job)
                if scheduler and runner.progress is None:
                    scheduler.choices = [e["step"] for e in events if e["event"] == "step_choice"]
                    scheduler.history = [e["step"] for e in events if e["event"] == "step_dispatch"] or scheduler.choices
                return {"job":job,"plan":plan_record(),"execution":asdict(report),
                        "progress":runner.progress.summary() if runner.progress else None,
                        "local_waypoint_checks":station.interlocks,"events":events}
            finally:
                journal.close()
        if frame is None or station is not None:
            raise PlanError("image_input_required")
        if "segment" in plan.steps and (not target or not target.strip() or len(target)>CONFIG.vision.segment.max_target_chars):
            raise PlanError("provide_target")
        if not 0<threshold<1:
            raise PlanError("invalid_threshold")
        need_depth="refine" in plan.steps or "check_depth" in plan.steps or (derived and tool.source=="raw_depth")
        frame.check(need_depth)
        signature=fingerprint(frame,need_depth)
        binding=encode([plan.recipe,signature,target,threshold,str(self.models.home),brief]+
                       ([tool.source,plan.need] if derived else [])+(["dynamic"] if scheduler else []))
        db=Journal(self.root/"vision.sqlite")
        out=self.root/job
        try:
            prior=db.open_job(job,binding,"local_rgbd",resume=resume)
            if prior:
                return {"job":job,"status":prior[0],"note":prior[1],"replayed":True,
                        "report":str(out/"report.json") if (out/"report.json").exists() else None}
            def log(event,**kw):
                db.log(job,event,**kw)
            start=perf_counter()
            progress=ProgressSupervisor(plan.steps,log,reasoning=reasoner.rounds)
            reasoner.tool_log=log
            recovery=RecoveryManager(progress,reasoner)
            try:
                out.mkdir(exist_ok=resume)
                if out.is_symlink():
                    raise ValueError("refuse symbolic output directory")
                saved={}
                if resume:
                    saved=self._resume(out,signature,log)
                log("plan",brief=brief,**plan_record())
                arrays,result,problem=analyze(frame,plan.steps,target,self.models,log,threshold,
                                              recovery=recovery,saved=saved,scheduler=scheduler)
                if derived and not problem:
                    try:
                        result["tool_result"]=self._compute(reasoner,plan,progress,log,
                            lambda:visual_inputs(tool,frame,arrays))
                    except (ToolError,PlanError) as exc:
                        problem="derived_tool_failed"
                        result["incomplete"]["compute"]=problem
                        log("tool_unavailable",reason=str(exc)[:96])
                        progress.advise("compute",problem,["repair"],exc,final=True)
                if "decision" not in result["incomplete"] and problem!="derived_tool_failed" and (problem or progress.degraded or wants_contact(brief)):
                    instances=result.get("instances",0)
                    options=["probe","move_view"] if instances==1 else ["move_view"]
                    facts=dict(instances=instances,missing=progress.remaining(),
                               available=list(progress.methods),
                               reason=problem or ("partial_depth" if progress.degraded else "contact_feedback"))
                    result["next_action"]=progress.propose(reasoner,"visual_followup",options,facts,
                                                          scope="proposal_only")
                path=out/"evidence.npz"
                def persist(writer):
                    # ZIP rewrites its headers. Object storage accepts sequential writes.
                    with BytesIO() as buffer:
                        writer(buffer, **arrays)
                        atomic_file(path, lambda output: output.write(buffer.getbuffer()))
                        return hashlib.sha256(buffer.getbuffer()).hexdigest()
                checksum=recovery.read("save","compressed",lambda:persist(np.savez_compressed),
                            alternatives={"save_plain":lambda:persist(np.savez)},nested=True)
                if progress.tried.get("save"):
                    log("save_recovered",format="npz")
                    progress.stalled=0
                if problem:
                    visual={"no_detection","insufficient_support","no_completion"}
                    status="REVIEW_PENDING" if set(result["incomplete"].values())<=visual else "WAITING_FOR_INPUT"
                else:
                    status="DEGRADED" if progress.degraded else "OBSERVED"
                note=problem or ("local_holes" if progress.degraded else "read_only")
                if status in {"WAITING_FOR_INPUT","REVIEW_PENDING","DEGRADED"}:
                    log("checkpoint",validated=progress.summary()["completed"],
                        resume="same job, same input, explicit resume only")
                report=dict(job=job,status=status,note=note,plan=plan_record(),input_sha256=signature,
                            duration_ms=round((perf_counter()-start)*1000,2),evidence=str(out/"evidence.npz"),
                            evidence_sha256=checksum,progress=progress.summary(),**result)
                log("result",status=status,note=note)
                report["events"]=db.events(job)
                data=(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf8")
                atomic_file(out/"report.json",lambda output:output.write(data))
            except Exception as exc:
                log("failure",error_type=type(exc).__name__)
                if not isinstance(exc,NeedsRepair):
                    progress.advise("save" if isinstance(exc,OSError) else "pipeline",diagnose(exc),
                                    ["check_storage" if isinstance(exc,OSError) else "repair"],exc,final=True)
                status,note="WAITING_FOR_INPUT",diagnose(exc)
                report=dict(job=job,status=status,note=note,progress=progress.summary(),events=db.events(job))
            db.finish(job,status,note)
            return report
        finally:
            db.close()

    @staticmethod
    def _compute(reasoner,plan,progress,log,make_inputs):
        if plan.admission:
            log("tool_gate",**asdict(plan.admission))
        for reason in plan.build_errors:
            log("tool_design_rejected",reason=reason)
        progress.begin("compute",plan.tool.name)
        result=reasoner.compute(plan.tool,plan.need,plan.sources,make_inputs,log,cached=plan.source=="cache")
        progress.confirm("compute",result["name"],rows=len(result["rows"]),version=result["version"])
        return result

    def _measurement(self,db,job,plan,station,binding,reasoner):
        def log(event,**kw):
            db.log(job,event,**kw)
        origin=station.snapshot()
        prior=db.open_job(job,encode([plan.tool.source,plan.need]),encode([binding,asdict(origin)]))
        if prior:
            return dict(job=job,execution=dict(status=prior[0],note=prior[1],submissions=0),replayed=True)
        progress=ProgressSupervisor(plan.steps,log,reasoning=reasoner.rounds)
        reasoner.tool_log=log
        manager=RecoveryManager(progress,reasoner)
        report=dict(job=job,plan=asdict(plan))
        try:
            def sample():
                values={k:float(getattr(origin,k)) for k in ("slot","extended","healthy","occupied","permit")}
                if plan.tool.source=="force":
                    if "force" not in station.capabilities:
                        raise ToolError("missing_force")
                    f=station.force()
                    if f.source!=origin or not 0<=station.now()-f.captured<CONFIG.recipes.probe_sim.force_max_age_s:
                        raise ToolError("stale_force")
                    values={k:values[k] for k in ("slot","extended")}
                    values.update(normal=float(f.normal),lateral=float(f.lateral))
                if station.snapshot()!=origin or not all(np.isfinite(v) for v in values.values()):
                    raise ToolError("invalid_sample")
                return values
            values=manager.read("compute",plan.tool.source,sample,nested=True)
            report["tool_result"]=self._compute(reasoner,plan,progress,log,lambda:[(values,{})])
            status,note="VERIFIED_SIM","derived_measurement"
        except Exception as exc:
            status,note="WAITING_FOR_INPUT","derived_tool_failed"
            log("tool_unavailable",error_type=type(exc).__name__)
            progress.advise("compute",note,["repair"],exc,final=True)
        db.finish(job,status,note)
        report.update(execution=dict(status=status,note=note,submissions=0),
                      progress=progress.summary(),events=db.events(job))
        return report

    def _resume(self,out,signature,log):
        saved={}
        try:
            doc=json.loads((out/"report.json").read_text(encoding="utf8"))
            if (doc["input_sha256"]!=signature or doc["job"]!=out.name
                    or doc["evidence_sha256"]!=digest(out/"evidence.npz")):
                raise ValueError("checkpoint binding")
            if "service" in doc:
                if self.models.current_instance()!=doc["service"]["instance"]:
                    raise ValueError("service changed")
                saved.update(doc["service"])
            done=doc["progress"]["completed"]
            with np.load(out/"evidence.npz",allow_pickle=False) as data:
                if "segment" in done:
                    saved.update(masks=data["masks"],scores=data["scores"])
                if "refine" in done and "depth_predicted_m" in data:
                    saved["depth_predicted_m"]=data["depth_predicted_m"]
        except Exception as exc:
            log("checkpoint_rejected",error_type=type(exc).__name__)
            saved={}
        log("resume",reused=list(saved))
        return saved
