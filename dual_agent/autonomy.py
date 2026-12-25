"""ExecuteAgent's persistent mission loop. Human advice is optional and asynchronous."""
from contextlib import closing
from copy import copy
import hashlib
import json
from pathlib import Path
import re
import os
import sqlite3
import sys
from time import sleep
from uuid import uuid4
from .config import CONFIG
from .journal import encode
from .monitor import current
from .handoff import HumanGate
from .mission_recovery import model_repair
from .dynamic import single_goals
from .reasoning import PlanError,ReasoningAgent,ToolPlan,VISUAL
from .runtime import RECIPES
from .sim import VirtualStation
from .supervision import ReasoningRounds

SUCCESS={"VERIFIED_SIM","OBSERVED"}
LOCKED={"SAFETY_HOLD","WAIT_HANDOFF","RECONCILE"}
RESUMABLE={"DEGRADED","WAITING_FOR_INPUT","REVIEW_PENDING"}

class MissionControl:
    """One queued reply per paused mission. Commands and code are not accepted as input."""
    def __init__(self,root):
        root=Path(root)
        root.mkdir(exist_ok=True,parents=True)
        self.path=root/"missions.sqlite"
        with closing(self.connect()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS missions(job TEXT PRIMARY KEY, state TEXT, data TEXT, reply TEXT);
            CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, job TEXT, data TEXT);
            """)

    def connect(self):
        return sqlite3.connect(self.path,timeout=10)

    def publish(self,job,state,**fields):
        data=dict(job=job,state=state,**fields)
        with closing(self.connect()) as db,db:
            db.execute("""INSERT INTO missions VALUES(?,?,?,NULL)
                       ON CONFLICT(job) DO UPDATE SET state=excluded.state,data=excluded.data,reply=NULL""",
                       (job,state,encode(data)))
            db.execute("INSERT INTO history(job,data) VALUES(?,?)",(job,encode(data)))
        return data

    def status(self,job):
        with closing(self.connect()) as db:
            row=db.execute("SELECT data FROM missions WHERE job=?",(job,)).fetchone()
        if not row:
            raise ValueError("unknown mission")
        return json.loads(row[0])

    def advise(self,job,advice,*,sensor=None,target=None):
        if not isinstance(advice,str) or not advice.strip() or len(advice.encode())>CONFIG.mission.max_advice_bytes:
            raise ValueError(f"Provide a short suggestion (up to {CONFIG.mission.max_advice_bytes} bytes)")
        if sensor is not None and sensor not in VirtualStation.SENSORS:
            raise ValueError("unknown simulated sensor condition")
        if target is not None and (not target.strip() or len(target)>CONFIG.vision.segment.max_target_chars):
            raise ValueError("invalid target")
        payload=encode(dict(advice=advice.strip(),sensor=sensor,target=target))
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT state,data,reply FROM missions WHERE job=?",(job,)).fetchone()
            if not row or row[0]!="PAUSED" or row[2]:
                raise ValueError("mission is not awaiting advice")
            domain=json.loads(row[1])["domain"]
            if (sensor and domain!="sim") or (target and domain!="vision"):
                raise ValueError("hint does not match mission domain")
            db.execute("UPDATE missions SET reply=? WHERE job=?",(payload,job))
            db.execute("INSERT INTO history(job,data) VALUES(?,?)",(job,payload))
        return {"job":job,"queued":True}

    def wait(self,job,ready):
        while True:
            with closing(self.connect()) as db:
                row=db.execute("SELECT reply FROM missions WHERE job=?",(job,)).fetchone()
            if row and row[0]:
                return json.loads(row[0])
            if ready():
                return {"advice":"","automatic":True}
            sleep(CONFIG.mission.poll_interval_s)

def run(executor,*,job=None,**options):
    if options.get("resume") and not job:
        raise ValueError("resume needs a job ID")
    job=job or uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",job):
        raise ValueError("invalid job")
    locks=executor.root/".mission-locks"
    locks.mkdir(exist_ok=True)
    with (locks/(job+".lock")).open("a+b") as owner:
        try:
            if os.name=="nt":
                import msvcrt
                owner.seek(0)
                msvcrt.locking(owner.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("mission active, use status or advise") from exc
        session=copy(executor)
        session.reasoner=copy(executor.reasoner)
        session.reasoner.supervised=True
        try:
            return _supervise(session,job=job,**options)
        except KeyboardInterrupt:
            MissionControl(executor.root).publish(job,"CANCELLED")
            raise

def _supervise(executor,*,job,task=None,brief="",station=None,frame=None,target=None,
        threshold=CONFIG.vision.segment.threshold,resume=False,on_pause=None,dynamic=False):
    if (task is None)==(not brief.strip()) or (station is None)==(frame is None):
        raise ValueError("Provide a goal and exactly one of station or frame")
    if station is not None and not isinstance(station,VirtualStation):
        raise ValueError("Use a virtual station for simulation")
    if resume and (station is not None or not job):
        raise ValueError("Resume needs a vision job ID")
    domain="sim" if station is not None else "vision"
    goals = set(RECIPES if station else VISUAL)
    if dynamic:
        goals.update(single_goals(goals))
    if task is not None and task not in goals:
        raise PlanError("recipe_not_allowed")
    control=MissionControl(executor.root)
    gate=HumanGate(control,domain=domain,job=job)
    questions=0
    repairs={}
    revision=0
    hint=""
    active_job=job
    plan=None
    rounds=ReasoningRounds()
    while True:
        control.publish(job,"RUNNING",domain=domain,execution_job=active_job,questions=questions,
                        reasoning=rounds.summary())
        available=set(RECIPES if station else VISUAL)
        if frame is not None:
            if frame.depth_m is None or frame.K is None:
                available&={"segment"}
            if not target:
                available-={"segment","locate"}
        failure_note="no_matching_plan"
        if plan is None:
            goal=brief if not hint or task else brief+"\n补充建议 "+hint
            try:
                plan=executor.reasoner.plan(goal,available,task,rounds=rounds,dynamic=dynamic)
            except Exception as failure:
                failure_note=str(failure)[:150] if isinstance(failure,PlanError) else type(failure).__name__
                # Exhaust deterministic local routing before requesting human help.
                for text in (hint,brief):
                    if not text or task:
                        continue
                    try:
                        candidate=ReasoningAgent().plan(text,available,rounds=rounds,dynamic=dynamic)
                        if str(failure).startswith("tool_") and not isinstance(candidate,ToolPlan):
                            continue
                        plan=candidate
                        break
                    except Exception:
                        continue
        if plan is None:
            result=dict(status="PLAN_PENDING",note=failure_note)
        else:
            try:
                result=executor.execute(active_job,plan,station=station,frame=frame,target=target,
                                        threshold=threshold,brief=brief,resume=resume,rounds=rounds,dynamic=dynamic)
            except Exception as exc:
                # An unexpected simulator failure may follow a submission. Never replay it.
                result=dict(status="RECONCILE" if station else "PLAN_PENDING",
                            note=str(exc)[:160] if isinstance(exc,PlanError) else type(exc).__name__)
        execution=result.get("execution",result)
        status=execution["status"]
        if status in SUCCESS:
            control.publish(job,"COMPLETED",domain=domain,execution_job=active_job,
                            outcome=status,questions=questions,reasoning=rounds.summary())
            result["mission_job"]=job
            return result
        reason=execution.get("note")
        progress=result.get("progress") or {}
        held=status in LOCKED
        question=None
        # A new execution ID must never repeat a previously submitted motion.
        submitted=bool(station and station.sent)
        pending = progress.get("remaining") or []
        stage = (progress.get("last_advice") or {}).get("stage") or (pending[0] if pending else "planning")
        if not held:
            proposal=model_repair(executor.reasoner,domain=domain,status=status,reason=reason,
                goal=plan.recipe if plan else task,brief=brief,progress=progress,
                can_retry=not submitted,attempt=repairs.get(stage,0)+progress.get("stage_replans",{}).get(stage,0))
            if proposal:
                choice,text=proposal
                if choice=="retry":
                    repairs[stage]=repairs.get(stage,0)+1
                    hint=text
                    executor.reasoner.hint=hint
                    if plan and domain=="vision" and status in RESUMABLE:
                        resume=True
                    else:
                        if plan:
                            revision+=1
                            active_job=f"{job[:35]}-{hashlib.sha256(job.encode()).hexdigest()[:12]}-r{revision}"
                        plan=None
                        resume=False
                    continue
                question=text
        baseline=(station.sensor,station.target_slot,station.snapshot().scene) if station else None
        def ready():
            if status=="WAIT_HANDOFF":
                return not station.snapshot().occupied
            if station and not held:
                return baseline!=(station.sensor,station.target_slot,station.snapshot().scene)
            return False
        while True:
            ask = questions < CONFIG.mission.max_questions
            if ask:
                questions+=1
            state=control.publish(job,"PAUSED",domain=domain,execution_job=active_job,
                    outcome=status,reason=reason,questions=questions,reasoning=rounds.summary(),
                    completed=progress.get("completed",[]),remaining=progress.get("remaining",[]),
                    suggestion=result.get("next_action") or progress.get("last_proposal"),
                    diagnosis=progress.get("last_advice"),
                    question=(question or f"当前任务暂时等待，原因是 {reason}。请提供能帮助继续的线索或新的观测条件。"
                              if ask else None))
            trace=current.get()
            if trace:
                trace.emit("pause",job=job,locked=held,message=f"{job} · {status} · {state['question'] or reason}")
            if on_pause and ask:
                on_pause(state)
            else:
                print(f"任务 {job} 暂停 · {status} · {state['question'] or reason}",file=sys.stderr,flush=True)
            print("等待现场条件恢复，可输入 /cancel 取消。" if held else
                  "可输入简短建议或 /retry，输入 /cancel 取消。",file=sys.stderr,flush=True)
            reply=gate.wait_for_mission(ready,held)
            if not held or ready():
                break
            # A text reply never resolves an uncertain receipt or a protection state.
        if trace:
            trace.emit("resume",job=job,message="已收到建议或检测到现场条件变化")
        repairs.pop(stage,None)
        hint=reply["advice"]
        executor.reasoner.hint=hint
        if station is not None and reply.get("sensor"):
            station.sensor=reply["sensor"]
        new_target=reply.get("target") or target
        if plan and domain=="vision" and status in RESUMABLE and new_target==target:
            resume=True
        else:
            resume=False
            if plan:
                revision+=1
                tag=hashlib.sha256(job.encode()).hexdigest()[:12]
                active_job=f"{job[:35]}-{tag}-r{revision}"
            plan=None
        target=new_target
