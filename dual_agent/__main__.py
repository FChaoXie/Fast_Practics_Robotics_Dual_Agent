"""Run from the project root with python -m dual_agent."""
import argparse
from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import uuid
from .config import CONFIG
from .execution import ExecuteAgent
from .vision_tools import ROOT,VENDOR,RGBD,LocalModels
from .reasoning import ALL,VISUAL,ReasoningAgent,planner_provider,PlanError
from .sim import VirtualStation
from .service import ServiceModels,ServiceError
from .autonomy import MissionControl
from .dynamic import SIM_SINGLE, VISION_SINGLE

def doctor(models):
    import torch
    paths=[models.home/"sam3"/"model.safetensors",models.home/"lingbot-depth"/"model.pt",
           VENDOR/"mdm/model/v2.py"]
    return {"python":sys.executable,"packages":{p:importlib.metadata.version(p)
            for p in ["torch","torchvision","transformers","numpy","pillow","xformers"]},
            "cuda":torch.cuda.is_available(),"torch_cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "file_sizes":{str(p):p.stat().st_size if p.is_file() else None for p in paths}}

def main(argv=None):
    parser=argparse.ArgumentParser(description="Two agents. Local visual inference and simulated actions only.")
    parser.add_argument("mode",choices=["doctor","sim","vision","status","advise"])
    parser.add_argument("--advice",help="Short suggestion for a paused mission")
    parser.add_argument("--dynamic", action="store_true",
                        help="Prefer complete skills or request individual steps from feedback (sim or vision)")
    parser.add_argument("--once",action="store_true",help="Return a single execution snapshot for diagnostics")#是否直接执行一次，还是交互式执行
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--task",choices=[*ALL, *SIM_SINGLE, *VISION_SINGLE])
    group.add_argument("--brief")
    parser.add_argument("--planner",choices=["auto","local","chat"],default="auto")
    parser.add_argument("--monitor",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--job")
    parser.add_argument("--resume",action="store_true",help="Resume a pending, identical read-only vision job")
    parser.add_argument("--runs",type=Path,default=ROOT/"runs")
    parser.add_argument("--model-root",type=Path)
    parser.add_argument("--backend",choices=["service","inprocess"],default="service")
    parser.add_argument("--device",choices=["auto","cuda","cpu"],default="auto")
    parser.add_argument("--sample",type=int,choices=range(8))
    parser.add_argument("--rgb",type=Path)
    parser.add_argument("--depth",type=Path)
    parser.add_argument("--K",type=Path,help="3x3 pixel intrinsics text file")
    parser.add_argument("--units-per-m",type=float,default=1000.)
    parser.add_argument("--target",help="SAM3 text prompt, e.g. floor")
    parser.add_argument("--threshold",type=float,default=CONFIG.vision.segment.threshold)
    parser.add_argument("--split",action="store_true")
    parser.add_argument("--slot",type=int,choices=range(4),default=3)
    parser.add_argument("--contact-slot",type=int,choices=range(4),help="Hidden simulated contact position")
    parser.add_argument("--sensor",choices=VirtualStation.SENSORS,help="Synthetic camera condition")
    parser.add_argument("--occupied",action="store_true")
    parser.add_argument("--fault",choices=["timeout","lost","false_ack","blocked","changed","interrupted"])
    args=parser.parse_args(argv)
    if args.task and args.task not in ALL and not args.dynamic:
        parser.error("standalone measure and check_depth require --dynamic")
    if args.dynamic and args.mode not in ("sim","vision"):
        parser.error("--dynamic requires sim or vision")
    if args.mode in ("status","advise"):
        if not args.job or (args.mode=="advise" and not args.advice):
            parser.error("status and advise require --job, advise also needs --advice")
        control=MissionControl(args.runs)
        result=control.status(args.job) if args.mode=="status" else control.advise(
            args.job,args.advice,sensor=args.sensor,target=args.target)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    model_class=ServiceModels if args.mode=="vision" and args.backend=="service" else LocalModels
    models=model_class(args.model_root,args.device)
    if args.mode=="doctor":
        info=doctor(models)
        print(json.dumps(info,ensure_ascii=False,indent=2))
        return 0 if all(info["file_sizes"].values()) else 1
    if not args.task and not args.brief:
        parser.error("Provide --task or --brief")
    if args.planner=="chat" and not (args.brief or args.dynamic):
        parser.error("--planner chat needs --brief or --dynamic")
    if not 0<args.threshold<1:
        parser.error("threshold must be between zero and one")
    if args.resume and (not args.job or args.mode!="vision"):
        parser.error("Only vision --job ID can use --resume")
    job=args.job or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid.uuid4().hex[:10])
    permitted=set(VISUAL) if args.mode=="vision" else set(ALL)-set(VISUAL)
    if args.mode=="vision" and args.sample is None:
        if args.depth is None or args.K is None:
            permitted&={"segment"}
    if args.mode=="vision" and not args.target:
        permitted-={"segment","locate"}
    planner=ReasoningAgent(planner_provider(args.planner) if args.brief or (args.dynamic and args.planner=="chat") else None)
    frame=station=None
    if args.mode=="vision":
        if args.sample is not None:
            if any([args.rgb,args.depth,args.K]):
                parser.error("Do not mix --sample with external inputs")
            frame=RGBD.sample(args.sample)
        else:
            if not args.rgb:
                parser.error("Provide --sample or --rgb")
            frame=RGBD.load(args.rgb,args.depth,args.K,args.units_per_m)
    else:
        station=VirtualStation(batch=not args.split,fault=args.fault,target_slot=args.slot,
                               contact_slot=args.contact_slot,sensor=args.sensor or "normal")
        if args.occupied:
            station.change(occupied=True)
    executor=ExecuteAgent(args.runs,models,reasoner=planner)
    options=dict(job=job,frame=frame,target=args.target,station=station,threshold=args.threshold,
                 brief=args.brief or "",resume=args.resume,dynamic=args.dynamic)
    from .monitor import episode
    with episode(args.runs,args.brief or args.task,args.monitor,frame) as trace:
        return execute_task(args,executor,planner,permitted,options,trace)

def execute_task(args,executor,planner,permitted,options,trace):
    if args.once:
        out=executor.execute(plan=planner.plan(args.brief or "",permitted,args.task,dynamic=args.dynamic),**options)
    else:
        def notify(state):
            print(json.dumps(state,ensure_ascii=False),file=sys.stderr,flush=True)
        out=executor.run(task=args.task,on_pause=notify,**options)
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    status=out["execution"]["status"] if "execution" in out else out["status"]
    if trace:
        trace.emit("result",status=status)
    return 0 if status in ("VERIFIED_SIM","OBSERVED") else 2

if __name__=="__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("已由操作员取消任务",file=sys.stderr)
        sys.exit(130)
    except (ValueError,FileNotFoundError,ServiceError) as exc:
        print(json.dumps({"status":"BLOCKED","reason":str(exc)},ensure_ascii=False),file=sys.stderr)
        sys.exit(2)
