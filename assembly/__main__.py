"""Capture three registered streams and exercise the same interface used by planners."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .client import Sim
from dual_agent.monitor import current, episode


def record(sim, path):
    fs = sim.capture()
    if current.get():
        current.get().snapshot(fs,path.name)
    canvas = Image.new('RGB',(1500,355),'#102133')
    labels = ImageDraw.Draw(canvas)
    for i,(name,f) in enumerate(fs.items()):
        folder = path/name
        folder.mkdir(parents=True,exist_ok=False)
        img = Image.fromarray(f.rgb)
        img.save(folder/'rgb.png')
        np.save(folder/'depth_m.npy', f.depth_m, allow_pickle=False)
        np.savetxt(folder/'intrinsics.txt',f.K)
        info = dict(stamp=f.stamp,operator_T_camera=f.operator_T_camera.tolist(),
                    depth='optical Z, metres, 0 invalid', axes='right down forward')
        (folder/'frame.json').write_text(json.dumps(info,indent=2)+'\n')
        canvas.paste(img.resize((500,312)),(500*i,0))
        labels.text((500*i+15,327), f"{name}    RGB-D    t={f.stamp:.4f} s",fill='white')
    canvas.save(path/'preview.jpg',quality=94)
    return fs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=['peg','lpeg','ram'])
    p.add_argument('--rig',type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--clearance-mm',type=float,help='peg diametral clearance or L profile width difference')
    p.add_argument('--out',type=Path)
    p.add_argument('--ideal-depth',action='store_true')
    p.add_argument('--realtime',action='store_true')
    p.add_argument('--mode',choices=['capture','scan','attempt'],default='scan')
    p.add_argument('--monitor',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--runs',type=Path,default=Path(__file__).resolve().parents[1]/'runs',
                   help='Monitoring output root')
    args = p.parse_args()
    if args.task=="ram" and args.clearance_mm is not None:
        p.error('--clearance-mm applies to pegs only')
    out = args.out or Path("runs")/datetime.now().strftime("piper-"+args.task+"-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True,exist_ok=False)
    with episode(args.runs,f"PiPER · {args.task} / {args.mode}",args.monitor) as trace, Sim(
            args.task,rig=args.rig,seed=args.seed,noise=not args.ideal_depth,realtime=args.realtime,
            clearance_mm=args.clearance_mm) as sim:
        sim.watch_motion(trace)
        if trace:
            from dual_agent.motion import pack
            trace.emit("arms",states={name:pack(sim.state(name)) for name in ("operator","observer")})
        print(out.resolve(), flush=True)
        frames = record(sim,out/'start')
        if args.mode=='scan':
            q = sim.state('observer').q
            q[0] += .14
            sim.move_j('observer',q)
            updated = record(sim,out/'scan')
            print("observer camera displacement (m)",
                  np.linalg.norm(updated['right_wrist'].operator_T_camera[:3,3]
                                 - frames['right_wrist'].operator_T_camera[:3,3]))
        if args.mode=='attempt':
            from .demo import attempt
            attempt(sim,args.task,frames,lambda tag: record(sim,out/tag))


if __name__=='__main__':
    main()
