"""Sensor-only, axis-aligned baseline on this virtual bench. No task-success oracle."""
import numpy as np
from .ports import Workcell


def patches(frames, task):
    ram = task == 'ram'
    patches = [[],[]]
    for camera in ('left_wrist','right_wrist'):
        f = frames[camera]
        r,g,b = f.rgb.astype(float).transpose(2,0,1)
        regions = ([(g>1.25*b,.031), (g>1.25*b,.002)] if ram else
                   [((r>1.5*b)&(r>=g),.044), (b>1.35*g,.022)])
        for out,(mask,height) in zip(patches,regions):
            v,u = np.nonzero(mask & (f.depth_m>0))
            rays = np.linalg.solve(f.K, np.stack([u,v,np.ones_like(u)]))
            t = f.operator_T_camera
            points = (t[:3,:3] @ rays * f.depth_m[v,u]).T + t[:3,3]
            out.append(points[np.abs(points[:,2]-height)<.0006,:2])
    centers = []
    for i,patch in enumerate(patches):
        pts = np.concatenate(patch)
        if len(pts)<40:
            raise ValueError("insufficient RGB-D support")
        if i and ram:
            # Reject green pixels on the loose DIMM, separate from the motherboard.
            pts = pts[abs(pts[:,1]-np.median(pts[:,1]))<.05]
        lo,hi = np.percentile(pts,[.2,99.8],axis=0)
        size = ([.133,.0014] if not i else [.178,.071]) if ram else (
                ([.016,.012] if not i else [.040,.036]) if task=='lpeg'
                else ([.010,.010] if not i else [.046,.046]))
        if max(abs(hi-lo-size))>.004:
            raise ValueError("unexpected visible dimensions")
        centers.append((lo+hi)/2)
    return centers


def attempt(cell: Workcell, task, frames, record):
    start, target = patches(frames,task)
    print("estimated pick and fixture XY (m)",start,target,flush=True)
    if task == 'lpeg':
        start[0] -= .005
        target[0] -= .005
    ram = task == 'ram'
    arm = 'operator'

    def move(xy,z,speed=.05):
        goal = np.diag([-1.,1.,-1.,1.])
        goal[:3,3] = [*xy,z]
        return cell.move_l(arm,goal,speed)

    pick = .019 if ram else .031
    move(start,.081)
    move(start,pick)
    cell.grip(arm,.0006)
    s = move(start,.075)
    record("lift")
    print("opening after lift (mm)",round(s.width*1000,3),flush=True)
    if s.width < (.0016 if ram else .003):
        print('REVIEW: possible slip or empty grasp')
        return
    move(target,.075)
    move(target,.033 if ram else .055)
    record("above")
    # Small increments and encoder tracking only. This is a simulator experiment.
    # Leave clearance for the fingertips above the rim before opening.
    for z in np.linspace(.0325 if ram else .0545,.024 if ram else .034,18 if ram else 42):
        state = move(target,z,.009)
        if abs(state.base_T_tcp[2,3]-z)>.00018 or state.width<.001:
            record("interrupted")
            print("REVIEW: motion lag or lost grip; stopping insertion")
            return
    cell.grip(arm,.035)
    move(target,.075)
    record("released")
    print("REVIEW: released, inspect final views; no automatic success claim")
