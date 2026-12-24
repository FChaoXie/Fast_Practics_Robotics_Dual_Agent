"""Local RGB-D processing; all per-pixel work happens in arrays, never per-pixel RPC."""
from dataclasses import dataclass
from math import isfinite
from time import monotonic
import numpy as np
from .config import CONFIG
from .ports import Camera, Frame, Snapshot

MEASURE = CONFIG.recipes.measure
INSPECT = CONFIG.recipes.inspect

class Issue(Exception):
    def __init__(self,code):
        super().__init__(code)
        self.code=code

@dataclass(frozen=True)
class Measurement:
    frame: int
    method: str
    xyz_camera_m: tuple[float,float,float] | None
    valid_fraction: float
    spread_m: float | None
    center_error_px: float
    precision: str
    offset_px: float

def measure(frame: Frame,method: str,*,bearing=False) -> Measurement:
    # A benchmark fixture for a known colored marker, not a general detector.
    if method not in ("standard","contrast"):
        raise Issue("unsupported_method")
    rgb=frame.rgb
    depth=frame.depth_m
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or depth.shape!=rgb.shape[:2]:
        raise Issue("invalid_frame")
    r=rgb[:,:,0].astype(np.int16)
    g=rgb[:,:,1].astype(np.int16)
    red_min = MEASURE.standard_red_min if method == "standard" else MEASURE.contrast_red_min
    mask = (r > red_min) & ((r - g) > MEASURE.red_green_min)
    v,u=np.nonzero(mask)
    if u.size < MEASURE.min_marker_pixels:
        raise Issue("no_target")
    # Disconnected patches in this fixture must not be averaged together.
    if max(np.ptp(u), np.ptp(v)) > MEASURE.max_marker_span_px:
        raise Issue("ambiguous")
    z=depth[v,u].astype(float)
    valid=np.isfinite(z) & (z>0)
    fraction=float(valid.mean())
    fx,fy,cx,cy=frame.intrinsics
    if not all(map(isfinite,frame.intrinsics)) or min(fx,fy)<=0:
        raise Issue("invalid_calibration")
    offset=float(np.median(u)-cx)
    center_error=float(np.hypot(offset,np.median(v)-cy))
    if fraction < MEASURE.min_valid_fraction:
        if bearing:
            return Measurement(frame.seq,method,None,fraction,None,center_error,"bearing",offset)
        raise Issue("no_depth")
    z=z[valid]
    pts=np.column_stack(((u[valid]-cx)*z/fx,(v[valid]-cy)*z/fy,z))
    if not np.all(np.isfinite(pts)):
        raise Issue("invalid_projection")
    xyz=tuple(map(float,np.median(pts,axis=0)))
    spread=float(np.ptp(np.percentile(z,[10,90])))
    fine = fraction >= INSPECT.fine_min_valid_fraction and spread <= INSPECT.fine_max_spread_m
    precision = "fine" if fine else "coarse"
    return Measurement(frame.seq,method,xyz,fraction,spread,
        center_error,precision,offset)

class Vision:
    """One current frame and at most one derived record per algorithm variant."""
    def __init__(self,camera: Camera, now=monotonic, max_age=MEASURE.frame_max_age_s):
        self.camera=camera
        self.now=now
        self.max_age=max_age
        self.frame=None
        self.cache={}
        self.hits=0
        self.calculations=0
        self.captures=0

    def valid(self,snapshot: Snapshot):
        return (self.frame is not None and self.frame.source==snapshot
                and 0<=self.now()-self.frame.captured<self.max_age)

    def clear(self):
        self.frame=None
        self.cache.clear()

    def capture_for_view(self,snapshot: Snapshot):
        self.clear()
        self.captures+=1
        self.frame=self.camera.capture()
        if not self.valid(snapshot):
            self.clear()
            raise Issue("stale_frame")

    def get(self,snapshot: Snapshot,method="standard",refresh=False,*,bearing=False):
        if refresh or not self.valid(snapshot):
            self.capture_for_view(snapshot)
        key=(method,bearing)
        if key in self.cache:
            self.hits+=1
        else:
            self.calculations+=1
            self.cache[key]=measure(self.frame,method,bearing=bearing)
        return self.cache[key]
