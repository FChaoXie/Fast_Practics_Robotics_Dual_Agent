"""Local, lazy visual models. No device or network access is required."""
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
import numpy as np
from .config import CONFIG
from .latency import vision_latency
from .dynamic import StepRejected

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "lingbot-depth"
DEFAULT_MODELS = ROOT.parent / "model"

@dataclass(frozen=True)
class RGBD:
    rgb: np.ndarray
    depth_m: np.ndarray | None
    K: np.ndarray | None

    def check(self, need_depth):
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[2]!=3:
            raise ValueError("Expected RGB uint8 H x W x 3")
        h,w = self.rgb.shape[:2]
        if min(h,w)<2:
            raise ValueError("Empty image")
        if not need_depth:
            return
        d,k=self.depth_m,self.K
        if d is None or d.shape!=(h,w) or d.dtype.kind!='f' or not (np.isfinite(d)&(d>0)).any():
            raise ValueError("Need registered float depth in metres with positive samples")
        if (k is None or k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0
                or not np.allclose(k[2],[0,0,1]) or not np.allclose([k[0,1],k[1,0]],0)
                or not (0<=k[0,2]<w and 0<=k[1,2]<h)):
            raise ValueError("Expected rectified pixel intrinsics K (3 x 3)")

    @classmethod
    def load(cls,rgb,depth=None,intrinsics=None,units_per_m=1000.):
        from PIL import Image
        with Image.open(rgb) as raw:
            color=np.array(raw.convert("RGB"))
        if depth is None:
            return cls(color,None,None)
        if intrinsics is None or not np.isfinite(units_per_m) or units_per_m<=0:
            raise ValueError("Provide registered depth, intrinsics and a positive units_per_m")
        if Path(depth).suffix.lower()==".npy":
            array=np.load(depth,allow_pickle=False)
        else:
            with Image.open(depth) as raw:
                array=np.array(raw)
        return cls(color,array.astype(np.float32)/units_per_m,np.loadtxt(intrinsics,dtype=np.float32))

    @classmethod
    def sample(cls,index):
        if index not in range(8):
            raise ValueError("Sample index must be 0..7")
        p=VENDOR/"examples"/str(index)
        rgb=next((x for x in (p/"rgb.png",p/"rgb.jpg") if x.exists()),None)
        if rgb is None:
            raise FileNotFoundError("Missing LingBot sample")
        return cls.load(rgb,p/"raw_depth.png",p/"intrinsics.txt")

class LocalModels:
    """Keep only model objects resident. Dense results are scoped to one run."""
    def __init__(self,model_root=None,device="auto"):
        self.home=Path(model_root or os.environ.get("ROBOT_MODEL_ROOT",DEFAULT_MODELS)).resolve()
        if device not in ("cpu","cuda","auto"):
            raise ValueError("device")
        self.device=device
        self._sam=None
        self._mdm=None
        self.last_cold_start=False
        self._lock=RLock()

    def torch(self):
        import torch
        if self.device=="auto":
            self.device="cuda" if torch.cuda.is_available() else "cpu"
        if self.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        return torch

    def segment(self,rgb,label,threshold=CONFIG.vision.segment.threshold):
        from PIL import Image
        if not label or not label.strip() or len(label)>CONFIG.vision.segment.max_target_chars or not 0<threshold<1:
            raise ValueError("Invalid SAM3 prompt or threshold")
        with self._lock:
            torch=self.torch()
            self.last_cold_start=self._sam is None
            if self._sam is None:
                from transformers import Sam3Model,Sam3Processor
                path=self.home/"sam3"
                for item in ("config.json","model.safetensors","tokenizer.json","processor_config.json"):
                    if not (path/item).is_file():
                        raise FileNotFoundError(path/item)
                processor=Sam3Processor.from_pretrained(str(path),local_files_only=True)
                model=Sam3Model.from_pretrained(str(path),local_files_only=True,
                                               use_safetensors=True).to(self.device).eval()
                self._sam=(processor,model)
            processor,model=self._sam
            with torch.inference_mode():
                batch=processor(images=Image.fromarray(rgb),text=label.strip(),
                                return_tensors="pt").to(self.device)
                y=model(**batch)
                results=processor.post_process_instance_segmentation(
                    y,threshold=threshold,mask_threshold=CONFIG.vision.segment.mask_threshold,target_sizes=[rgb.shape[:2]])[0]
                masks=results["masks"].detach().cpu().numpy().astype(bool)
                scores=results["scores"].detach().float().cpu().numpy()
                if not len(scores):
                    return np.zeros((0,*rgb.shape[:2]),dtype=bool),scores
                return masks.reshape((-1,*rgb.shape[:2])),scores

    def refine(self,frame):
        frame.check(True)
        with self._lock:
            torch=self.torch()
            self.last_cold_start=self._mdm is None
            if self._mdm is None:
                ckpt=self.home/"lingbot-depth"/"model.pt"
                if not ckpt.is_file() or not (VENDOR/"mdm/model/v2.py").is_file():
                    raise FileNotFoundError("Missing LingBot-Depth checkpoint or vendor/lingbot-depth")
                if str(VENDOR) not in sys.path:
                    sys.path.insert(0,str(VENDOR))
                from mdm.model.v2 import MDMModel
                self._mdm=MDMModel.from_pretrained(str(ckpt)).to(self.device).eval()
            h,w=frame.rgb.shape[:2]
            k=frame.K.astype(np.float32,copy=True)
            k[0]/=w
            k[1]/=h
            depth=frame.depth_m
            clean=np.where(np.isfinite(depth)&(depth>0),depth,0).astype(np.float32)
            def tensor(a):
                return torch.tensor(a,dtype=torch.float32,device=self.device).unsqueeze(0)
            with torch.inference_mode():
                out=self._mdm.infer(image=tensor(frame.rgb).permute(0,3,1,2)/255.,
                        depth_in=tensor(clean),intrinsics=tensor(k),
                        use_fp16=self.device=="cuda" and torch.cuda.is_bf16_supported())
                d=out["depth"].detach().float().cpu().numpy().reshape((h,w))
                return np.where(np.isfinite(d)&(d>0),d,np.nan).astype(np.float32)

def region_estimate(mask,depth,k):
    """Robust visible surface statistic in camera coordinates; never a robot goal."""
    v,u=np.nonzero(mask & np.isfinite(depth) & (depth>0))
    if len(u) < CONFIG.vision.locate.min_support_points:
        return None
    z=depth[v,u]
    xyz=np.stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z),axis=1)
    return np.median(xyz,axis=0).tolist()

def local_holes(frame):
    """Conservative, single-pass interpolation for read-only analysis only."""
    depth=frame.depth_m
    raw=np.isfinite(depth)&(depth>0)
    z=np.where(raw,depth,np.nan)
    out=z.copy()
    # No wraparound or propagation through filled pixels. Require four real neighbours.
    neighbours=(z[:-2,1:-1],z[2:,1:-1],z[1:-1,:-2],z[1:-1,2:])
    high=np.maximum.reduce(neighbours)
    low=np.minimum.reduce(neighbours)
    interior=out[1:-1,1:-1]
    ok=(~np.isfinite(interior)) & np.isfinite(high) & ((high-low) <= CONFIG.vision.depth.local_max_range_m)
    interior[ok]=(sum(neighbours)*.25)[ok]
    return out

def ray_estimate(mask,depth,k):
    rows,cols=np.nonzero(mask & np.isfinite(depth) & (depth>0))
    if len(cols) < CONFIG.vision.locate.min_support_points:
        return None
    pixels=np.vstack((cols,rows,np.ones_like(cols)))
    rays=np.linalg.solve(k.astype(float),pixels)
    return np.median(rays*depth[rows,cols],axis=1).tolist()

def analyze(frame,skills,label,models,log,threshold=CONFIG.vision.segment.threshold,*,recovery=None,saved=None,scheduler=None):
    from .supervision import RecoveryManager,ProgressSupervisor,NeedsRepair,EvidenceIssue
    recovery=recovery or RecoveryManager(ProgressSupervisor(skills,log))
    p=recovery.p
    need_depth="refine" in skills or "check_depth" in skills
    frame.check(need_depth)
    saved=saved or {}
    instance=saved.get("instance")
    def verify_service():
        current=models.current_instance()
        if not current or (instance and current!=instance):
            raise EvidenceIssue("service_changed")
    probe=verify_service if callable(getattr(models,"current_instance",None)) else None
    arrays={}
    missing={}
    result={"shape":list(frame.rgb.shape[:2]),"timing_ms":{},"model_latency":{}}
    def record_latency(stage,name,start,**evidence):
        elapsed=(perf_counter()-start)*1000
        info=vision_latency(name,elapsed,method=p.methods.get(stage),attempts=p.tried.get(stage,[]),
                            cold=getattr(models,"last_cold_start",False))
        result["timing_ms"][name]=round(elapsed,1)
        result["model_latency"][name]=info
        log(stage,elapsed_ms=round(elapsed,1),**evidence,**info)

    def segment():
        t=perf_counter()
        def checked_segment(values):
            nonlocal instance
            masks,scores=values
            masks,scores=np.asarray(masks),np.asarray(scores)
            if (scores.ndim!=1 or masks.shape!=(len(scores),*frame.rgb.shape[:2])
                    or masks.dtype!=np.bool_ or not np.isfinite(scores).all()
                    or np.any(scores<threshold) or np.any(scores>1) or any(not m.any() for m in masks)):
                raise ValueError("Invalid segmentation output")
            if not len(scores):
                raise EvidenceIssue("no_detection")
            current=getattr(models,"instance",None)
            if instance and current and current!=instance:
                raise EvidenceIssue("service_changed")
            instance=instance or current
            return masks,scores
        def enhanced():
            # Keep the same pixels, label and score threshold. Only change contrast.
            rgb=frame.rgb
            low,high=np.percentile(rgb,[2,98])
            if high<=low or (low==0 and high==255):
                raise EvidenceIssue("no_detection")
            rgb=np.clip((rgb.astype(np.float32)-low)*(255./(high-low)),0,255).astype(np.uint8)
            return checked_segment(models.segment(rgb,label,threshold))
        alternatives={}
        if callable(getattr(models,"segment_alt",None)):
            alternatives["segment_alt"]=lambda:checked_segment(models.segment_alt(frame.rgb,label,threshold))
        alternatives["contrast"]=enhanced
        try:
            if "masks" in saved:
                masks,scores=checked_segment((saved["masks"],saved["scores"]))
                p.confirm("segment","checkpoint",instances=len(scores))
            else:
                masks,scores=recovery.read("segment","sam3",
                    lambda:checked_segment(models.segment(frame.rgb,label,threshold)),
                    normalize=lambda:checked_segment(models.segment(rgb=np.ascontiguousarray(frame.rgb),
                                                                 label=label,threshold=float(threshold))),
                    alternatives=alternatives,evidence=lambda x:{"instances":len(x[1])},probe=probe)
            arrays.update(masks=masks,scores=scores)
        except NeedsRepair as exc:
            missing["segment"]=exc.code
            scores=[]
        result.update(label=label,instances=len(scores),threshold=threshold)
        record_latency("segment","sam3",t,count=len(scores))
        result["objects"] = objects() if "masks" in arrays else []

    def refine():
        raw = frame.depth_m
        valid = np.isfinite(raw) & (raw > 0)
        required_fills = min(CONFIG.vision.depth.min_filled_pixels, int(np.count_nonzero(~valid)))
        arrays.update(depth_raw_m=raw,intrinsics=frame.K)
        t=perf_counter()
        def checked_depth(pred,*,local=False):
            nonlocal instance
            if not local:
                current=getattr(models,"instance",None)
                if instance and current and instance!=current:
                    raise EvidenceIssue("service_changed")
                instance=instance or current
            pred=np.asarray(pred)
            if pred.shape!=raw.shape or pred.dtype.kind!="f":
                raise ValueError("Invalid depth dimensions or type")
            usable=np.isfinite(pred)&(pred>0)
            if not usable.any() or (required_fills and np.count_nonzero(usable & ~valid) < required_fills):
                raise EvidenceIssue("no_completion")
            return pred
        alternatives={}
        if callable(getattr(models,"refine_alt",None)):
            alternatives["refine_alt"]=lambda:checked_depth(models.refine_alt(frame))
        if (~valid).any():
            alternatives["local_holes"]=lambda:checked_depth(local_holes(frame),local=True)
        def normalized():
            clean=RGBD(np.ascontiguousarray(frame.rgb),np.ascontiguousarray(raw,dtype=np.float32),
                       np.ascontiguousarray(frame.K,dtype=np.float32))
            return checked_depth(models.refine(frame=clean))
        try:
            if "depth_predicted_m" in saved:
                predicted=checked_depth(saved["depth_predicted_m"])
                p.confirm("refine","checkpoint")
            else:
                predicted=recovery.read("refine","lingbot_depth",lambda:checked_depth(models.refine(frame)),
                                        normalize=normalized,alternatives=alternatives,degraded=("local_holes",),probe=probe,
                                        evidence=lambda d:{"filled_pixels":int((~valid&np.isfinite(d)&(d>0)).sum())})
            if p.methods["refine"]=="local_holes":
                arrays["depth_interpolated_m"]=predicted
            else:
                arrays["depth_predicted_m"]=predicted
            filled=(~valid)&np.isfinite(predicted)&(predicted>0)
            fused=np.where(filled,predicted,raw)
        except NeedsRepair as exc:
            missing["refine"]=exc.code
            filled=np.zeros_like(valid)
            fused=raw
            if "project" in skills and "masks" in arrays:
                log("partial_fallback",strategy="raw_geometry",reason=exc.code)
        arrays.update(depth_fused_m=fused,filled=filled)
        result.update(sensor_pixels=int(valid.sum()),filled_pixels=int(filled.sum()),
                      still_missing=int((~valid & ~filled).sum()))
        record_latency("refine","lingbot_depth",t,filled=result["filled_pixels"])

    def objects(estimator=None):
        if estimator:
            raw, fused, filled = (arrays[k] for k in ("depth_raw_m", "depth_fused_m", "filled"))
            valid = np.isfinite(raw) & (raw > 0)
        rows=[]
        for i,(mask,score) in enumerate(zip(arrays["masks"],arrays["scores"])):
            obj={"index":i,"score":float(score),"area_px":int(mask.sum())}
            if estimator:
                obj.update(raw_pixels=int((valid&mask).sum()),estimated_pixels=int((filled&mask).sum()),
                        median_raw_camera_m=estimator(mask,raw,frame.K),
                        median_fused_camera_m=estimator(mask,fused,frame.K))
                val=obj["median_fused_camera_m"]
                if val is None or np.shape(val)!=(3,) or not np.isfinite(val).all():
                    raise EvidenceIssue("insufficient_support")
            rows.append(obj)
        return rows

    def check_depth():
        raw = frame.depth_m
        count = int((np.isfinite(raw) & (raw > 0)).sum())
        result.update(sensor_pixels=count, raw_missing=raw.size-count)
        p.begin("check_depth", "raw_coverage")
        p.confirm("check_depth", "raw_coverage", valid=count, missing=raw.size-count)

    def project():
        if "masks" not in arrays:
            return
        if "depth_fused_m" not in arrays:
            # Only an explicitly checked, complete raw frame can skip the model.
            if result.get("raw_missing") != 0:
                raise ValueError("depth_not_ready")
            raw = frame.depth_m
            arrays.update(depth_raw_m=raw, intrinsics=frame.K, depth_fused_m=raw,
                          filled=np.zeros_like(raw, dtype=bool))
            result.update(filled_pixels=0, still_missing=0)
            p.steps = tuple(s for s in p.steps if s != "refine")
            log("depth_ready", method="raw_complete", filled_pixels=0)
        try:
            partial="refine" in missing or "refine" in p.degraded
            method="raw_geometry" if "refine" in missing else "vector_project"
            result["objects"]=recovery.read("project",method,lambda:objects(region_estimate),
                              alternatives={"ray_projection":lambda:objects(ray_estimate)},
                              degraded=(method,"ray_projection","retry_read") if partial else (),
                              evidence=lambda x:{"regions":len(x),"partial":partial})
            result["partial_geometry"]=partial
            log("project",regions=len(result["objects"]),partial=partial)
        except (NeedsRepair,EvidenceIssue) as exc:
            missing["project"]=exc.code

    if scheduler:
        operations = {"segment": segment, "check_depth": check_depth,
                      "refine": refine, "project": project}
        try:
            for step in scheduler.vision(p, result, missing):
                operations[step]()
        except StepRejected as exc:
            missing["decision"] = str(exc)
    else:
        if "segment" in skills:
            segment()
        if need_depth:
            refine()
        if "project" in skills:
            project()
    result["device"]=models.device
    result["incomplete"]=missing
    if instance:
        result["service"]={"pid":getattr(models,"pid",None) if instance==getattr(models,"instance",None)
                           else saved.get("pid"),"instance":instance}
    return arrays,result,next(iter(missing.values()),None)

def fingerprint(frame,need_depth):
    key=hashlib.sha256()
    for a in (frame.rgb,frame.depth_m,frame.K) if need_depth else (frame.rgb,):
        key.update(str((a.shape,str(a.dtype))).encode())
        key.update(a.tobytes())
    return key.hexdigest()
