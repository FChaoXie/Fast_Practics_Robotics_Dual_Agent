"""Tool admission and measured replacements, independent of model timing claims."""
from dataclasses import dataclass
import math
import statistics
import time

from .config import CONFIG
from .latency import eligible,SLOW_RUNS
from .toolmaking import IDENT,ToolError

BUILTIN={
    "segment":{"masks","scores","score","area_px","instances","segmentation"},
    "depth":{"depth","depth_raw_m","depth_fused_m","filled_pixels","depth_predicted_m"},
    "locate":{"median_fused_camera_m","median_raw_camera_m","locate","position_3d"},
    "inspect":{"inspect","quality","precision","center_error_px"},
    "preview":{"preview","approved"},
    "reframe_sim":{"move_view","reframe_sim"},
    "probe_sim":{"probe_sim","probe","adjust_probe","retreat","force","normal","lateral"},
}

@dataclass(frozen=True)
class Admission:
    basis: str
    requested: tuple
    reason: str

def missing(decision,available,extra=()):
    wanted=decision.get("requires")
    reason=decision.get("reason")
    if (decision.get("basis")!="missing" or not isinstance(reason,str) or not reason.strip()
        or len(reason)>240 or not isinstance(wanted,list) or not 1<=len(wanted)<=32
        or any(not isinstance(w,str) or not IDENT.fullmatch(w) for w in wanted)):
        raise ToolError("tool_evidence_required")
    covered=set(extra)
    for key in available:
        covered.update(BUILTIN.get(key,()))
    gap=tuple(dict.fromkeys(k for k in wanted if k not in covered))
    if not gap:
        raise ToolError("already_available")
    if (("candidate" in gap and "probe_sim" not in available) or
            ("waypoint" in gap and "reframe_sim" not in available)):
        raise ToolError("motion_requires_simulation")
    return Admission("missing",gap,reason)

# Only for replacing a pure measurement with a faster implementation.
REL_TOL=CONFIG.optimization.relative_tolerance
ABS_TOL=CONFIG.optimization.absolute_tolerance

def equivalent(a,b):
    return bool(a) and len(a)==len(b) and all(
        bool(x) and x.keys()==y.keys() and all(
            math.isfinite(x[k]) and math.isfinite(y[k]) and
            math.isclose(x[k],y[k],rel_tol=REL_TOL,abs_tol=ABS_TOL) for k in x)
        for x,y in zip(a,b))

def optimize(reasoner,original,need,make_inputs,initial,elapsed_ms,log,*,input_bytes=0):
    """Benchmark only pure measurements. Keep the original on any ambiguity."""
    if not reasoner.provider or not reasoner.store:
        return original
    try:
        if not eligible(reasoner.store,original,elapsed_ms,input_bytes=input_bytes,log=log):
            return original
        log("tool_gate",basis="faster",observations=SLOW_RUNS,latest_ms=round(elapsed_ms,2),
            rel_tol=REL_TOL,abs_tol=ABS_TOL)
        names=tuple(dict(original.outputs))
        gate=Admission("faster",names,f"{SLOW_RUNS} slow measurements for this tool class; preserve outputs and units")
        candidate=reasoner.design(need,[original.source],admission=gate,previous=original.spec(),
                                  error="optimize_same_outputs")
        if candidate.version()==original.version() or set(dict(candidate.outputs))!=set(names):
            raise ToolError("no_compatible_optimization")
        old,new=[],[]
        for _ in range(CONFIG.optimization.benchmark_runs):
            for tool,times in ((original,old),(candidate,new)):
                start=time.perf_counter()
                rows=[tool.compute(nums,a) for nums,a in make_inputs()]
                times.append(time.perf_counter()-start)
                if not equivalent(rows,initial):
                    log("tool_optimization_skipped",reason="numerical_mismatch",
                        version=tool.version(),trial=len(times))
                    return original
        accepted=statistics.median(new) <= CONFIG.optimization.max_time_ratio * statistics.median(old)
        log("tool_benchmark",original_ms=round(statistics.median(old)*1000,3),
            candidate_ms=round(statistics.median(new)*1000,3),accepted=accepted)
        return candidate if accepted else original
    except Exception as exc:
        log("tool_optimization_skipped",reason=type(exc).__name__)
        return original
