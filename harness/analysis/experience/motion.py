"""Structured preview evidence. A solver seed, an endpoint and a trajectory sample differ."""
from __future__ import annotations

from hashlib import sha256
import json


def digest(value):
    if value is not None:
        return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def _zero(value):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return all(_zero(v) is True for v in value)
    if type(value) in (float, int) and value >= 0:
        return value == 0


def _stage(gap):
    for prefix, stage in (("ik_", "ik"), ("inter_arm_clearance", "collision"),
                          ("collision", "collision"), ("inter_arm_collision", "collision"), ("joint_limit", "limit"),
                          ("joint_step", "continuity"), ("trajectory", "continuity"),
                          ("missing_", "input"), ("inter_arm_feedback", "feedback"),
                          ("controller", "feedback")):
        if str(gap).startswith(prefix):
            return stage
    return "unknown"


def preview(args, out):
    candidates = [c for c in out.get("candidates") or () if isinstance(c, dict)]
    first = out.get("first_failed_path") or next((c for c in candidates if c.get("gaps")), {})
    if not isinstance(first, dict):
        first = {}
    gaps = first.get("gaps") or out.get("gaps") or []
    cause = _stage(gaps[0]) if gaps else None
    checked = out.get("collision_checked")
    collision = ("unchecked" if checked is False else "unknown" if checked is not True else
                 "failed" if any(_stage(g) == "collision" for g in [*(out.get("gaps") or []), *gaps])
                 else "passed" if out.get("reachable") is True else "unknown")
    distinct = out.get("distinct_targets")
    if distinct is None and candidates and all("delta_m" in c and "rotvec_rad" in c for c in candidates):
        distinct = len({digest([c["delta_m"], c["rotvec_rad"]]) for c in candidates})
    dest = args.get("args") or args
    if not isinstance(dest, dict):
        dest = {}
    seeds = args.get("seeds_rad")
    return dict(translation_zero=_zero(args.get("translation_tolerance_m")),
                rotation_zero=_zero(args.get("rotation_tolerance_rad")),
                extra_seeds=len(seeds) if isinstance(seeds, list) else None,
                samples=args.get("samples"), max_candidates=args.get("max_candidates"),
                seed_attempts=out.get("seed_attempts"), distinct_targets=distinct,
                pose_key=digest(dest.get("T_base_tcp", dest.get("q_rad"))),
                failed_sample=first.get("failed_sample"), cause=cause, collision=collision,
                selected=out.get("selected"), reachable=out.get("reachable"),
                dispatch_ready=out.get("dispatch_ready"), completed=out.get("completion_confirmed"))


def single_pose_ik(info):
    return (info.get("cause") == "ik" and info.get("collision") == "unchecked"
            and info.get("translation_zero") is True and info.get("rotation_zero") is True
            and info.get("distinct_targets") == 1 and (info.get("extra_seeds") or 0) > 0)
