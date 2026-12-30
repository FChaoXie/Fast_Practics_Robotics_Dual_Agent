"""Postconditions consume evidence independently of the planner and the device."""
from dataclasses import dataclass

import numpy as np

from . import vision
from .catalog import substitute

LOCAL_RULES = frozenset({"measured", "region_quality_v1", "view_candidate", "grasp", "grasp_candidate",
                         "placed", "aligned", "equals", "near", "present"})


@dataclass(frozen=True)
class SkillResult:
    job_id: str
    path: str
    name: str
    version: str
    status: str
    gaps: tuple
    evidence: tuple


@dataclass(frozen=True)
class TaskResult:
    job_id: str
    status: str
    reason: str
    version: int
    facts: dict
    actions: tuple
    question_id: str | None = None


def gaps_of(result):
    if not isinstance(result, dict):
        return []
    return result.get("gaps") or result.get("quality", {}).get("gaps", [])


def verify(rule, facts, last, evidence=None):
    """Return a list of evidence gaps. No run-time safety or startup criteria."""
    kind = rule["id"]
    if kind == "all":
        if not rule.get("rules"):
            return ["empty_verification"]
        return [gap for sub in rule["rules"] for gap in verify(sub, facts, last, evidence)]
    value = substitute(rule["value"], {"last": last, **facts}) if "value" in rule else last
    if kind == "region_quality_v1":
        measurement = value.get("measurement", value)
        return vision.check_quality(measurement, **rule.get("criteria", {}))["gaps"]
    if kind in ("placed", "aligned", "grasp_candidate", "grasp"):
        if not isinstance(value, dict):
            return ["missing_observation"]
        source = (evidence or {}).get(value.get("observation_id"), {})
        key = {"grasp": "held", "grasp_candidate": "candidate"}.get(kind, kind)
        for field in ("arm", "target"):
            if field in rule and source.get(field) != rule[field]:
                return [f"wrong_{field}"]
        if kind == "aligned":
            for field in ("destination", "axes", "rotation_mode", "offset_m", "R_base_goal",
                          "target_markers", "destination_markers"):
                if field in rule and source.get(field) != rule[field]:
                    return [f"wrong_{field}"]
            for limit, field in (("tolerance_m", "error_m"), ("rotation_tolerance_rad", "rotation_error_rad")):
                if limit in rule:
                    tolerance, error = rule[limit], source.get(field)
                    if (not all(type(x) in (float, int) and np.isfinite(x) and x >= 0
                                for x in (tolerance, error)) or error > tolerance):
                        return [f"missing_or_excessive_{field}"]
        return [] if source.get(key) is True else [f"missing_{kind}_observation"]
    if kind == "view_candidate":
        return [] if value.get("T_camera_candidate") is not None else ["missing_view"]
    if kind == "near":
        error = np.max(np.abs(np.asarray(value) - substitute(rule["target"], facts)))
        return [] if error <= rule["atol"] else [f"observed_error={error}"]
    if kind == "equals":
        return [] if value == substitute(rule["target"], facts) else ["target_not_observed"]
    if kind == "present":
        return [] if value is not None else ["missing_observation"]
    if kind == "measured":
        return [] if value.get("frame_id") and not gaps_of(value) else ["missing_measurement"]
    raise LookupError(f"unknown verifier {kind}")

def proposed_rule(rule):
    """Only evidence-based predicates are accepted when R supplies a missing rule."""
    if not isinstance(rule, dict):
        raise ValueError("R 须返回结构化验收条件")
    kind = rule.get("id")
    if kind == "all" and isinstance(rule.get("rules"), list) and rule["rules"]:
        for sub in rule["rules"]:
            proposed_rule(sub)
        return rule
    if not isinstance(kind, str) or not kind.strip() or kind == "all":
        raise ValueError("空验收规则")
    if kind not in LOCAL_RULES:
        # An unavailable verifier is a request for evidence review, never a pass.
        return rule
    value = rule.get("value", "$last")
    if not isinstance(value, str) or not value.startswith("$") or value.startswith("$$"):
        raise ValueError("验收必须引用实际结果")
    if kind in ("equals", "near") and ("target" not in rule or rule["target"] == value):
        raise ValueError("验收目标不能与观测使用同一引用")
    if kind == "near" and not (np.isfinite(rule["atol"]) and rule["atol"] >= 0):
        raise ValueError("需要有限非负的任务容差")
    return rule


def generated_source_gaps(rule, job, has_actions):
    """Validate provenance of an R-generated rule at completion, never before execution."""
    if rule["id"] == "all":
        return [gap for sub in rule["rules"] for gap in generated_source_gaps(sub, job, has_actions)]
    if rule["id"] not in LOCAL_RULES:
        return []
    key = rule["value"][1:].split(".", 1)[0] if "value" in rule else job.get("last")
    if key == "last" and key not in job.get("facts", {}):
        key = job.get("last")
    origin = job.get("fact_tools", {}).get(key)
    if origin in {None, "remember", "create_skill", "create_tool", "publish_tool", "describe_tool",
                  "move_l", "move_j", "move_relative", "rotate_relative", "set_gripper_width",
                  "grip", "set_width", "enable_arm", "stop_motion", "adjust_view", "look_at"}:
        return ["verification_requires_independent_observation"]
    if has_actions and (origin == "package_call" or rule["id"] == "present"):
        return ["physical_outcome_requires_measurement"]
    # These skills already produce a journal-backed verdict. Checking an
    # arbitrary field in their result cannot substitute for that verdict.
    expected = {"grasp_object": "grasp", "probe_grasp": "grasp_candidate", "probe_lift": "grasp",
                "pick_object": "grasp", "place_object": "placed", "pick_and_place": "placed",
                "align_objects": "aligned", "probe_alignment": "aligned"}.get(origin)
    if expected and rule["id"] != expected:
        return [f"verification_requires_{expected}"]
    return []
