"""Postconditions consume evidence independently of the planner and the device."""
from dataclasses import dataclass

import numpy as np

from harness.perception import vision
from harness.registry.catalog import substitute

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


def measured_hold(source):
    """An operator decision may be followed by a real paired lift measurement."""
    if (source.get("held") is not True or source.get("physical_proof") is False
            or source.get("holding_state") == "reported_held"):
        return False
    if source.get("holding_source") not in ("operator", "model"):
        return True
    rise = source.get("lift_m")
    return bool(source.get("previous_frame_id") and source.get("frame_id")
                and source["previous_frame_id"] != source["frame_id"]
                and type(rise) in (float, int) and np.isfinite(rise) and rise > 0)


def _placement_gaps(rule, source, facts):
    """Recheck both post-withdrawal samples against the requested final position."""
    allowed = {"id", "value", "arm", "target", "destination", "destination_m", "place_offset_m", "tolerance_m"}
    unknown = sorted(rule.keys() - allowed)
    if unknown:
        return [f"unsupported_placement_field:{key}" for key in unknown]
    if source.get("placed") is not True:
        return ["missing_placed_observation"]
    if (source.get("held") is not False or not source.get("release_action_id")
            or not source.get("frame_id") or not source.get("previous_frame_id")
            or source["previous_frame_id"] == source["frame_id"]):
        return ["missing_placement_evidence"]
    for field in ("destination", "place_offset_m"):
        if field in rule and substitute(rule[field], facts) != source.get(field):
            return [f"wrong_{field}"]
    # When the request names only an anchor, do not let the execution step
    # silently move that destination by adding an unrequested offset.
    if ("destination" in rule and "destination_m" not in rule and "place_offset_m" not in rule
            and source.get("place_offset_m") != [0., 0., 0.]):
        return ["wrong_place_offset_m"]
    tolerance = rule.get("tolerance_m", source.get("tolerance_m"))
    if type(tolerance) not in (float, int) or not np.isfinite(tolerance) or tolerance < 0:
        return ["invalid_placement_tolerance"]
    try:
        positions = np.asarray(source.get("measured_positions_m"))
        goal = np.asarray(substitute(rule["destination_m"], facts)
                          if "destination_m" in rule else source.get("destination_m"))
    except (TypeError, ValueError):
        return ["invalid_placement_coordinates"]
    if (positions.shape != (2, 3) or goal.shape != (3,)
            or any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in (positions, goal))):
        return ["invalid_placement_coordinates"]
    if np.any(np.linalg.norm(positions - goal, axis=1) > tolerance):
        return ["object_outside_destination"]
    if np.linalg.norm(positions[0] - positions[1]) > tolerance:
        return ["object_not_stable"]
    return []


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
        if kind == "grasp" and not measured_hold(source):
            return ["missing_grasp_observation"]
        for field in ("arm", "target"):
            if field in rule and source.get(field) != substitute(rule[field], facts):
                return [f"wrong_{field}"]
        if kind == "placed":
            return _placement_gaps(rule, source, facts)
        if kind == "aligned":
            for field in ("destination", "axes", "rotation_mode", "offset_m", "R_base_goal",
                          "target_markers", "destination_markers"):
                if field in rule and source.get(field) != substitute(rule[field], facts):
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
        raise ValueError("R must return structured acceptance criteria.")
    kind = rule.get("id")
    if kind == "all" and isinstance(rule.get("rules"), list) and rule["rules"]:
        for sub in rule["rules"]:
            proposed_rule(sub)
        return rule
    if not isinstance(kind, str) or not kind.strip() or kind == "all":
        raise ValueError("The verification rule is empty.")
    if kind not in LOCAL_RULES:
        # An unavailable verifier is a request for evidence review, never a pass.
        return rule
    value = rule.get("value", "$last")
    if not isinstance(value, str) or not value.startswith("$") or value.startswith("$$"):
        raise ValueError("Verification must reference an observed result.")
    if kind in ("equals", "near") and ("target" not in rule or rule["target"] == value):
        raise ValueError("The verification target and the observation must use different references.")
    if kind == "near" and not (np.isfinite(rule["atol"]) and rule["atol"] >= 0):
        raise ValueError("The task tolerance must be finite and nonnegative.")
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
                  "grip", "set_width", "enable_arm", "stop_motion", "adjust_view", "look_at", "aim_camera"}:
        return ["verification_requires_independent_observation"]
    if has_actions and (origin == "package_call" or rule["id"] == "present"):
        return ["physical_outcome_requires_measurement"]
    # These skills already produce a journal-backed verdict. Checking an
    # arbitrary field in their result cannot substitute for that verdict.
    if origin == "check_holding" and rule["id"] not in ("grasp", "grasp_candidate"):
        return ["verification_requires_grasp"]
    expected = {"grasp_object": "grasp", "verify_grasp": "grasp",
                "probe_grasp": "grasp_candidate", "probe_lift": "grasp",
                "pick_object": "grasp", "place_object": "placed", "pick_and_place": "placed",
                "align_objects": "aligned", "probe_alignment": "aligned"}.get(origin)
    if expected and rule["id"] != expected:
        return [f"verification_requires_{expected}"]
    return []
