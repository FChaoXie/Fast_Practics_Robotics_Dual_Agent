"""Summarize one measured lift for the operator and reviewer. No evidence is issued here."""
from __future__ import annotations

import math
from numbers import Real

from harness.perception.active_view import fresh
from harness.grasp.grasp_recovery import advancing_exposures, residual_load


_CONTRADICTIONS = {"object_not_at_gripper", "object_did_not_follow", "lift_not_observed"}
_LOST = {"empty_closure", "not_held", "lost_closing_load", "gripper_reopened_after_empty_closure"}
_UNKNOWN = {"missing_gripper_width", "unexpected_gripper_width", "missing_gripper_effort",
            "missing_gripper_baseline", "no_measured_closing_load", "insufficient_gripper_effort",
            "stale_gripper_feedback", "unstable_gripper_width", "different_gripper_setpoint",
            "gripper_status_unknown", "below_review_effort"}


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _contact(samples, gaps):
    feedback = [sample.get("feedback") or {} for sample in samples]
    if "gripper_fault" in gaps or any(f.get("faults") or f.get("enabled") is False for f in feedback):
        return "fault"
    if gaps & _LOST or any(f.get("held") is False for f in feedback):
        return "lost"
    if not feedback or gaps & _UNKNOWN:
        return "unknown"
    previous = 0.
    for f in feedback:
        stamp = f.get("sdk_timestamp")
        if (not _number(stamp) or stamp <= previous or not _number(f.get("width_m"))
                or f["width_m"] < 0 or not (_number(f.get("effort_nm")) or f.get("held") is True)):
            return "unknown"
        previous = stamp
    return "ambiguous" if "ambiguous_grasp" in gaps else "consistent"


def _same_trial(samples, receipt):
    if len(samples) < 2 or not receipt.get("action_id") or receipt.get("state") != "COMPLETED":
        return False
    first = samples[0]
    keys = ("arm", "camera", "target", "calibration_version")
    if any(not first.get(k) for k in keys):
        return False
    seen = set()
    for i, sample in enumerate(samples):
        frame_id = sample.get("frame_id")
        if (not frame_id or frame_id in seen or sample.get("last_action_id") != receipt["action_id"]
                or any(sample.get(k) != first[k] for k in keys)
                or sample.get("camera_stream_id") != first.get("camera_stream_id")
                or i and not fresh(samples[i - 1], sample)):
            return False
        seen.add(frame_id)
    return True


def _vision(samples, gaps, receipt, worst):
    # Evaluate every frame separately. Even when contact is ambiguous, the
    # height or baseline offset can still contradict the apparent motion.
    complete = _same_trial(samples, receipt) and not (gaps - {"ambiguous_grasp", "below_review_effort"})
    contradicted = bool(gaps & _CONTRADICTIONS)
    for i, sample in enumerate(samples):
        position = sample.get("position_check") or {}
        for name in ("position", "follow", "rise", "stationary"):
            if name == "stationary" and i == 0:
                continue
            check = sample.get(name + "_check") or {}
            error, limit = check.get("error_m"), check.get("tolerance_m")
            if not (_number(error) and _number(limit) and min(error, limit) >= 0):
                complete = False
                continue
            worst[name] = max(worst.get(name, 0.), float(error))
            if error > limit:
                contradicted = True
        if "baseline_error_m" in position or "baseline_tolerance_m" in position:
            offset, limit = position.get("baseline_error_m"), position.get("baseline_tolerance_m")
            if not (_number(offset) and _number(limit) and min(offset, limit) >= 0):
                complete = False
            elif offset > limit:
                contradicted = True
        check = sample.get("rise_check") or {}
        rise, minimum = check.get("rise_m"), check.get("minimum_rise_m")
        if not (_number(rise) and _number(minimum) and minimum >= 0):
            complete = False
        elif rise <= minimum:
            contradicted = True
    if contradicted:
        return False
    return True if complete else None


def assess_grasp(samples, gaps, receipt):
    """Describe the current stationarity series, without reading any user or model verdict."""
    receipt = receipt or {}
    issues = set(gaps or ())
    for sample in samples:
        issues.update(sample.get("gaps") or ())
    contact = _contact(samples, issues)
    worst = {}
    visual = _vision(samples, issues, receipt, worst)
    if contact in ("fault", "lost"):
        assessment = contact
    elif visual is False:
        assessment = "contradicted"
    elif visual is True:
        assessment = "supported" if contact == "consistent" else "visual_only"
    else:
        assessment = "inconclusive"
    first = samples[0] if samples else {}
    return dict(assessment=assessment, visual_support=visual, contact=contact,
                arm=first.get("arm"), camera=first.get("camera"), action_id=receipt.get("action_id"),
                samples=len(samples), frame_ids=[s.get("frame_id") for s in samples],
                max_error_m=worst, gaps=sorted(issues))


def visual_series(samples, assessment, state):
    """Check whether visual motion resolves a narrow-jaw ambiguity.

    The host's frame UUID alone cannot prove that RGB and depth both
    advanced. Keep the contact verdict in the audit record even on success.
    """
    if (len(samples) < 2 or assessment.get("visual_support") is not True
            or assessment.get("contact") != "ambiguous"
            or set(assessment.get("gaps", ())) != {"ambiguous_grasp"}):
        return False
    for index, sample in enumerate(samples):
        if (not residual_load(state, sample.get("feedback", {}), sample.get("contact_check", {}).get("contact_effort_nm"))
                or sample.get("target") != state.get("target")
                or sample.get("calibration_version") != state.get("calibration")
                or index and not advancing_exposures(samples[index - 1], sample)):
            return False
    return True
