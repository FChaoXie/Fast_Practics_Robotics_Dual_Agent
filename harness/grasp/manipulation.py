"""Observation-driven, resumable skills. All device writes go through the action journal."""
from __future__ import annotations

from time import time
from uuid import uuid4

import numpy as np

from harness.motion.action_feedback import policy_for
from harness.operator import gripper_scope
from harness.perception.active_view import (Stages, _exposure, _fresh_projection, activate_observe, bind_instance, find_object, fresh, measure,
                          options, pose, probe_view, xyz)
from harness.motion.alignment import alignment_step, orientation_error, placement_pose
from harness.runtime.execution import Invocation
from harness.runtime.physical_state import decision as holding_decision, releasing, usable as accepted_holding, verified_release
from harness.motion.feedback_monitor import loaded_after_closing
from harness.grasp.grasp_assessment import assess_grasp, visual_series
from harness.grasp.grasp_recovery import (LIFT_RECHECK_GAPS, PRE_LIFT_RECHECK_GAPS, advancing_exposures,
                             closure_effort, closure_width, completed_lift,
                             legacy_ambiguous_lift, legacy_lift, legacy_visual_loss, original_close,
                             residual_load, review_limits)
from harness.runtime.journal import compact, same_action_value
from harness.perception.keyframes import _pose_delta, _save, capture_keyframe
from harness.grasp.lift_measurement import displacement, repeatability


def _metric(*values):
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not np.isfinite(v) or v < 0:
            raise ValueError("Expected finite nonnegative lengths and effort")


def _worker(ctx, arm):
    inv = ctx.cell.inventory
    key = inv.choose("arm", arm or inv.aliases.get("operator"), gripper=True)
    if key not in inv.candidates("arm", gripper=True):
        raise LookupError(f"No gripper on {key}")
    return key


def _evidence(ctx, arm, target, observation, **fields):
    """Only E, after live reads, issues evidence. User-supplied held flags are never used."""
    token = uuid4().hex
    proof = dict(arm=arm, target=target, frame_id=observation["frame_id"],
                 camera=observation["camera"], action_id=observation.get("last_action_id"),
                 calibration_version=ctx.cell.revision, **fields)
    ctx.job["evidence"][token] = compact(proof)
    ctx.event("manipulation_evidence", observation_id=token, **proof)
    return dict(proof, observation_id=token, measurement=observation, gaps=[])


def _point(ctx, target, camera, arm, save=False, *, retain=None, track=False, position_only=False):
    frame = ctx.call("capture_keyframe", camera=camera, arm=arm, save=save)
    if retain is not None:
        retain[:] = [frame]
    m = measure(ctx, frame, target, track=track, position_only=position_only)
    if frame.get("pose_source") == "stationary_bracket":
        m["before_capture_s"] = frame["poses"][arm].get("sdk_timestamp")
    if not m.get("gaps") and m.get("point_base_m") is None:
        m["gaps"] = ["missing_base_transform"]
    return m


def _last_gripper(ctx, arm):
    # Another task may have opened or reclosed this gripper while we were paused.
    row = ctx.session.log.db.execute(
        "SELECT id,state FROM actions WHERE cell=? AND state!='NOT_SENT' "
        "AND json_extract(intent,'$.device')=? AND json_extract(intent,'$.operation')='set_gripper_width' "
        "ORDER BY rowid DESC LIMIT 1", (ctx.cell.id, arm)).fetchone()
    if row and row["state"] == "COMPLETED":
        return row["id"]


def _grasp(ctx, arm, target=None):
    """Restrict baselines to this task, or consecutive direct calls in this live session."""
    state = ctx.job.get("grasp_baselines", {}).get(arm)
    if state is None and ctx.path.startswith("direct"):
        state = getattr(ctx.session, "_direct_grasps", {}).get(arm)
    if not state or state["calibration"] != ctx.cell.revision:
        return {}
    if target is not None and state["target"] != compact(target):
        return {}
    if _last_gripper(ctx, arm) == state["action_id"]:
        return state
    return {}


def _close_baseline(ctx, receipt, initial):
    details = receipt["details"]
    before = details.get("gripper_before") or {}
    if ctx.cell.inventory.platform != "piper":
        return before or initial.get("gripper_before") or {}, None
    # The adapter stores the raw sample even when it was too old for the monitor.
    # A zero-width closure may have been confirmed without accepting the baseline.
    feedback = details.get("feedback", {})
    # Explicit load control does not capture a pre-close reading. Keep the
    # actual controller classification even when no adaptive baseline exists.
    if feedback.get("stable") is True and not feedback.get("gaps") and not before:
        return {}, feedback.get("closure")
    stamp, sent = before.get("sdk_timestamp"), details.get("sent_at_s")
    age = policy_for(ctx.cell, ctx.job["task"]).get("max_age_s")
    if not (feedback.get("stable") and stamp and sent and age and 0 < stamp <= sent
            and sent - stamp <= age):
        return {}, None
    if feedback.get("closure") == "target_reached":
        return before, "target_reached"
    if feedback.get("closure") == "load_detected" and feedback.get("load_source") == "change_from_baseline":
        return before, "load_detected"
    return {}, None


def _invalidate(ctx, arm, state, gaps=()):
    ctx.job["evidence"] = {k: v for k, v in ctx.job["evidence"].items()
                           if v["arm"] != arm or not (v.get("candidate") or v.get("held"))}
    if not state:
        return
    # A previous trial is necessary. Never turn a failed close, a loss of
    # load, or any post-lift failure into a recoverable pre-lift observation.
    eligible = state.get("candidate") is True or state.get("recheck") in ("pending", "lift_pending")
    path = state.get("lift_path")
    if path:
        ctx.job.get("manipulation", {}).get(path, {}).pop("visual_review", None)
    if (eligible and gaps and path and set(gaps) <= LIFT_RECHECK_GAPS and
            completed_lift(ctx, arm, state, path, ctx.job.get("manipulation", {}).get(path, {}))):
        state.update(recheck="lift_pending", lift_gaps=list(gaps))
    elif (eligible and gaps and "grasp_rotation" in state and "lift_path" not in state
          and "lift" not in state and set(gaps) <= PRE_LIFT_RECHECK_GAPS):
        state["recheck"] = "pending"
    else:
        state["recheck"] = "invalid"
        if gaps and (path or arm in ctx.job.get("holding_decisions", {})):
            state.setdefault("invalid_gaps", list(gaps))
            if ctx.job.get("holding_report", {}).get("arm") == arm:
                ctx.job.pop("holding_report")
    state.pop("lift", None)
    state.pop("candidate", None)
    state.pop("visual_confirmation", None)
    if arm in ctx.job.get("holding_decisions", {}):
        row = ctx.job["holding_decisions"][arm]
        row.update(physical_proof=False)
        if state.get("recheck") == "invalid" or not row.get("accepted"):
            row.update(status="observation_invalidated", accepted=False)


def _stale(feedback, policy, *references):
    refs = [t for t in references if t is not None]
    hardware = feedback.get("source") == "piper_sdk"
    if not refs and not hardware:
        return False
    stamp = feedback.get("sdk_timestamp")
    return (not stamp or not np.isfinite(stamp) or any(stamp <= t for t in refs)
            or (hardware and "max_age_s" in policy and not 0 <= time() - stamp <= policy["max_age_s"]))


def _opening(ctx, arm, target, stages, requested, placing=False):
    if requested is not None:
        return requested
    if "opening" in stages.record:
        return stages.record["opening"]
    device = ctx.cell.inventory.devices[arm]
    limits = device.get("gripper_range_m")
    previous = _grasp(ctx, arm, target).get("before", {}) if placing else {}
    if limits is None:
        f = ctx.call("get_gripper_feedback", arm=arm)
        limits = f.get("sdk_range_m")
        if limits is None:
            # Do not mistake the current *loaded* opening for a release setpoint.
            value = previous.get("width_m") if placing else f.get("width_m")
            if value is None or value <= 0:
                raise ValueError("missing_gripper_open_range")
            _metric(value)
            return stages.remember("opening", value)
    if len(limits) != 2:
        raise ValueError("Expected gripper_range_m=[minimum,maximum]")
    _metric(*limits)
    if limits[0] >= limits[1]:
        raise ValueError("Invalid gripper range")
    return stages.remember("opening", limits[1])


def _contact(feedback, width_m, contact_effort_nm, width_tol_m, before):
    if feedback.get("faults") or feedback.get("enabled") is False:
        return "gripper_fault"
    if feedback.get("source") == "piper_sdk" and (
            feedback.get("enabled") is not True or feedback.get("faults") is None):
        return "gripper_status_unknown"
    if feedback.get("held") is False:
        return "not_held"
    width = feedback.get("width_m")
    if width is None or not np.isfinite(width):
        return "missing_gripper_width"
    if width < 0 or width < width_m - width_tol_m:
        return "unexpected_gripper_width"
    effort = feedback.get("effort_nm")
    reference = before.get("effort_nm")
    if width <= width_m + width_tol_m:
        if (feedback.get("held") is True or (effort is not None and
                (abs(effort) >= contact_effort_nm if contact_effort_nm is not None
                 else reference is not None and abs(effort) > abs(reference)))):
            return "ambiguous_grasp"
        return "empty_closure"
    if contact_effort_nm is None and feedback.get("held") is True:
        return None
    if effort is None or not np.isfinite(effort):
        return "missing_gripper_effort"
    if contact_effort_nm is None:
        if not before:
            return "missing_gripper_baseline"
        if not loaded_after_closing(before, feedback, width_m, width_tol_m):
            return "no_measured_closing_load"
        return None
    if abs(effort) < contact_effort_nm:
        return "insufficient_gripper_effort"
    return None


def _live_contact(ctx, state, feedback, width_m, threshold):
    """Resolve the same arm/closure-specific policy for passive reads and visual tools."""
    policy = policy_for(ctx.cell, ctx.job["task"])
    width_tol = closure_width(state, policy)
    original = state.get("threshold")
    stage = ctx.job.get("manipulation", {}).get(state.get("lift_path"), {})
    criteria = stage.get("lift_criteria", {})
    limits = None
    if (criteria and criteria.get("close_id") == state.get("action_id")
            and stage.get("lift", {}).get("action_id")):
        limits = review_limits(stage, stage["lift"]["action_id"], policy, state)
        width_tol = limits["width_tol_m"]["effective_m"]
    before = state.get("before", {})
    # Operator edits affect the interpretation of this trial's new readings
    # only. They never rewrite the controller receipt or its command.
    approved = closure_effort(state)
    if limits and stage.get("review_criteria", {}).get("operator_confirmed") is True:
        approved = limits["contact_effort_nm"]["effective_nm"]
    if approved is not None:
        threshold = approved
        if original is not None:
            original = approved
    gap = _contact(feedback, width_m, original if state else threshold, width_tol, before)
    if not gap and state and threshold is not None and threshold != original:
        gap = _contact(feedback, width_m, threshold, width_tol, before)
        if gap == "insufficient_gripper_effort" and not state.get("lift_path"):
            gap = "below_review_effort"
    effective = limits["contact_effort_nm"]["effective_nm"] if limits else original
    if approved is not None:
        effective = approved
    if not gap and effective is not None:
        gap = _contact(feedback, width_m, effective, width_tol, before)
        if (gap == "insufficient_gripper_effort" and limits
                and limits["contact_effort_nm"]["original_nm"] != effective):
            gap = "below_review_effort"
    if (gap == "insufficient_gripper_effort" and (approved is not None or state.get("grasp_rotation"))
            and abs(feedback.get("effort_nm") or 0.) > 0):
        gap = "below_review_effort"
    minimum = max(threshold or 0., effective or 0.) or None
    check = dict(width_m=feedback.get("width_m"), requested_m=width_m,
                 closed_limit_m=width_m + width_tol, width_tol_m=width_tol,
                 effort_nm=feedback.get("effort_nm"), contact_effort_nm=minimum,
                 adaptive=bool(state and original is None), gap=gap)
    # An earlier visual decision resolves this narrow-jaw ambiguity only.
    # The caller still checks the target, follow error and feedback freshness.
    proof = state.get("visual_confirmation")
    if (gap == "ambiguous_grasp" and proof and state.get("lift")
            and proof["close_id"] == state["action_id"] and proof["action_id"] == state["lift"]["last_action_id"]
            and residual_load(state, feedback, minimum)):
        check["resolved_by"] = proof["source"]
        gap = None
    return gap, check


def note_gripper_feedback(ctx, arm, feedback):
    """A separate sensor read can disprove a trial but cannot create one."""
    state = _grasp(ctx, arm)
    if "grasp_rotation" not in state or state.get("recheck") == "invalid":
        return
    gap, _ = _live_contact(ctx, state, feedback, state["width_m"], state["threshold"])
    if gap in ("ambiguous_grasp", "below_review_effort") and accepted_holding(ctx.session, ctx.job, arm):
        return
    if gap:
        _invalidate(ctx, arm, state, [gap])


def _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm, tolerance_m,
                     grasp_offset_m, save=False, *, observation=None, frozen_position=None):
    """Check a measured contact and the selected object's position relative to the fingers."""
    if observation is None:
        track = bool(_held_reference(ctx, _grasp(ctx, arm, target)).get("tracking_features"))
        m = _point(ctx, target, camera, arm, save, track=track)
    else:
        m = observation
    feedback = ctx.call("get_gripper_feedback", arm=arm)
    gaps = list(m["gaps"])
    policy = policy_for(ctx.cell, ctx.job["task"])
    baseline = _grasp(ctx, arm, target)
    # Localization is independent of the lift and its later review settings.
    edit = ctx.job.get("operator_localization")
    edited = bool(edit and baseline and "lift" not in baseline
                  and edit["path"] == ctx.path and edit["arm"] == arm
                  and edit["action_id"] == baseline["action_id"])
    if frozen_position:
        edited = frozen_position["source"] == "operator"
        tolerance_m = frozen_position["tolerance_m"]
    elif edited:
        tolerance_m = edit["tolerance_m"]
    before = baseline.get("before", {})
    if baseline and baseline["width_m"] != width_m:
        gaps.append("different_gripper_setpoint")
    gap, m["contact_check"] = _live_contact(ctx, baseline, feedback, width_m, contact_effort_nm)
    reviewing = baseline.get("recheck") in ("pending", "passed", "lift_pending")
    if gap:
        gaps.append(gap)
        if gap == "empty_closure" and baseline.get("closure") == "load_detected":
            gaps.append("lost_closing_load")
    elif baseline.get("closure") == "target_reached" and not baseline.get("residual_at_close"):
        gaps.append("gripper_reopened_after_empty_closure")
    if _stale(feedback, policy, m.get("before_capture_s"), before.get("sdk_timestamp")):
        gaps.append("stale_gripper_feedback")
    if not m["gaps"]:
        tcp = pose(m["T_base_tcp"])
        original = xyz(baseline.get("offset", [0., 0., 0.]))
        if baseline.get("grasp_rotation") is not None:
            # An alignment may have rotated the gripper about the object.
            original = tcp[:3, :3] @ np.asarray(baseline["grasp_rotation"]).T @ original
        if grasp_offset_m is None:
            grasp_offset_m = original
        m["grasp_offset_m"] = xyz(grasp_offset_m).tolist()
        delta = xyz(m["point_base_m"]) - tcp[:3, 3]
        distance = float(np.linalg.norm(delta + xyz(grasp_offset_m)))
        check = dict(error_m=distance, tolerance_m=tolerance_m,
                     source="operator" if edited else "tool")
        if reviewing or edited:
            # Both distances are measured. Only a matched, scoped operator
            # edit can revise the localization criterion of an existing trial.
            check.update(baseline_error_m=float(np.linalg.norm(delta + original)),
                         original_tolerance_m=baseline["tolerance_m"],
                         baseline_tolerance_m=tolerance_m if edited else baseline["tolerance_m"])
        m["position_check"] = check
        if distance > tolerance_m or ("baseline_error_m" in check and
                                      check["baseline_error_m"] > check["baseline_tolerance_m"]):
            gaps.append("object_not_at_gripper")
    if gaps:
        _invalidate(ctx, arm, baseline, gaps)
    change = None
    if feedback.get("effort_nm") is not None and before.get("effort_nm") is not None:
        change = abs(feedback["effort_nm"]) - abs(before["effort_nm"])
    return dict(m, feedback=feedback, gripper_before=before, effort_change_nm=change,
                width_residual_m=None if feedback.get("width_m") is None else feedback["width_m"] - width_m,
                gaps=gaps)


def _track(before, after, tolerance_m, *, report=None, archived=False):
    if after["gaps"]:
        return list(after["gaps"])
    # Only the two-frame recovery can span a camera restart. Live action
    # comparisons and the two new frames retain strict counter ordering.
    if not (_fresh_projection(before, after) if archived else fresh(before, after)):
        return ["missing_new_frame"]
    stamp = before["feedback"].get("sdk_timestamp")
    if stamp is not None and (after["feedback"].get("sdk_timestamp") or 0) <= stamp:
        return ["stale_gripper_feedback"]
    measurement = displacement(before, after, tolerance_m)
    if report:
        after[report] = measurement
    return [] if measurement["error_m"] <= tolerance_m else ["object_did_not_follow"]


def _checked_contact(ctx, arm, state, sample, save):
    """Recheck a previous candidate on fresh samples, never an empty or unverified close."""
    if state and not state.get("candidate") and "recheck" not in state:
        width_tol = state.get("width_tol_m", policy_for(ctx.cell, ctx.job["task"]).get("width_tol_m", 0.))

        def contact_gap(feedback):
            return _contact(feedback, state["width_m"], state["threshold"], width_tol, state["before"])

        eligible = legacy_visual_loss(ctx, arm, state, contact_gap)
        # Legacy check_holding could issue an inconsistent candidate token.
        _invalidate(ctx, arm, state)
        if eligible:
            state["recheck"] = "pending"
    pending = state.get("recheck") == "pending"
    first = sample(save and not pending)
    if first["gaps"] or "lift" in state or state.get("recheck") not in ("pending", "passed"):
        return first

    def still_bound():
        return (state.get("recheck") in ("pending", "passed") and
                _grasp(ctx, arm, state["target"]) is state and
                original_close(ctx, arm, state) is not None)

    if not still_bound():
        _invalidate(ctx, arm, state)
        return dict(first, gaps=["grasp_action_changed"])
    if not pending:
        return first
    second = sample(save)
    if second["gaps"]:
        return second
    if not still_bound() or first.get("last_action_id") != second.get("last_action_id"):
        _invalidate(ctx, arm, state)
        return dict(second, gaps=["grasp_action_changed"])
    gaps = _stationary_gaps(ctx, arm, state, first, second)
    if gaps:
        return dict(second, gaps=gaps)
    if state.pop("initial_review", False):
        bind_instance(ctx, state["target"], second, arm)
    state.update(candidate=True, recheck="passed")
    ctx.event("grasp_revalidated", arm=arm, action_id=state["action_id"], target=state["target"],
              previous_frame_id=first["frame_id"], frame_id=second["frame_id"])
    return dict(second, revalidated=True, previous_frame_id=first["frame_id"])


def _follow_limit(state, observation):
    return min(state["tolerance_m"], observation.get("follow_check", {}).get("tolerance_m", state["tolerance_m"]))


def _stationary_gaps(ctx, arm, state, first, second, *, previous=None):
    for observation in (first, second):
        if (not observation.get("frame_id") or observation.get("arm") != arm or
                observation.get("target") != state["target"] or
                observation.get("calibration_version") != state["calibration"]):
            return ["grasp_observation_mismatch"]
        stamp = observation["feedback"].get("sdk_timestamp")
        if type(stamp) not in (int, float) or not np.isfinite(stamp) or stamp <= 0:
            return ["stale_gripper_feedback"]
    if (first.get("camera") != second.get("camera") or
            first.get("camera_stream_id") != second.get("camera_stream_id")):
        return ["grasp_observation_mismatch"]
    if ctx.cell.inventory.platform == "piper" and not advancing_exposures(previous or first, second):
        return ["missing_new_frame"]
    policy = policy_for(ctx.cell, ctx.job["task"])
    if ("width_tol_m" in policy and
            abs(second["feedback"]["width_m"] - first["feedback"]["width_m"]) > policy["width_tol_m"]):
        return ["unstable_gripper_width"]
    return _track(first, second, _follow_limit(state, first), report="stationary_check")


def _held_reference(ctx, state):
    """Keep patches in the local stage only. A later closure cannot reuse them."""
    lift = state.get("lift", {})
    if not lift:
        return {}
    stage = ctx.job.get("manipulation", {}).get(state.get("lift_path"), {})
    features = stage.get("held_features")
    if features and features.get("frame_id") == lift.get("frame_id"):
        return dict(lift, tracking_features=features)
    return lift


def _holding_source(ctx, arm, target, observation):
    """Trust only a lift from the current grasp or a fresh, target-aware device reading."""
    if observation.get("gaps"):
        return None
    state = _grasp(ctx, arm, target)
    if state and (row := accepted_holding(ctx.session, ctx.job, arm)):
        return row["source"]
    feedback = observation["feedback"]
    lift = _held_reference(ctx, state)
    if state.get("candidate") and lift:
        # The placement tolerance must not weaken the original grasp evidence.
        gaps = _track(lift, observation, _follow_limit(state, lift), report="holding_check")
        if gaps:
            observation["holding_gaps"] = gaps
            _invalidate(ctx, arm, state, gaps)
            return None
        return "observed_lift"
    # A workcell may already hold an object when a job starts. A planner's
    # assertion, a torque threshold or a jaw width cannot create this identity.
    station = ctx.cell.inventory.devices[arm]
    age = ctx.cell.config.get("feedback_monitor", {}).get("max_age_s")
    stamp = feedback.get("sdk_timestamp")
    if (station.get("held_target_feedback") is True and feedback.get("held") is True
            and feedback.get("held_target") == compact(target)
            and feedback.get("enabled") is True and feedback.get("faults") == []
            and type(stamp) in (float, int) and type(age) in (float, int)
            and np.isfinite([stamp, age]).all() and 0 <= time() - stamp <= age):
        return "device_target"


def _pending_lift(ctx, arm, state, save=False):
    if not state or "lift" in state or accepted_holding(ctx.session, ctx.job, arm):
        return None
    path = _lift_path(ctx, arm, state)
    stage = ctx.job.get("manipulation", {}).get(path)
    if stage and (state.get("recheck") != "invalid" or "lift_criteria" not in stage
                  or state.get("lift_path") == path and "invalid_gaps" not in state):
        return _review_lift(ctx, arm, state, path, save)


def _holding_camera(ctx, arm, state):
    lift = state.get("lift")
    if not lift:
        stage = ctx.job.get("manipulation", {}).get(_lift_path(ctx, arm, state), {})
        lift = stage.get("before_lift", {})
    return lift.get("camera") or state.get("camera")


def _require_holding(ctx, arm, target, observe, save=False):
    # Recovery must precede the caller's observation. Its own contact criteria,
    # camera frame and placement/alignment landmarks still need to be current.
    review = _pending_lift(ctx, arm, _grasp(ctx, arm, target), save)
    if review and review["gaps"]:
        return review
    sample = observe()
    if sample["gaps"]:
        sample.pop("tracking_features", None)
        return sample
    source = _holding_source(ctx, arm, target, sample)
    sample.pop("tracking_features", None)
    if source is None:
        return dict(sample, held=None, gaps=["missing_confirmed_holding"])
    return dict(sample, held=True, holding_source=source)


def _reported_result(ctx, arm, state):
    """Publish a decision with its historical receipt, never a synthetic visual proof."""
    row = state and accepted_holding(ctx.session, ctx.job, arm)
    if not row:
        return
    phase = row.get("phase", "lift")
    stage = ctx.job["manipulation"][row["path"]]
    receipt = stage[phase]
    ctx.event("holding_decision_reused", arm=arm, source=row["source"], close_id=row["close_id"],
              path=ctx.path, action_id=row["action_id"], physical_proof=row["physical_proof"])
    return dict(arm=arm, target=state["target"], candidate=True, held=True, holding_source=row["source"],
                holding_state="reported_held", physical_proof=row["physical_proof"], action_id=row["action_id"],
                close_id=row["close_id"], phase=phase, receipt=receipt, gaps=[])


def _carried_position(ctx, arm, state, sample, offset=None):
    """Measure geometry for the next operation, without re-running a grasp verdict.

    A camera used to localize the object need not be the camera used to
    observe the original lift. Keep fresh fault and loss feedback authoritative.
    """
    if sample.get("gaps"):
        return sample
    if sample.get("point_base_m") is None or sample.get("T_base_tcp") is None:
        return dict(sample, gaps=["missing_base_transform"])
    feedback = ctx.call("get_gripper_feedback", arm=arm)
    gap, contact = _live_contact(ctx, state, feedback, state["width_m"], state.get("threshold"))
    policy = policy_for(ctx.cell, ctx.job["task"])
    gaps = [gap] if gap and gap not in ("ambiguous_grasp", "below_review_effort") else []
    if _stale(feedback, policy, sample.get("before_capture_s"), state.get("before", {}).get("sdk_timestamp")):
        gaps.append("stale_gripper_feedback")
    if not accepted_holding(ctx.session, ctx.job, arm) and not gaps:
        gaps.append("grasp_action_changed")
    if offset is None:
        offset = pose(sample["T_base_tcp"])[:3, 3] - xyz(sample["point_base_m"])
    return dict(sample, feedback=feedback, contact_check=contact, grasp_offset_m=xyz(offset).tolist(), gaps=gaps)


def _at(start, p):
    goal = pose(start)
    goal[:3, 3] = xyz(p)
    return goal.tolist()


def _threshold(ctx, value):
    limits = [v for v in (value, policy_for(ctx.cell, ctx.job["task"]).get("contact_effort_nm"))
              if v is not None]
    for v in limits:
        _metric(v)
        if not v:
            raise ValueError("contact_effort_nm must be a positive measured torque threshold")
    return max(limits, default=None)


def _grip(effort_nm, contact_effort_nm=None):
    if effort_nm is not None:
        _metric(effort_nm)
    return options(effort_nm=effort_nm, contact_effort_nm=contact_effort_nm)


def probe_grasp(ctx, target, width_m=0., tolerance_m=None, arm=None, camera=None, effort_nm=None,
                contact_effort_nm=None, grasp_offset_m=(0, 0, 0), save=False, width_tol_m=None):
    """Trial close at current TCP. Defaults to zero width and measured load increase vs pre-close.
    For a new close, `contact_effort_nm` specifies a measured torque minimum.
    `width_tol_m` sets the contact interpretation boundary above the requested
    opening. The motion receipt retains its original station checks. Verify target at TCP. Candidate only.
    """
    if tolerance_m is None:
        tolerance_m = policy_for(ctx.cell, ctx.job["task"]).get("grasp_localization_tol_m")
    if width_tol_m is None:
        width_tol_m = policy_for(ctx.cell, ctx.job["task"]).get("width_tol_m", 0.)
    _metric(width_m, tolerance_m, width_tol_m)
    arm = _worker(ctx, arm)
    contact_effort_nm = _threshold(ctx, contact_effort_nm)
    grip = _grip(effort_nm, contact_effort_nm)
    stages = Stages(ctx)
    def at_fingers():
        m = _point(ctx, target, camera, arm)
        if not m["gaps"]:
            center = xyz(m["point_base_m"]) + xyz(grasp_offset_m)
            if np.linalg.norm(center - pose(m["T_base_tcp"])[:3, 3]) > tolerance_m:
                m["gaps"].append("object_not_at_gripper")
        # On PiPER only the adapter reading bound to the completed action is authoritative.
        if not m["gaps"] and contact_effort_nm is None and ctx.cell.inventory.platform != "piper":
            m["gripper_before"] = ctx.call("get_gripper_feedback", arm=arm)
        return m
    initial = stages.before("before_close", "close", at_fingers)
    if initial["gaps"]:
        return dict(initial, candidate=False)
    with gripper_scope.preparing(ctx, "close", arm, width_m):
        receipt = stages.write("close", "set_gripper_width", arm=arm, width_m=width_m, **grip)
    previous = ctx.job.get("grasp_baselines", {}).get(arm)
    if previous and previous["action_id"] == receipt["action_id"]:
        # Re-entering a completed stage must not recreate a candidate from
        # a single sample or undo evidence of lost contact.
        if (_grasp(ctx, arm, target) is not previous or "grasp_rotation" not in previous
                or previous.get("recheck") == "invalid" or "lift" in previous):
            return dict(candidate=False, held=None, receipt=receipt, gaps=["grasp_trial_invalidated"])
        if reported := _reported_result(ctx, arm, previous):
            return reported
        result = check_holding(ctx, target=target, arm=arm, camera=camera, save=save,
                               tolerance_m=min(tolerance_m, previous["tolerance_m"]))
        return dict(result, receipt=receipt)
    before, closure = _close_baseline(ctx, receipt, initial)
    state = compact(dict(target=target, before=before, action_id=receipt["action_id"],
                         calibration=ctx.cell.revision, width_m=width_m, tolerance_m=tolerance_m,
                         threshold=contact_effort_nm, offset=grasp_offset_m, camera=camera, closure=closure,
                         width_tol_m=width_tol_m))
    approved = policy_for(ctx.cell, ctx.job["task"]).get("_operator_contact_effort_nm")
    if approved is not None:
        state["width_review"] = dict(close_id=state["action_id"], contact_effort_nm=approved,
                                     operator_confirmed=True)
    if closure == "target_reached":
        state["residual_at_close"] = residual_load(state, receipt["details"]["feedback"])
    ctx.job.setdefault("grasp_baselines", {})[arm] = state
    gripper_scope.first_close(ctx.job, arm, state["action_id"])
    if ctx.path.startswith("direct"):
        ctx.session.__dict__.setdefault("_direct_grasps", {})[arm] = state
    after = _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm,
                             tolerance_m, grasp_offset_m, save)
    if not fresh(initial, after):
        after["gaps"].append("missing_new_frame")
    if after["gaps"]:
        # A first ambiguous reading has not proved a grasp. Preserve the
        # measured pose for a read-only recheck of the identical closure.
        reviewable = set(after["gaps"]) <= {"ambiguous_grasp", "below_review_effort", "insufficient_gripper_effort"}
        if (reviewable and after.get("position_check")
                and abs(after["feedback"].get("effort_nm") or 0.) > 0
                and residual_load(state, after["feedback"], 0.)
                and original_close(ctx, arm, state) is not None):
            state.update(recheck="pending", initial_review=True,
                         grasp_rotation=pose(after["T_base_tcp"])[:3, :3].tolist())
        return dict(after, candidate=False, receipt=receipt)
    if _grasp(ctx, arm, target) is not state:
        return dict(after, candidate=False, receipt=receipt, gaps=["grasp_action_changed"])
    if original_close(ctx, arm, state) is None:
        _invalidate(ctx, arm, state)
        return dict(after, candidate=False, held=None, receipt=receipt, gaps=["unverified_close_receipt"])
    state["candidate"] = True
    state["grasp_rotation"] = pose(after["T_base_tcp"])[:3, :3].tolist()
    bind_instance(ctx, target, after, arm)
    return dict(_evidence(ctx, arm, target, after, candidate=True, held=None), receipt=receipt)


def _lift_path(ctx, arm, state):
    """Find a dispatched trial even after a crash before the receipt checkpoint."""
    if not state:
        return None
    if state.get("lift_path"):
        return state["lift_path"]
    for path, stage in ctx.job.get("manipulation", {}).items():
        before = stage.get("before_lift", {})
        close_id = stage.get("lift_criteria", {}).get("close_id", before.get("last_action_id"))
        if (before.get("arm") == arm and close_id == state["action_id"] and
                ("lift" in stage or ctx.session.log.has_dispatched_child(ctx.job["id"], path + ".lift"))):
            return path


def _lift_checks(before, after, criteria, *, review=False):
    # A valid exposure still measures motion if contact or localization is
    # inconclusive. Keep those failures, regardless of the tracking result.
    gaps = list(after["gaps"])
    if gaps and not set(gaps) <= {"ambiguous_grasp", "object_not_at_gripper", "below_review_effort"}:
        return gaps
    visual = dict(after, gaps=[])
    gaps.extend(_track(before, visual, criteria["co_motion_tolerance_m"], report="follow_check", archived=review))
    if "follow_check" in visual:
        follow = after["follow_check"] = visual["follow_check"]
        rise = follow["rise_m"]
        expected, tolerance = criteria["lift_m"], criteria["rise_tolerance_m"]
        # A change in permissible height error must not also change how
        # much upward motion was needed to distinguish a lift from noise.
        minimum = criteria.get("minimum_rise_m", tolerance)
        after["rise_check"] = dict(rise_m=rise, expected_m=expected, error_m=abs(rise - expected),
                                   minimum_rise_m=minimum, tolerance_m=tolerance)
        if (not gaps or set(gaps) <= {"ambiguous_grasp", "below_review_effort"}) and (
                rise <= minimum or abs(rise - expected) > tolerance):
            gaps.append("lift_not_observed")
    return gaps


def _lift_sample(ctx, arm, state, stage, criteria, save, review):
    before = stage["before_lift"]
    target, camera = state["target"], before["camera"]
    sample = _point(ctx, target, camera, arm, save, track=True)
    after = _observe_contact(ctx, target, arm, camera, state["width_m"],
                             _threshold(ctx, criteria["contact_effort_nm"]), criteria["tolerance_m"],
                             criteria["grasp_offset_m"], observation=sample, frozen_position=before["position_check"])
    gaps = _lift_checks(before, after, criteria, review=review)
    if after.get("frame_id"):
        previous = stage.get("last_lift_sample")
        stamp = after["feedback"].get("sdk_timestamp")
        if previous and not _fresh_projection(previous, after):
            gaps = gaps or ["missing_new_frame"]
        elif previous and previous.get("sdk_timestamp") and (stamp or 0) <= previous["sdk_timestamp"]:
            gaps = gaps or ["stale_gripper_feedback"]
        else:
            stage["last_lift_sample"] = dict(_exposure(after), sdk_timestamp=stamp)
            if (after.get("camera") == camera and _grasp(ctx, arm, target) is state
                    and "follow_check" in after):
                return after, gaps, True
    return after, gaps or ["grasp_observation_mismatch"], False


def _accept_lift(ctx, arm, state, stage, after, features, *, source=None):
    """Issue one observation token for a completed lift with a measured rise."""
    before, receipt = stage["before_lift"], stage["lift"]
    stage.pop("visual_review", None)
    if ctx.job.get("holding_report", {}).get("action_id") == receipt["action_id"]:
        ctx.job.pop("holding_report")
    if features:
        stage["held_features"] = features
    else:
        stage.pop("held_features", None)
    extra = {}
    if source:
        # Keep the raw jaw reading and disagreement available to the user.
        after = dict(after, contact_uncertainty=after["grasp_assessment"]["gaps"], gaps=[],
                     holding_source=source)
        extra["holding_source"] = source
    result = dict(_evidence(ctx, arm, state["target"], after, held=True, lift_m=after["rise_check"]["rise_m"],
                            previous_frame_id=before["frame_id"], **extra), receipt=receipt)
    state.update(candidate=True, lift=compact(after))
    decision = ctx.job.get("holding_decisions", {}).get(arm)
    if decision and decision.get("close_id") == state["action_id"]:
        decision.update(physical_proof=True, action_id=receipt["action_id"], status="held")
    state.pop("recheck", None)
    state.pop("lift_gaps", None)
    if source:
        state["visual_confirmation"] = dict(
            source=source, action_id=receipt["action_id"], close_id=state["action_id"],
            observation_id=result["observation_id"], frame_id=after["frame_id"])
        if source == "vision":
            from harness.runtime.physical_state import remember
            remember(ctx.job, dict(arm=arm, path=state["lift_path"], target=state["target"],
                                   calibration=state["calibration"], physical_proof=True,
                                   **state["visual_confirmation"]))
    return result


def promote_report(session, job, binding, source):
    """Combine a human/R report with the current, independently measured series.

    A report never creates a frame, closes a gripper or repeats a lift. When
    only a close exists there is no measured relative motion to promote.
    """
    if source not in ("operator", "model") or binding.get("phase") == "close":
        return None
    path, arm = binding["path"], binding["arm"]
    ctx = Invocation(session, job, path)
    state = _grasp(ctx, arm, binding["target"])
    stage = job.get("manipulation", {}).get(path, {})
    review = stage.get("visual_review") or {}
    after = review.get("measurement") or {}
    assessment = stage.get("latest_assessment") or {}
    if (not after or state.get("recheck") != "lift_pending" or state.get("invalid_gaps")
            or state.get("lift_path") != path or state.get("action_id") != binding["close_id"]
            or binding["calibration"] != session.cell.revision or after.get("arm") != arm
            or binding["action_id"] != session.log.latest_action(job["cell"])
            or assessment.get("action_id") != binding["action_id"]
            or after.get("last_action_id") != binding["action_id"]
            or after.get("grasp_assessment") != assessment or not assessment.get("visual_support")
            or after.get("frame_id") != stage.get("last_lift_sample", {}).get("frame_id")
            or after.get("frame_id") != assessment.get("review_frame_id")
            or review.get("criteria") != stage.get("review_criteria")
            or review.get("original") != stage.get("lift_criteria")
            or not completed_lift(ctx, arm, state, path, stage)):
        return None
    result = _accept_lift(ctx, arm, state, stage, after, review.get("features"), source=source)
    origin = job.get("failure", {}).get("origin") or {}
    if origin.get("tool") == "check_holding":
        state["visual_confirmation"]["resume_check"] = origin.get("path")
    ctx.event("holding_resolved", source=source, action_id=binding["action_id"],
              frame_id=after["frame_id"], arm=arm, path=path)
    return result


def _accepted_result(ctx, state, stage):
    """Reuse a bound decision on resuming its failed step, never a new trial."""
    proof = state.get("visual_confirmation") or {}
    token = proof.get("observation_id")
    evidence = ctx.job.get("evidence", {}).get(token)
    after = state.get("lift", {})
    if (not evidence or not after or evidence.get("held") is not True
            or proof["close_id"] != state.get("action_id")
            or proof["action_id"] != stage.get("lift", {}).get("action_id")
            or proof["action_id"] != ctx.session.log.latest_action(ctx.job["cell"])
            or proof["frame_id"] != after.get("frame_id") or evidence.get("frame_id") != proof["frame_id"]
            or not completed_lift(ctx, evidence["arm"], state, state["lift_path"], stage)):
        return None
    return dict(evidence, observation_id=token, measurement=after, gaps=[], receipt=stage["lift"])


def _lift_observations(ctx, arm, state, path, stage, save, *, review=False, overrides=None):
    """Use independent stationary exposures. A fault or lost load always wins."""
    before, receipt, original = stage["before_lift"], stage["lift"], stage["lift_criteria"]
    stage.pop("visual_review", None)
    # Keep a decision across inconclusive rechecks of the same closure. A loss,
    # changed epoch or device fault invalidates it independently in active_report.
    report = ctx.job.get("holding_report") or {}
    if report.get("action_id") == receipt["action_id"] and report.get("source") == "model":
        ctx.job.pop("holding_report")
    criteria = dict(original)
    criteria.setdefault("minimum_rise_m", original["rise_tolerance_m"])
    if overrides:
        for key in ("co_motion_tolerance_m", "rise_tolerance_m", "minimum_rise_m"):
            criteria[key] = overrides[key]["effective_m"]
    policy = policy_for(ctx.cell, ctx.job["task"])
    # Auto-sample when there is a hardware counter or clock for both
    # streams. Retain the original cadence on single-stream adapters.
    minimum = 2 if review else 1
    paired = all(any(before.get(role + key) is not None for key in ("_device_frame_id", "_device_time_s"))
                 for role in ("color", "depth"))
    default = 3 if paired else minimum
    count = policy.get("lift_observation_frames", default)
    count = max(minimum, count) if type(count) is int and count > 0 else default
    samples, failed = [], None
    for _ in range(count):
        after, gaps, usable = _lift_sample(ctx, arm, state, stage, criteria, save, review)
        if usable and samples:
            first = samples[0]
            if (first.get("last_action_id") != after.get("last_action_id") or
                    not completed_lift(ctx, arm, state, path, stage)):
                pair_gaps = ["grasp_action_changed"]
            else:
                _, pair_gaps = _pose_delta({arm: first}, {arm: after}, policy)
                if not pair_gaps:
                    # Ambiguous contact still permits a visual diagnostic.
                    visual = dict(after, gaps=[])
                    pair_gaps = _stationary_gaps(ctx, arm, state, first, visual, previous=samples[-1])
                    if "stationary_check" in visual:
                        after["stationary_check"] = visual["stationary_check"]
            usable = "stationary_check" in after
            gaps = list(dict.fromkeys([*gaps, *pair_gaps]))
        if usable:
            samples.append(after)
        if gaps:
            _invalidate(ctx, arm, state, gaps)
            failed = dict(after, gaps=gaps, held=None, receipt=receipt,
                          **options(before_keyframe_path=before.get("keyframe_path")))
            # Collect diagnostic scatter on independent exposures, never after
            # a fault, loss of load, stale reading or conflicting action.
            if ((count <= 2 and set(gaps) != {"ambiguous_grasp"}) or not usable or not set(gaps) <= LIFT_RECHECK_GAPS
                    or state.get("recheck") != "lift_pending"):
                break
    result = failed if failed is not None else after
    features = result.pop("tracking_features", None)
    if review:
        result["review_limits"] = overrides
    assessment = assess_grasp(samples, result.get("gaps", ()), receipt)
    assessment.update(arm=arm, camera=before["camera"])
    # The measurement explaining a failure can be older than the last image.
    # An RGB reviewer can still inspect a fresh frame without a usable depth fit.
    last = stage.get("last_lift_sample", {})
    if (last.get("frame_id") and last["frame_id"] == after.get("frame_id")
            and after.get("arm") == arm and after.get("target") == state["target"]
            and after.get("camera") == before["camera"] and after.get("last_action_id") == receipt["action_id"]
            and after.get("calibration_version") == ctx.cell.revision and not state.get("invalid_gaps")
            and "missing_new_frame" not in gaps):
        assessment["review_frame_id"] = last["frame_id"]
        if last["frame_id"] != result.get("frame_id"):
            result["latest_observation"] = {k: after[k] for k in (
                "frame_id", "camera", "arm", "calibration_version", "last_action_id") if k in after}
    stage["latest_assessment"] = result["grasp_assessment"] = assessment
    scatter = repeatability(samples)
    if scatter:
        result["repeatability"] = scatter
    if failed is not None:
        if (len(samples) == count and assessment.get("review_frame_id") == after.get("frame_id")
                and state.get("recheck") == "lift_pending" and not state.get("invalid_gaps")
                and visual_series(samples, assessment, state)
                and completed_lift(ctx, arm, state, path, stage)):
            # Use the newest measured exposure even when the ambiguous read
            # was earlier. An independent reviewer may resolve a two-frame
            # series. Three consistent observations suffice without a reviewer.
            current = dict(after, grasp_assessment=assessment, repeatability=scatter)
            latest_features = current.pop("tracking_features", None) or features
            if review:
                current["review_limits"] = overrides
            # A prior operator report can resolve the same two-frame ambiguity
            # once its missing evidence arrives. R can only cite images it saw.
            from harness.grasp.holding_reports import active_report
            if (report.get("source") == "operator" and report.get("action_id") == receipt["action_id"]
                    and active_report(ctx.session, ctx.job)):
                return _accept_lift(ctx, arm, state, stage, current, latest_features, source="operator")
            if count >= 3:
                return _accept_lift(ctx, arm, state, stage, current, latest_features, source="vision")
            stage["visual_review"] = compact(dict(measurement=current, features=latest_features,
                                                  criteria=stage.get("review_criteria"), original=original))
        return failed
    if review:
        after.update(revalidated=True, previous_frame_id=samples[0]["frame_id"])
        ctx.event("lift_revalidated", arm=arm, action_id=receipt["action_id"], target=state["target"],
                  previous_frame_id=samples[0]["frame_id"], frame_id=after["frame_id"], path=path,
                  review_limits=after["review_limits"], repeatability=scatter)
    return _accept_lift(ctx, arm, state, stage, after, features)


def _review_lift(ctx, arm, state, path, save, requested=None):
    """Re-enter the original stage through reads only. Never call Stages.write here."""
    stage = ctx.job.get("manipulation", {}).get(path, {})
    before = stage.get("before_lift", {})
    denied = dict(arm=arm, held=None, candidate=False, gaps=["grasp_action_changed"])
    if (not state or "grasp_rotation" not in state or before.get("gaps") != []
            or before.get("target") != state["target"] or before.get("arm") != arm
            or before.get("calibration_version") != state["calibration"]
            or before.get("gripper_before") != state["before"]
            or not before.get("position_check") or not before.get("frame_id")):
        return denied
    receipt = completed_lift(ctx, arm, state, path, stage)
    if not receipt:
        return denied
    denied.update(receipt=receipt, gaps=["missing_grasp_baseline"])
    criteria = stage.get("lift_criteria")
    previous = None
    def contact_gap(feedback):
        width_tol = (criteria or {}).get("width_tol_m", closure_width(state, policy_for(ctx.cell, ctx.job["task"])))
        return _contact(feedback, state["width_m"], state["threshold"], width_tol, state["before"])

    if not criteria or state.get("recheck") == "invalid":
        if before.get("last_action_id") != state["action_id"] or contact_gap(before.get("feedback", {})):
            return denied
    if not criteria:
        # Old checkpoints discarded the candidate for every post-lift gap.
        # Reconstruct only from the recorded skill call, never a new proposal.
        legacy = legacy_lift(ctx, arm, state, path, receipt, contact_gap)
        if not legacy:
            return denied
        args, after = legacy["args"], legacy["output"]
        if after.get("camera") != before["camera"] or args.get("target") != state["target"]:
            return denied
        threshold = args.get("contact_effort_nm")
        criteria = dict(close_id=state["action_id"], lift_m=args["lift_m"], tolerance_m=args["tolerance_m"],
                        grasp_offset_m=args.get("grasp_offset_m"), co_motion_tolerance_m=args["tolerance_m"],
                        rise_tolerance_m=args["tolerance_m"],
                        contact_effort_nm=state["threshold"] if threshold is None else threshold)
        previous = dict(_exposure(after), sdk_timestamp=after["feedback"].get("sdk_timestamp"))
    elif criteria["close_id"] != state["action_id"]:
        return denied
    elif state.get("recheck") == "invalid":
        if state.get("invalid_gaps"):
            return dict(denied, gaps=list(state["invalid_gaps"]))
        if not legacy_ambiguous_lift(ctx, arm, state, path, receipt, stage, contact_gap):
            return denied
    goal = pose(before["T_base_tcp"])
    goal[2, 3] += criteria["lift_m"]
    if (not same_action_value(stage["lift_intent"]["args"].get("T_base_tcp"), goal.tolist()) or
            (criteria["grasp_offset_m"] is not None and
             not same_action_value(criteria["grasp_offset_m"], before.get("grasp_offset_m")))):
        return denied
    if requested and any(not same_action_value(criteria.get(k), v) for k, v in requested.items()):
        return dict(denied, gaps=["lift_criteria_changed"])
    if requested and (accepted := _accepted_result(ctx, state, stage)):
        return accepted
    if requested and (reported := _reported_result(ctx, arm, state)):
        return reported
    try:
        overrides = review_limits(stage, receipt["action_id"], policy_for(ctx.cell, ctx.job["task"]),
                                  state, criteria=criteria)
    except ValueError:
        return dict(denied, gaps=["lift_criteria_changed"])
    if previous:
        stage["last_lift_sample"] = previous
    elif state.get("recheck") == "invalid":
        ctx.event("lift_observation_reopened", path=path, arm=arm, action_id=receipt["action_id"],
                  reason="ambiguous_grasp", frame_id=stage["last_lift_sample"]["frame_id"])
    stage.update(lift=receipt, lift_criteria=criteria)
    state.update(lift_path=path, recheck="lift_pending")
    return _lift_observations(ctx, arm, state, path, stage, save, review=True, overrides=overrides)


def probe_lift(ctx, target, lift_m, tolerance_m, width_m=None, arm=None, camera=None,
               contact_effort_nm=None, grasp_offset_m=None, speed_percent=None, save=False,
               co_motion_tolerance_m=None, rise_tolerance_m=None, minimum_rise_m=None):
    """Trial lift along base +Z after a successful probe_grasp on this arm and target.
    Require fresh width/effort and visual co-motion across the lift.
    A visual-only pre-lift loss needs two fresh matching samples before dispatch.
    Re-enter a completed lift at its original path to check the grasp with fresh
    observations. The lift cannot be sent twice for that same closure. The original
    criteria stay in the receipt history. An operator may confirm co-motion,
    rise error, jaw opening and measured contact torque limits for
    [new observations](manipulation.md#changing-the-criteria-for-a-fresh-review).
    The original closing baseline and required load change remain in force.
    RGB-D streams with device counters or clocks default to three observations.
    minimum_rise_m is the minimum observable rise, separate from rise_tolerance_m
    (allowable deviation from the commanded rise). It must be smaller than lift_m.
    Omit width_m and contact_effort_nm to reuse trial grasp settings.
    """
    arm = _worker(ctx, arm)
    state = _grasp(ctx, arm, target)
    if state and not state.get("lift_path") and (reported := _reported_result(ctx, arm, state)):
        # A stale queued lift is unnecessary after a closure-only decision.
        # Do not expose the closure as a lift receipt.
        reported["close_receipt"] = reported.pop("receipt")
        return dict(reported, skipped="holding_already_accepted", lift_performed=False)
    camera = camera or state.get("camera")
    if width_m is None:
        width_m = state.get("width_m", 0.)
    if contact_effort_nm is None:
        contact_effort_nm = state.get("threshold")
    _metric(width_m, tolerance_m, lift_m)
    contact_effort_nm = _threshold(ctx, contact_effort_nm)
    if not lift_m:
        raise ValueError("Expected a positive lift_m")
    stages = Stages(ctx)
    criteria = compact(dict(close_id=state.get("action_id"), lift_m=lift_m, tolerance_m=tolerance_m,
                            contact_effort_nm=contact_effort_nm, grasp_offset_m=grasp_offset_m,
                            **options(co_motion_tolerance_m=co_motion_tolerance_m,
                                      rise_tolerance_m=rise_tolerance_m, minimum_rise_m=minimum_rise_m)))
    if "lift" in stages.record or ctx.session.log.has_dispatched_child(ctx.job["id"], ctx.path + ".lift"):
        before = stages.record.get("before_lift", {})
        if (width_m != state.get("width_m") or camera and camera != before.get("camera")
                or speed_percent != stages.record.get("lift_intent", {}).get("args", {}).get("speed_percent")):
            return dict(held=None, gaps=["lift_criteria_changed"])
        return _review_lift(ctx, arm, state, ctx.path, save, criteria)
    if state.get("lift") or _lift_path(ctx, arm, state):
        return dict(held=None, gaps=["lift_already_dispatched"])
    policy = policy_for(ctx.cell, ctx.job["task"])
    for name in ("co_motion_tolerance_m", "rise_tolerance_m"):
        _metric(criteria.setdefault(name, policy.get(name, tolerance_m)))
    _metric(criteria.setdefault("minimum_rise_m", policy.get(
        "minimum_rise_m", min(criteria["rise_tolerance_m"], lift_m / 2))))
    if criteria["minimum_rise_m"] >= lift_m:
        raise ValueError("minimum_rise_m must be smaller than lift_m")
    if speed_percent is None:
        criteria["default_speed_percent"] = ctx.cell.inventory.devices[arm].get("speed_percent")

    retained = [] if save else None
    def sample(save_frame):
        m = _point(ctx, target, camera, arm, retain=retained, track=True)
        return _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm,
                                tolerance_m, grasp_offset_m, observation=m)
    before = stages.before("before_lift", "lift", lambda: _checked_contact(ctx, arm, state, sample, False))
    if before["gaps"]:
        before.pop("tracking_features", None)
        return dict(before, held=None)
    if not state.get("candidate") or _grasp(ctx, arm, target) is not state:
        before.pop("tracking_features", None)
        return dict(before, gaps=["missing_grasp_baseline"], held=None)
    if original_close(ctx, arm, state) is None:
        before.pop("tracking_features", None)
        return dict(before, gaps=["grasp_action_changed"], held=None)
    goal = pose(before["T_base_tcp"])
    goal[2, 3] += lift_m
    criteria["width_tol_m"] = closure_width(state, policy)
    stages.record["lift_criteria"] = criteria
    stages.write("lift", "move_l", arm=arm, T_base_tcp=goal.tolist(), **options(speed_percent=speed_percent))
    state["lift_path"] = ctx.path
    result = _lift_observations(ctx, arm, state, ctx.path, stages.record, save)
    if retained and result["gaps"]:
        key = _save(ctx, retained[0])
        stages.record["before_lift"]["keyframe_path"] = result["before_keyframe_path"] = key
    return result


def check_holding(ctx, target=None, tolerance_m=None, arm=None, camera=None, width_m=None,
                  contact_effort_nm=None, grasp_offset_m=None, save=False):
    """Read live width, measured torque and target position. Reuse a matching trial grasp.
    Report held after an observed lift and fresh follow-up or target-aware device feedback.
    Recheck a visual-only loss before or after the lift with at least two fresh observations. Never command a motion.
    A bound holding decision is reused without another grasp check. This does not attest
    to a physical observation or replace geometry, placement or insertion criteria.
    """
    arm = _worker(ctx, arm)
    state = _grasp(ctx, arm, target)
    if target is None:
        target = state.get("target")
    confirmation = state.get("visual_confirmation", {})
    # Reuse the original token for a redundant planner check in the same scene.
    # A new measurement request or changed action still uses the live read path.
    resume = confirmation.get("resume_check") == ctx.path
    redundant = (confirmation and not ctx.job.get("operator_scope") and not save
                 and camera in (None, state.get("camera"))
                 and all(v is None for v in (tolerance_m, width_m, contact_effort_nm, grasp_offset_m)))
    if resume or redundant:
        if resume:
            confirmation.pop("resume_check", None)
        stage = ctx.job.get("manipulation", {}).get(state.get("lift_path"), {})
        accepted = _accepted_result(ctx, state, stage)
        if accepted:
            return dict(accepted, candidate=True, holding_state="held")
    if reported := _reported_result(ctx, arm, state):
        return reported
    result = _pending_lift(ctx, arm, state, save)
    if result:
        if result["gaps"]:
            return dict(result, holding_state="unknown", candidate=False)
        # Explicit caller criteria still apply in addition to the frozen trial.
        if all(v is None for v in (tolerance_m, camera, width_m, contact_effort_nm, grasp_offset_m)):
            return dict(result, candidate=True, holding_state="held", holding_source="observed_lift")
    confirmed = state.get("lift", {})
    position = confirmed.get("position_check", {})
    camera = camera or confirmed.get("camera") or state.get("camera")
    if tolerance_m is None:
        tolerance_m = position.get("tolerance_m", state.get("tolerance_m"))
    if target is None or tolerance_m is None:
        feedback = ctx.call("get_gripper_feedback", arm=arm)
        if feedback.get("held") is False:
            _invalidate(ctx, arm, state)
            return dict(held=False, candidate=False, holding_state="empty",
                        feedback=feedback, gaps=["not_held"])
        return dict(held=None, candidate=False, holding_state="unknown",
                    feedback=feedback, gaps=["missing_grasp_context"])
    if width_m is None:
        width_m = state.get("width_m", 0.)
    _metric(width_m, tolerance_m)
    threshold = _threshold(ctx, state.get("threshold") if contact_effort_nm is None else contact_effort_nm)
    frozen = None
    if position.get("source") == "operator":
        frozen = dict(position, tolerance_m=min(tolerance_m, position["tolerance_m"]))
    def sample(save_frame):
        return _observe_contact(ctx, target, arm, camera, width_m, threshold, tolerance_m,
                                grasp_offset_m, save_frame, frozen_position=frozen)
    current = _checked_contact(ctx, arm, state, sample, save)
    lifted = _held_reference(ctx, state)
    if lifted and not current["gaps"]:
        current["gaps"] = _track(lifted, current, tolerance_m, report="holding_check")
        if current["gaps"]:
            _invalidate(ctx, arm, state, current["gaps"])
    if current["gaps"]:
        current.pop("tracking_features", None)
        empty = _empty(current, threshold) or current["gaps"] == ["not_held"]
        return dict(current, held=False if empty else None, candidate=False,
                    holding_state="empty" if empty else "unknown")
    source = _holding_source(ctx, arm, target, current)
    current.pop("tracking_features", None)
    if not source and (not state.get("candidate") or _grasp(ctx, arm, target) is not state):
        return dict(current, candidate=False, held=None, holding_state="unknown",
                    gaps=current.get("holding_gaps", ["missing_grasp_baseline"]))
    return _evidence(ctx, arm, target, current, candidate=True, held=True if source else None,
                     holding_source=source, holding_state="held" if source else "candidate")


def _pick_attempt(ctx, target, open_width_m, width_m, approach_m, lift_m, tolerance_m,
                  arm, camera, speed_percent, effort_nm, contact_effort_nm, grasp_offset_m,
                  rotation, nearby, save_keyframes, width_tol_m):
    offset = xyz(grasp_offset_m)
    stages = Stages(ctx)
    first = stages.before("localize", "approach", lambda: _point(ctx, target, camera, arm, "localize" in save_keyframes))
    if first["gaps"]:
        return first
    tcp = pose(first["T_base_tcp"])
    if rotation is not None:
        if np.shape(rotation) != (3, 3):
            raise ValueError("rotation must be 3x3")
        tcp[:3, :3] = rotation
    approach = _at(tcp, xyz(first["point_base_m"]) + offset + [0, 0, approach_m])
    with gripper_scope.preparing(ctx, "open", arm, open_width_m):
        stages.write("open", "set_gripper_width", arm=arm, width_m=open_width_m, **_grip(effort_nm))
    speed = options(speed_percent=speed_percent)
    stages.write("approach", "move_l", arm=arm, T_base_tcp=approach, **speed, **options(nearby=nearby))

    def correct():
        m = _point(ctx, target, camera, arm, "approach" in save_keyframes)
        if not m["gaps"] and not fresh(first, m):
            m["gaps"].append("missing_new_frame")
        return m
    refined = stages.before("refine", "approach_target", correct)
    if refined["gaps"]:
        return refined
    correction = xyz(refined["point_base_m"]) - xyz(first["point_base_m"])
    goal = _at(tcp, xyz(refined["point_base_m"]) + offset)
    stages.write("approach_target", "move_l", arm=arm, T_base_tcp=goal, **speed)
    args = dict(target=target, tolerance_m=tolerance_m, arm=arm, camera=camera, width_m=width_m,
                contact_effort_nm=contact_effort_nm, grasp_offset_m=grasp_offset_m)
    candidate = stages.once("trial", lambda: stages.call(
        "trial", "probe_grasp", **args, effort_nm=effort_nm, save="grasp" in save_keyframes,
        **options(width_tol_m=width_tol_m)))
    if candidate["gaps"]:
        return candidate
    # Acceptance of a closure never starts a new test lift.
    held = candidate if candidate.get("phase") == "close" and candidate.get("held") is True else stages.call(
        "lift", "probe_lift", **args, lift_m=lift_m, **speed, save="test_lift" in save_keyframes)
    return dict(held, correction_m=correction.tolist(), grasp_frame_id=candidate.get("frame_id"),
                grasp_offset_m=offset.tolist())


def _empty(result, threshold):
    """An obstructed, high-load, unknown or ambiguous closure cannot authorize reopening."""
    f = result.get("feedback", {})
    effort = f.get("effort_nm")
    if not (result.get("gaps") == ["empty_closure"] and result.get("frame_id")
            and f.get("held") is not True and effort is not None and np.isfinite(effort)):
        return False
    if threshold is not None:
        return abs(effort) < threshold
    before = result.get("gripper_before", {})
    change = result.get("effort_change_nm")
    return (change is not None and np.isfinite(change) and change <= 0
            and all(s.get("enabled") is True and s.get("faults") == [] for s in (before, f))
            and before.get("width_m") is not None and before["width_m"] > f["width_m"])


def pick_object(ctx, target, open_width_m=None, width_m=0., approach_m=None, lift_m=None, tolerance_m=None,
                arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None,
                grasp_offset_m=(0, 0, 0), rotation=None, nearby=None, save_keyframes=(),
                retry_candidates=(), width_tol_m=None):
    """Locate, open, approach from base +Z, remeasure, close, trial lift and verify co-motion.
    target is an RGB selector, text or $seg.instance_ref. grasp_offset_m maps observed point to TCP in base axes.
    Optional 3x3 rotation. Only confirmed empty grips may use retry_candidates with new
    grasp_offset_m or rotation. Omit openings and torque threshold for device-based inference.
    """
    arm = _worker(ctx, arm)
    stages = Stages(ctx)
    open_width_m = _opening(ctx, arm, target, stages, open_width_m)
    _metric(open_width_m, width_m, approach_m, lift_m, tolerance_m)
    if width_tol_m is not None:
        _metric(width_tol_m)
    threshold = _threshold(ctx, contact_effort_nm)
    if not (open_width_m > width_m and approach_m and lift_m):
        raise ValueError("Expected open_width_m > width_m and positive approach and lift")
    candidates = [(xyz(grasp_offset_m).tolist(), rotation)]
    for item in retry_candidates:
        if not isinstance(item, dict) or not item or set(item) - {"grasp_offset_m", "rotation"}:
            raise ValueError("Retry candidates may only change grasp_offset_m or rotation")
        offset = xyz(item.get("grasp_offset_m", grasp_offset_m)).tolist()
        rot = item.get("rotation", rotation)
        if rot is not None:
            if np.shape(rot) != (3, 3):
                raise ValueError("rotation must be 3x3")
            check = np.eye(4)
            check[:3, :3] = rot
            pose(check)
        if not any(offset == prev and np.array_equal(rot, r) for prev, r in candidates):
            candidates.append((offset, rot))

    for i, (offset, rot) in enumerate(candidates):
        prior = stages.record.get(f"empty{i}")
        if prior is not None:
            continue
        branch = ctx if i == 0 else Invocation(ctx.session, ctx.job, f"{ctx.path}.retry{i}")
        if i:
            failure = stages.record[f"empty{i-1}"]
            def check_again():
                now = _observe_contact(branch, target, arm, camera, width_m, threshold,
                                       tolerance_m, candidates[i-1][0])
                stamp = failure["feedback"].get("sdk_timestamp")
                updated = stamp is None or (now["feedback"].get("sdk_timestamp") or 0) > stamp
                if _empty(now, threshold) and fresh(failure, now) and updated:
                    return dict(now, gaps=[])
                return dict(now, gaps=["empty_closure_not_confirmed"])
            check = Stages(branch).before("retry_empty", "open", check_again)
            if check["gaps"]:
                return check
        result = _pick_attempt(branch, target, open_width_m, width_m, approach_m, lift_m,
                               tolerance_m, arm, camera, speed_percent, effort_nm, threshold,
                               offset, rot, nearby, save_keyframes, width_tol_m)
        if (i+1 == len(candidates) or result.get("candidate") is not False
                or not _empty(result, threshold)):
            return dict(result, candidate_index=i, open_width_m=open_width_m)
        stages.remember(f"empty{i}", result)
        ctx.event("grasp_retry", reason="empty_closure", previous_frame_id=result["frame_id"],
                  next_candidate=i+1)
    raise ValueError("Retry candidates changed during recovery")


def _destination(ctx, destination, camera, arm):
    if isinstance(destination, (dict, str)):
        return _point(ctx, destination, camera, arm)
    return dict(point_base_m=xyz(destination).tolist(), gaps=[])


def _release_observation(ctx, evidence, arm, target, destination):
    """Resolve the named outcome through E's provenance, never through a supplied flag."""
    from harness.validation.completion import available
    job = ctx.job
    images = [dict(id=i) for i in job.get("planned_image_ids", ())] if job.get("plan_source") == "model" else []
    sources = available(ctx.session, job, images)
    key = evidence if isinstance(evidence, str) else evidence["seated_view"]
    row = sources.get(key)
    value = job["facts"].get(key)
    if not row or row.get("supplemental") or not isinstance(value, dict):
        return
    if isinstance(evidence, str):
        provider = ctx.session.catalog.specs.get(row["tool"])
        if (provider and provider.evidence == row["kind"] == "assembled" and value.get("assembled") is True
                and value.get("arm") == arm and value.get("target") == compact(target)
                and value.get("destination") == compact(destination)):
            return row
        return
    presented = job.get("planned_fact_versions", {})
    if (row["kind"] != "image" or row["tool"] != "inspect_image"
            or value.get("id") != row["image_id"] or value.get("upload_status") != "queued"
            or value.get("display_only")
            or any(presented.get(k) != job["fact_versions"].get(k) for k in evidence.values())):
        return
    # An unrelated view, a crop of the obstacle, or a mask sharing the frame's
    # lineage cannot stand for R seeing the held object at its destination.
    image = job["sources"].get(key, {}).get("step", {}).get("args", {}).get("image")
    frame = next((k for k in row["dependencies"] if image in ("$" + k, "$" + k + ".rgb")
                  and job["fact_nodes"][k]["tool"] == "capture_keyframe"), None)
    located = job["facts"].get(evidence["position"])
    source = sources.get(evidence["position"], {})
    if (frame and source.get("tool") == "find_object" and not source.get("supplemental")
            and isinstance(located, dict) and located.get("arm") == arm and located.get("target") == compact(target)
            and located.get("point_base_m") is not None and located.get("frame_id")
            and ctx.session._latest_exposures.get(located.get("camera")) == located["frame_id"]
            and located["frame_id"] == job["facts"][frame].get("frame_id")
            and row.get("frames") == [located["frame_id"]]):
        from harness.operator.directives import active_policy, camera_conflict
        if not camera_conflict(active_policy(ctx.session.catalog, job), located):
            return dict(row, point_base_m=located["point_base_m"])


def _seated_position(ctx, arm, camera, target, destination, offset, tolerance, evidence, held):
    """Check two fresh stationary observations and the placement R actually saw."""
    proof = _release_observation(ctx, evidence, arm, target, destination)
    if not proof:
        return dict(gaps=["missing_current_release_evidence"])
    anchor = _destination(ctx, destination, camera, arm)
    if anchor["gaps"]:
        return anchor
    goal = xyz(anchor["point_base_m"]) + xyz(offset)
    if "point_base_m" in proof and np.linalg.norm(xyz(proof["point_base_m"]) - goal) > tolerance:
        return dict(gaps=["object_outside_destination"])
    first = held()
    if first["gaps"]:
        return first
    last = held()
    if gaps := _track(first, last, tolerance):
        return dict(last, gaps=gaps)
    if any(v.get("last_action_id") != (proof["after_action"] or "") for v in (first, last)):
        return dict(last, gaps=["stale_release_evidence"])
    if np.linalg.norm(xyz(first["point_base_m"]) - xyz(last["point_base_m"])) > tolerance:
        return dict(last, gaps=["object_not_stable"])
    if any(np.linalg.norm(xyz(v["point_base_m"]) - goal) > tolerance for v in (first, last)):
        return dict(last, gaps=["object_outside_destination"])
    return dict(last, previous_frame_id=first["frame_id"], release_source=proof, destination_m=goal.tolist())


def place_object(ctx, target, destination, open_width_m=None, approach_m=None, tolerance_m=None,
                 width_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None,
                 contact_effort_nm=None, grasp_offset_m=None, place_offset_m=(0, 0, 0),
                 nearby=None, save_keyframes=(), release_evidence=None):
    """Locate held object, approach, verify co-motion, lower, release and withdraw along base +Z.
    Require a bound holding decision, verified lift or fresh independent target-aware device evidence.
    destination is object xyz in arm base, a visual landmark or $seg.instance_ref. Add place_offset_m.
    Verify open fingers and two fresh observations within tolerance_m after withdrawal.
    For an already seated object only, pass release_evidence={"seated_view":"view","position":"found"}
    naming the current full inspect_image seen by R and find_object on that same capture_keyframe,
    or a trusted matching assembled fact name. Use bare names without $. Verify twice and open in
    place. This mode leaves withdrawal and final verification to later steps.
    """
    arm = _worker(ctx, arm)
    stages = Stages(ctx)
    if (accepted := holding_decision(ctx.job, arm)) and accepted["target"] != compact(target):
        return dict(gaps=["holding_target_mismatch"])
    state = _grasp(ctx, arm, target)
    camera = camera or _holding_camera(ctx, arm, state)
    if width_m is None:
        width_m = state.get("width_m", 0.)
    if contact_effort_nm is None:
        contact_effort_nm = state.get("threshold")
    open_width_m = _opening(ctx, arm, target, stages, open_width_m, placing=True)
    seated = release_evidence is not None
    if seated and not (isinstance(release_evidence, str) and release_evidence.strip()
                       or isinstance(release_evidence, dict) and set(release_evidence) == {"seated_view", "position"}
                       and all(isinstance(v, str) and v.strip() for v in release_evidence.values())):
        raise ValueError("release_evidence must name current observations")
    _metric(open_width_m, width_m, tolerance_m)
    if not seated or approach_m is not None:
        _metric(approach_m)
    contact_effort_nm = _threshold(ctx, contact_effort_nm)
    if not (open_width_m > width_m and (seated or approach_m)):
        raise ValueError("Expected open_width_m > width_m and positive approach_m")
    speed = options(speed_percent=speed_percent)
    def observe():
        if state and accepted_holding(ctx.session, ctx.job, arm):
            sample = _point(ctx, target, camera, arm, position_only=True)
            return _carried_position(ctx, arm, state, sample, grasp_offset_m)
        return _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm,
                                tolerance_m, grasp_offset_m)
    def held():
        return _require_holding(ctx, arm, target, observe)
    def tracked(before):
        m = held()
        return dict(m, gaps=_track(before, m, tolerance_m))

    binding = compact(dict(arm=arm, target=target, destination=destination, offset=place_offset_m,
                           tolerance_m=tolerance_m, release_evidence=release_evidence))
    prior = stages.record.get("before_release", {}).get("release_binding")
    if (prior and not same_action_value(binding, prior)
            or seated and ("transport_intent" in stages.record or not prior and "release_intent" in stages.record)):
        raise ValueError("Changed placement release intent during recovery")
    if not seated:
        start = stages.before("before_transport", "transport", held)
        if start["gaps"]:
            return start
        if "release" not in stages.record:
            bind_instance(ctx, target, start, arm)
        anchor = stages.before("destination", "transport", lambda: _destination(ctx, destination, camera, arm))
        if anchor["gaps"]:
            return anchor
        expected = xyz(anchor["point_base_m"]) + xyz(place_offset_m)
        p = expected + xyz(start["grasp_offset_m"])
        above = _at(start["T_base_tcp"], p + [0, 0, approach_m])
        stages.write("transport", "move_l", arm=arm, T_base_tcp=above, **speed, **options(nearby=nearby))
        carried = stages.before("carried", "lower", lambda: tracked(start))
        if carried["gaps"]:
            return carried
        stages.write("lower", "move_l", arm=arm, T_base_tcp=_at(start["T_base_tcp"], p), **speed)

    def in_place():
        if seated:
            m = _seated_position(ctx, arm, camera, target, destination, place_offset_m,
                                 tolerance_m, release_evidence, held)
        else:
            m = tracked(carried)
            if not m["gaps"] and np.linalg.norm(xyz(m["point_base_m"]) - expected) > tolerance_m:
                m["gaps"].append("object_outside_destination")
        if not m["gaps"] and open_width_m <= m["feedback"]["width_m"]:
            m["gaps"].append("release_requires_wider_opening")
        return dict(m, close_id=state.get("action_id"), release_binding=binding)
    lower = stages.before("before_release", "release", in_place)
    if lower["gaps"]:
        return lower
    with releasing(ctx, arm, open_width_m, lower.get("last_action_id", ""), seated=seated):
        receipt = stages.write("release", "set_gripper_width", arm=arm, width_m=open_width_m, **_grip(effort_nm))

    def check_open(measurement):
        f = ctx.call("get_gripper_feedback", arm=arm)
        actual = f.get("width_m")
        monitor = policy_for(ctx.cell, ctx.job["task"])
        width_tol = monitor.get("width_tol_m", tolerance_m)
        ok = (not f.get("faults") and f.get("enabled") is not False and f.get("held") is not True
              and actual is not None and np.isfinite(actual) and actual > lower["feedback"]["width_m"]
              and abs(actual - open_width_m) <= width_tol)
        gaps = [] if ok else ["release_not_observed"]
        if f.get("source") == "piper_sdk":
            if f.get("enabled") is not True or f.get("faults") != []:
                gaps.append("gripper_status_unknown")
            if _stale(f, monitor, receipt["details"].get("sent_at_s"), measurement.get("before_capture_s")):
                gaps.append("stale_gripper_feedback")
        return dict(feedback=f, gaps=gaps)
    released = stages.before("open_feedback", "withdraw", lambda: check_open(lower))
    if released["gaps"]:
        return released
    if _last_gripper(ctx, arm) != receipt["action_id"]:
        return dict(gaps=["grasp_action_changed"])
    verified_release(ctx.job, arm, lower.get("close_id"), receipt["action_id"])
    bind_instance(ctx, target, lower, None)
    if seated:
        return dict(arm=arm, target=target, released=True, release_action_id=receipt["action_id"],
                    feedback=released["feedback"], destination_m=lower["destination_m"],
                    release_evidence=release_evidence, withdrawal_pending=True, gaps=[])
    stages.write("withdraw", "move_l", arm=arm, T_base_tcp=above, **speed)
    first = _point(ctx, target, camera, arm)
    if first["gaps"]:
        return first
    last = _point(ctx, target, camera, arm, "after_place" in save_keyframes)
    if last["gaps"]:
        return last
    final = check_open(last)
    gaps = final["gaps"]
    if not fresh(lower, first) or not fresh(first, last):
        gaps.append("missing_new_frame")
    if any(np.linalg.norm(xyz(m["point_base_m"]) - expected) > tolerance_m for m in (first, last)):
        gaps.append("object_outside_destination")
    if np.linalg.norm(xyz(first["point_base_m"]) - xyz(last["point_base_m"])) > tolerance_m:
        gaps.append("object_not_stable")
    if pose(last["T_base_tcp"])[2, 3] <= pose(lower["T_base_tcp"])[2, 3]:
        gaps.append("withdrawal_not_observed")
    movement = xyz(last["point_base_m"]) - xyz(lower["point_base_m"])
    withdrawal = pose(last["T_base_tcp"])[:3, 3] - pose(lower["T_base_tcp"])[:3, 3]
    if np.linalg.norm(withdrawal - movement) <= tolerance_m:
        gaps.append("object_not_separated_from_gripper")
    if gaps:
        return dict(last, placed=False, gaps=gaps, feedback=final["feedback"])
    return _evidence(ctx, arm, target, last, placed=True, held=False, destination=destination,
                     destination_m=expected.tolist(), place_offset_m=place_offset_m, tolerance_m=tolerance_m,
                     measured_positions_m=[first["point_base_m"], last["point_base_m"]],
                     error_m=max(float(np.linalg.norm(xyz(m["point_base_m"]) - expected)) for m in (first, last)),
                     previous_frame_id=first["frame_id"],
                     release_action_id=receipt["action_id"], feedback=final["feedback"])


def pick_and_place(ctx, target, destination, open_width_m=None, width_m=0., approach_m=None, lift_m=None,
                   tolerance_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None,
                   contact_effort_nm=None, grasp_offset_m=(0, 0, 0), place_offset_m=(0, 0, 0),
                   rotation=None, nearby=None, save_keyframes=(), retry_candidates=(), width_tol_m=None):
    """Pick and verify, then place and recheck locally. Supply approach_m, lift_m and tolerance_m.
    Omit open_width_m, width_m and contact_effort_nm for device range and relative load detection.
    """
    stages = Stages(ctx)
    args = dict(target=target, arm=arm, camera=camera, open_width_m=open_width_m, width_m=width_m,
                approach_m=approach_m, tolerance_m=tolerance_m, grasp_offset_m=grasp_offset_m,
                speed_percent=speed_percent, effort_nm=effort_nm, contact_effort_nm=contact_effort_nm,
                nearby=nearby, save_keyframes=save_keyframes)
    xyz(place_offset_m)
    if not isinstance(destination, (dict, str)):
        xyz(destination)
    picked = stages.once("pick", lambda: stages.call("pick", "pick_object", **args,
                         lift_m=lift_m, rotation=rotation, retry_candidates=retry_candidates,
                         **options(width_tol_m=width_tol_m)))
    if picked["gaps"] or picked.get("held") is not True:
        return picked
    args["grasp_offset_m"] = picked["grasp_offset_m"]
    args["open_width_m"] = picked["open_width_m"]
    placed = stages.call("place", "place_object", **args, destination=destination, place_offset_m=place_offset_m)
    return dict(placed, picked_frame_id=picked.get("frame_id"), correction_m=picked["correction_m"],
                candidate_index=picked["candidate_index"])


def align_objects(ctx, target, destination, tolerance_m, arm=None, camera=None, axes="xy",
                  offset_m=(0, 0, 0), speed_percent=None, attempts=2, save=False, *,
                  target_markers=(), destination_markers=(), R_base_goal=None,
                  rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None,
                  min_baseline_m=None, frame=None):
    """Align a held object or a configured rigid marker to a landmark or base xyz.
    Use an RGB selector, text or $seg.instance_ref. Reuse an accepted holding decision and remeasure alignment.
    Optional target_markers: one additional visual selector for yaw or two for 3D (+X, XY plane).
    Supply matching destination_markers or a 3x3 R_base_goal and rotation_tolerance_rad,
    max_rotation_rad and max_translation_m. Keep directed landmarks visible and distinct.
    An optional current $keyframe can supply the initial measured centres. Acquire again after each move.
    """
    _metric(tolerance_m)
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    if not all(isinstance(s, (list, tuple)) for s in (target_markers, destination_markers)):
        raise ValueError("Expected arrays of ordered landmarks")
    if (not axes and not target_markers) or set(axes) - set("xyz"):
        raise ValueError("axes must select x, y or z")
    if max_translation_m is not None:
        _metric(max_translation_m)
        if not max_translation_m:
            raise ValueError("max_translation_m must be positive")
    thresholds = {"error_m": tolerance_m}
    if target_markers:
        if len(target_markers) not in (1, 2) or any(not isinstance(m, (str, dict)) for m in target_markers):
            raise ValueError("Use one or two visual selectors for target_markers")
        if R_base_goal is not None:
            if destination_markers or np.shape(R_base_goal) != (3, 3):
                raise ValueError("Use either a 3x3 R_base_goal or destination_markers")
            matrix = np.eye(4)
            matrix[:3, :3] = R_base_goal
            R_base_goal = pose(matrix)[:3, :3]
        elif len(destination_markers) != len(target_markers):
            raise ValueError("Need matching destination_markers or a reference R_base_goal")
        if any(v is None for v in (rotation_tolerance_rad, max_rotation_rad, max_translation_m)):
            raise ValueError("Rotation requires rotation_tolerance_rad, max_rotation_rad and max_translation_m")
        _metric(rotation_tolerance_rad, max_rotation_rad)
        if not 0 < max_rotation_rad <= np.pi or rotation_tolerance_rad >= np.pi:
            raise ValueError("Require 0 < max_rotation_rad <= pi and rotation_tolerance_rad < pi")
        if min_baseline_m is None:
            min_baseline_m = tolerance_m
        _metric(min_baseline_m)
        thresholds["rotation_error_rad"] = rotation_tolerance_rad
    elif destination_markers or any(v is not None for v in (
            R_base_goal, rotation_tolerance_rad, max_rotation_rad, min_baseline_m)):
        raise ValueError("Angular alignment requires target_markers observed on every frame")
    arm = ctx.cell.inventory.choose("arm", arm)
    station = ctx.cell.inventory.devices[arm]
    markers = station.get("rigid_markers", ())
    rigid = isinstance(markers, (list, tuple)) and compact(target) in markers
    baseline = _grasp(ctx, arm, target)
    initial_frame = frame
    stages = Stages(ctx)
    initial_camera = stages.record.get("pair0", {}).get("camera") if "align0" in stages.record else None
    if initial_camera is None and isinstance(initial_frame, dict):
        initial_camera = initial_frame.get("camera")
    camera = camera or initial_camera or _holding_camera(ctx, arm, baseline)
    mask = np.array([axis in axes for axis in "xyz"])

    def sample():
        frame = None
        def observe():
            nonlocal frame
            if i == 0 and initial_frame is not None:
                # Stages.before skips this branch once the first correction has
                # a receipt. The old image is then historical, never a live input.
                from harness.perception.instance_recovery import _live
                frame = initial_frame
                if (not isinstance(frame, dict) or frame.get("arm") != arm
                        or getattr(ctx.session, "_live_keyframes", {}).get(frame.get("camera")) is not frame
                        or not _live(ctx, frame) or frame["camera"] != ctx.cell.inventory.choose("camera", camera)
                        or save and not frame.get("keyframe_path")):
                    return dict(gaps=["stale_frame"])
            else:
                frame = ctx.call("capture_keyframe", arm=arm, camera=camera, save=save)
            accepted = baseline and accepted_holding(ctx.session, ctx.job, arm)
            src = measure(ctx, frame, target, position_only=bool(accepted) or rigid,
                          track=not rigid and not accepted and bool(_held_reference(ctx, baseline).get("tracking_features")))
            if src["gaps"] or rigid:
                return src
            if not station.get("gripper"):
                return dict(src, gaps=["missing_confirmed_holding"])
            if src.get("point_base_m") is None:
                return dict(src, gaps=["missing_base_transform"])
            if frame.get("pose_source") == "stationary_bracket":
                src["before_capture_s"] = frame["poses"][arm].get("sdk_timestamp")
            if accepted:
                return _carried_position(ctx, arm, baseline, src)
            position = baseline.get("lift", {}).get("position_check", {})
            return _observe_contact(ctx, target, arm, camera, baseline.get("width_m", 0.),
                                    _threshold(ctx, baseline.get("threshold")),
                                    position.get("tolerance_m", baseline.get("tolerance_m", tolerance_m)),
                                    None, observation=src, frozen_position=position)
        src = observe() if rigid else _require_holding(ctx, arm, target, observe, save)
        if src["gaps"]:
            return src
        bind_instance(ctx, target, src, arm)

        def landmark(item):
            if not isinstance(item, (dict, str)):
                return dict(point_base_m=xyz(item).tolist(), gaps=[])
            # A destination or marker must not inherit the carried object's target_id.
            parent = ctx.search_scope
            try:
                ctx.search_scope = dict(parent or {}, target=item, target_id=None)
                return measure(ctx, frame, item, position_only=True)
            finally:
                ctx.search_scope = parent

        dest = landmark(destination)
        if dest["gaps"]:
            return dest
        if any(m.get("point_base_m") is None for m in (src, dest)):
            return dict(src, gaps=["missing_base_transform"])
        delta = (xyz(dest["point_base_m"]) + xyz(offset_m) - xyz(src["point_base_m"])) * mask
        obs = dict(src, destination_m=dest["point_base_m"], delta_m=delta.tolist(),
                   error_m=float(np.linalg.norm(delta)))
        if target_markers:
            points, refs = [], []
            for selectors, output in ((target_markers, points), (destination_markers, refs)):
                for selector in selectors:
                    point = landmark(selector)
                    if point["gaps"] or point.get("point_base_m") is None:
                        return dict(obs, gaps=point["gaps"] or ["missing_base_transform"])
                    output.append(point["point_base_m"])
            obs.update(orientation_error(src["point_base_m"], points, dest["point_base_m"],
                                         refs, R_base_goal, max(min_baseline_m, 1e-8)))
        return obs

    previous = None
    for i in range(attempts + 1):
        obs = stages.before(f"pair{i}", f"align{i}", sample) if i < attempts else sample()
        if obs["gaps"]:
            return dict(obs, aligned=False)
        if previous is not None and not fresh(previous, obs):
            return dict(obs, aligned=False, gaps=["missing_new_frame"])
        remaining = [name for name, limit in thresholds.items() if obs[name] > limit]
        if not remaining:
            fields = dict(error_m=obs["error_m"], axes=axes, destination=destination, offset_m=offset_m)
            if target_markers:
                fields.update(rotation_mode=obs["rotation_mode"], rotation_error_rad=obs["rotation_error_rad"],
                              R_base_goal=obs["R_base_goal"], target_markers=target_markers,
                              destination_markers=destination_markers)
            return _evidence(ctx, arm, target, obs, aligned=True, **fields)
        if i == attempts or previous and any(obs[k] >= previous[k] for k in remaining):
            return dict(obs, aligned=False, gaps=["alignment_not_reached"])
        tcp = alignment_step(obs, max_translation_m, max_rotation_rad, rotation_tolerance_rad)
        stages.write(f"align{i}", "move_l", arm=arm, T_base_tcp=tcp,
                     **options(speed_percent=speed_percent))
        previous = obs


def probe_alignment(ctx, target, destination, tolerance_m, arm=None, camera=None,
                    axes="xy", offset_m=(0, 0, 0), speed_percent=None, save=False, *,
                    target_markers=(), destination_markers=(), R_base_goal=None,
                    rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None,
                    min_baseline_m=None, frame=None):
    """One align_objects step, then remeasure. Set max_translation_m for a bounded probe.
    Rotation requires target_markers, a direction reference, angular tolerance and both step limits.
    """
    return align_objects(ctx, target, destination, tolerance_m, arm=arm, camera=camera, axes=axes,
                         offset_m=offset_m, speed_percent=speed_percent, attempts=1, save=save,
                         target_markers=target_markers, destination_markers=destination_markers,
                         R_base_goal=R_base_goal, rotation_tolerance_rad=rotation_tolerance_rad,
                         max_rotation_rad=max_rotation_rad, max_translation_m=max_translation_m,
                         min_baseline_m=min_baseline_m, frame=frame)


def register(catalog):
    catalog.register("placement_pose")(placement_pose)

    def add(fn, *deps, observation=False):
        catalog.register(fn.__name__, context=True, kind="skill", dependencies=deps,
                         observation=observation)(fn)
    add(capture_keyframe, "capture", observation=True)
    add(find_object, "capture_keyframe", observation=True)
    add(probe_view, "adjust_view", "find_object")
    add(activate_observe, "probe_view")
    add(probe_grasp, "find_object", "set_gripper_width", "get_gripper_feedback")
    add(probe_lift, "find_object", "get_gripper_feedback", "move_l")
    add(check_holding, "find_object", "get_gripper_feedback", observation=True)
    add(probe_alignment, "capture_keyframe", "move_l")
    add(align_objects, "probe_alignment")
    add(pick_object, "probe_grasp", "probe_lift")
    add(place_object, "find_object", "set_gripper_width", "get_gripper_feedback", "move_l")
    add(pick_and_place, "pick_object", "place_object")
