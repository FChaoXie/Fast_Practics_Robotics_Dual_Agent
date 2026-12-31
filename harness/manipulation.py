"""Observation-driven, resumable skills. All device writes go through the action journal."""
from __future__ import annotations

from time import time
from uuid import uuid4

import numpy as np

from .action_feedback import policy_for
from .active_view import (Stages, activate_observe, bind_instance, find_object, fresh, measure,
                          options, pose, probe_view, xyz)
from .alignment import alignment_step, orientation_error, placement_pose
from .execution import Invocation
from .feedback_monitor import loaded_after_closing
from .journal import compact
from .keyframes import capture_keyframe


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


def _point(ctx, target, camera, arm, save=False):
    frame = ctx.call("capture_keyframe", camera=camera, arm=arm, save=save)
    m = measure(ctx, frame, target)
    if frame.get("pose_source") == "stationary_bracket":
        m["before_capture_s"] = frame["poses"][arm].get("sdk_timestamp")
    if not m.get("gaps") and m.get("point_base_m") is None:
        m["gaps"] = ["missing_base_transform"]
    return m


def _grasp(ctx, arm, target=None):
    """Restrict baselines to this task, or consecutive direct calls in this live session."""
    state = ctx.job.get("grasp_baselines", {}).get(arm)
    if state is None and ctx.path.startswith("direct"):
        state = getattr(ctx.session, "_direct_grasps", {}).get(arm)
    if not state or state["calibration"] != ctx.cell.revision:
        return {}
    if target is not None and state["target"] != compact(target):
        return {}
    # Another task may have opened or reclosed this gripper while we were paused.
    row = ctx.session.log.db.execute(
        "SELECT id,state FROM actions WHERE cell=? AND state!='NOT_SENT' "
        "AND json_extract(intent,'$.device')=? AND json_extract(intent,'$.operation')='set_gripper_width' "
        "ORDER BY rowid DESC LIMIT 1", (ctx.cell.id, arm)).fetchone()
    if row and row["state"] == "COMPLETED" and row["id"] == state["action_id"]:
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


def _invalidate(ctx, arm, state):
    ctx.job["evidence"] = {k: v for k, v in ctx.job["evidence"].items()
                           if v["arm"] != arm or not (v.get("candidate") or v.get("held"))}
    state.pop("lift", None)
    state.pop("candidate", None)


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


def _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm, tolerance_m,
                     grasp_offset_m, save=False, *, observation=None):
    """Check a measured contact and the selected object's position relative to the fingers."""
    m = _point(ctx, target, camera, arm, save) if observation is None else observation
    feedback = ctx.call("get_gripper_feedback", arm=arm)
    gaps = list(m["gaps"])
    policy = policy_for(ctx.cell, ctx.job["task"])
    baseline = _grasp(ctx, arm, target)
    before = baseline.get("before", {})
    if baseline and baseline["width_m"] != width_m:
        gaps.append("different_gripper_setpoint")
    gap = _contact(feedback, width_m, contact_effort_nm, policy.get("width_tol_m", 0.), before)
    if gap:
        gaps.append(gap)
        if gap == "empty_closure" and baseline.get("closure") == "load_detected":
            gaps.append("lost_closing_load")
    elif baseline.get("closure") == "target_reached":
        gaps.append("gripper_reopened_after_empty_closure")
    if _stale(feedback, policy, m.get("before_capture_s"), before.get("sdk_timestamp")):
        gaps.append("stale_gripper_feedback")
    if not m["gaps"]:
        tcp = pose(m["T_base_tcp"])
        if grasp_offset_m is None:
            grasp_offset_m = xyz(baseline.get("offset", [0., 0., 0.]))
            if baseline.get("grasp_rotation") is not None:
                # An alignment may have rotated the gripper about the object.
                grasp_offset_m = tcp[:3, :3] @ np.asarray(baseline["grasp_rotation"]).T @ grasp_offset_m
        m["grasp_offset_m"] = xyz(grasp_offset_m).tolist()
        center = xyz(m["point_base_m"]) + xyz(grasp_offset_m)
        if np.linalg.norm(center - tcp[:3, 3]) > tolerance_m:
            gaps.append("object_not_at_gripper")
    if gaps:
        _invalidate(ctx, arm, baseline)
    change = None
    if feedback.get("effort_nm") is not None and before.get("effort_nm") is not None:
        change = abs(feedback["effort_nm"]) - abs(before["effort_nm"])
    return dict(m, feedback=feedback, gripper_before=before, effort_change_nm=change,
                width_residual_m=None if feedback.get("width_m") is None else feedback["width_m"] - width_m,
                gaps=gaps)


def _track(before, after, tolerance_m):
    if after["gaps"]:
        return list(after["gaps"])
    if not fresh(before, after):
        return ["missing_new_frame"]
    stamp = before["feedback"].get("sdk_timestamp")
    if stamp is not None and (after["feedback"].get("sdk_timestamp") or 0) <= stamp:
        return ["stale_gripper_feedback"]
    local = np.linalg.solve(pose(before["T_base_tcp"]), np.r_[xyz(before["point_base_m"]), 1.])
    expected = (pose(after["T_base_tcp"]) @ local)[:3]
    return [] if np.linalg.norm(xyz(after["point_base_m"]) - expected) <= tolerance_m else ["object_did_not_follow"]


def _holding_source(ctx, arm, target, observation):
    """Trust only a lift from the current grasp or a fresh, target-aware device reading."""
    if observation.get("gaps"):
        return None
    state = _grasp(ctx, arm, target)
    feedback = observation["feedback"]
    lift = state.get("lift")
    if state.get("candidate") and lift:
        # The placement tolerance must not weaken the original grasp evidence.
        if _track(lift, observation, state["tolerance_m"]):
            _invalidate(ctx, arm, state)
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


def _require_holding(ctx, arm, target, sample):
    if sample["gaps"]:
        return sample
    source = _holding_source(ctx, arm, target, sample)
    if source is None:
        return dict(sample, held=None, gaps=["missing_confirmed_holding"])
    return dict(sample, held=True, holding_source=source)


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
                contact_effort_nm=None, grasp_offset_m=(0, 0, 0), save=False):
    """Trial close at current TCP. Defaults to zero width and measured load increase vs pre-close.
    Optional contact_effort_nm overrides adaptive torque detection. Verify target at TCP. Candidate only.
    """
    _metric(width_m, tolerance_m)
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
    receipt = stages.write("close", "set_gripper_width", arm=arm, width_m=width_m, **grip)
    before, closure = _close_baseline(ctx, receipt, initial)
    state = compact(dict(target=target, before=before, action_id=receipt["action_id"],
                         calibration=ctx.cell.revision, width_m=width_m, tolerance_m=tolerance_m,
                         threshold=contact_effort_nm, offset=grasp_offset_m, camera=camera, closure=closure))
    ctx.job.setdefault("grasp_baselines", {})[arm] = state
    if ctx.path.startswith("direct"):
        ctx.session.__dict__.setdefault("_direct_grasps", {})[arm] = state
    after = _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm,
                             tolerance_m, grasp_offset_m, save)
    if not fresh(initial, after):
        after["gaps"].append("missing_new_frame")
    if after["gaps"]:
        return dict(after, candidate=False, receipt=receipt)
    # The raw closure record alone (including an empty close) is not a
    # candidate. Only E may mark it after the same target was reobserved.
    state["candidate"] = True
    state["grasp_rotation"] = pose(after["T_base_tcp"])[:3, :3].tolist()
    bind_instance(ctx, target, after, arm)
    return dict(_evidence(ctx, arm, target, after, candidate=True, held=None), receipt=receipt)


def probe_lift(ctx, target, lift_m, tolerance_m, width_m=None, arm=None, camera=None,
               contact_effort_nm=None, grasp_offset_m=None, speed_percent=None, save=False):
    """Trial lift along base +Z after a successful probe_grasp on this arm and target.
    Require fresh width/effort and visual co-motion across the lift.
    Omit width_m and contact_effort_nm to reuse trial grasp settings.
    """
    arm = _worker(ctx, arm)
    state = _grasp(ctx, arm, target)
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
    def sample(save_frame=False):
        return _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm,
                                tolerance_m, grasp_offset_m, save_frame)
    before = stages.before("before_lift", "lift", sample)
    if before["gaps"]:
        return dict(before, held=None)
    if not state.get("candidate"):
        return dict(before, gaps=["missing_grasp_baseline"], held=None)
    goal = pose(before["T_base_tcp"])
    goal[2, 3] += lift_m
    receipt = stages.write("lift", "move_l", arm=arm, T_base_tcp=goal.tolist(),
                           **options(speed_percent=speed_percent))
    after = sample(save)
    gaps = _track(before, after, tolerance_m)
    if not gaps:
        rise = after["point_base_m"][2] - before["point_base_m"][2]
        if rise <= tolerance_m or abs(rise - lift_m) > tolerance_m:
            gaps.append("lift_not_observed")
    if gaps:
        _invalidate(ctx, arm, state)
        return dict(after, gaps=gaps, held=None, receipt=receipt)
    if state:
        state["lift"] = compact(after)
    return dict(_evidence(ctx, arm, target, after, held=True, lift_m=rise,
                          previous_frame_id=before["frame_id"]), receipt=receipt)


def check_holding(ctx, target=None, tolerance_m=None, arm=None, camera=None, width_m=None,
                  contact_effort_nm=None, grasp_offset_m=None, save=False):
    """Read live width, measured torque and target position. Reuse a matching trial grasp.
    Report held after an observed lift and fresh follow-up or target-aware device feedback.
    Never command a motion.
    """
    arm = _worker(ctx, arm)
    state = _grasp(ctx, arm, target)
    if target is None:
        target = state.get("target")
    if tolerance_m is None:
        tolerance_m = state.get("tolerance_m")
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
    current = _observe_contact(ctx, target, arm, camera or state.get("camera"), width_m, threshold,
                               tolerance_m, grasp_offset_m, save)
    lifted = state.get("lift")
    if lifted and not current["gaps"]:
        current["gaps"] = _track(lifted, current, tolerance_m)
        if current["gaps"]:
            _invalidate(ctx, arm, state)
    if current["gaps"]:
        empty = _empty(current, threshold) or current["gaps"] == ["not_held"]
        return dict(current, held=False if empty else None, candidate=False,
                    holding_state="empty" if empty else "unknown")
    source = _holding_source(ctx, arm, target, current)
    return _evidence(ctx, arm, target, current, candidate=True, held=True if source else None,
                     holding_source=source, holding_state="held" if source else "candidate")


def _pick_attempt(ctx, target, open_width_m, width_m, approach_m, lift_m, tolerance_m,
                  arm, camera, speed_percent, effort_nm, contact_effort_nm, grasp_offset_m,
                  rotation, nearby, save_keyframes):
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
        "trial", "probe_grasp", **args, effort_nm=effort_nm, save="grasp" in save_keyframes))
    if candidate["gaps"]:
        return candidate
    held = stages.call("lift", "probe_lift", **args, lift_m=lift_m, **speed,
                       save="test_lift" in save_keyframes)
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
                retry_candidates=()):
    """Locate, open, approach from base +Z, remeasure, close, trial lift and verify co-motion.
    target is an RGB selector, text or $seg.instance_ref. grasp_offset_m maps observed point to TCP in base axes.
    Optional 3x3 rotation. Only confirmed empty grips may use retry_candidates with new
    grasp_offset_m or rotation. Omit openings and torque threshold for device-based inference.
    """
    arm = _worker(ctx, arm)
    stages = Stages(ctx)
    open_width_m = _opening(ctx, arm, target, stages, open_width_m)
    _metric(open_width_m, width_m, approach_m, lift_m, tolerance_m)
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
                               offset, rot, nearby, save_keyframes)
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


def place_object(ctx, target, destination, open_width_m=None, approach_m=None, tolerance_m=None,
                 width_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None,
                 contact_effort_nm=None, grasp_offset_m=None, place_offset_m=(0, 0, 0),
                 nearby=None, save_keyframes=()):
    """Recheck held object, approach, verify co-motion, lower, release and withdraw along base +Z.
    Require a verified lift or fresh independent target-aware device evidence.
    destination is object xyz in arm base, a visual landmark or $seg.instance_ref. Add place_offset_m.
    Verify open fingers and two fresh observations within tolerance_m after withdrawal.
    """
    arm = _worker(ctx, arm)
    stages = Stages(ctx)
    state = _grasp(ctx, arm, target)
    camera = camera or state.get("camera")
    if width_m is None:
        width_m = state.get("width_m", 0.)
    if contact_effort_nm is None:
        contact_effort_nm = state.get("threshold")
    open_width_m = _opening(ctx, arm, target, stages, open_width_m, placing=True)
    _metric(open_width_m, width_m, approach_m, tolerance_m)
    contact_effort_nm = _threshold(ctx, contact_effort_nm)
    if not (open_width_m > width_m and approach_m):
        raise ValueError("Expected open_width_m > width_m and positive approach_m")
    speed = options(speed_percent=speed_percent)
    def held():
        observed = _observe_contact(ctx, target, arm, camera, width_m, contact_effort_nm,
                                    tolerance_m, grasp_offset_m)
        return _require_holding(ctx, arm, target, observed)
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

    def tracked(before):
        m = held()
        return dict(m, gaps=_track(before, m, tolerance_m))
    carried = stages.before("carried", "lower", lambda: tracked(start))
    if carried["gaps"]:
        return carried
    stages.write("lower", "move_l", arm=arm, T_base_tcp=_at(start["T_base_tcp"], p), **speed)

    def in_place():
        m = tracked(carried)
        if not m["gaps"] and np.linalg.norm(xyz(m["point_base_m"]) - expected) > tolerance_m:
            m["gaps"].append("object_outside_destination")
        return m
    lower = stages.before("before_release", "release", in_place)
    if lower["gaps"]:
        return lower
    receipt = stages.write("release", "set_gripper_width", arm=arm, width_m=open_width_m, **_grip(effort_nm))

    def check_open(measurement):
        f = ctx.call("get_gripper_feedback", arm=arm)
        actual = f.get("width_m")
        monitor = policy_for(ctx.cell, ctx.job["task"])
        width_tol = monitor.get("width_tol_m", tolerance_m)
        ok = (not f.get("faults") and f.get("enabled") is not False and f.get("held") is not True
              and actual is not None and np.isfinite(actual) and abs(actual - open_width_m) <= width_tol)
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
    bind_instance(ctx, target, lower, None)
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
                   rotation=None, nearby=None, save_keyframes=(), retry_candidates=()):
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
                         lift_m=lift_m, rotation=rotation, retry_candidates=retry_candidates))
    if picked["gaps"] or picked.get("held") is not True:
        return picked
    args["grasp_offset_m"] = picked["grasp_offset_m"]
    args["open_width_m"] = picked["open_width_m"]
    placed = stages.call("place", "place_object", **args, destination=destination, place_offset_m=place_offset_m)
    return dict(placed, picked_frame_id=picked["frame_id"], correction_m=picked["correction_m"],
                candidate_index=picked["candidate_index"])


def align_objects(ctx, target, destination, tolerance_m, arm=None, camera=None, axes="xy",
                  offset_m=(0, 0, 0), speed_percent=None, attempts=2, save=False, *,
                  target_markers=(), destination_markers=(), R_base_goal=None,
                  rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None,
                  min_baseline_m=None):
    """Align a verified held object or a configured rigid marker to a landmark or base xyz.
    Use an RGB selector, text or $seg.instance_ref. Recheck attachment and alignment after every step.
    Optional target_markers: one additional visual selector for yaw or two for 3D (+X, XY plane).
    Supply matching destination_markers or a 3x3 R_base_goal and rotation_tolerance_rad,
    max_rotation_rad and max_translation_m. Keep directed landmarks visible and distinct.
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
    camera = camera or baseline.get("camera")
    mask = np.array([axis in axes for axis in "xyz"])
    stages = Stages(ctx)

    def sample():
        frame = ctx.call("capture_keyframe", arm=arm, camera=camera, save=save)
        src = measure(ctx, frame, target)
        if src["gaps"]:
            return src
        if not rigid:
            if not station.get("gripper"):
                return dict(src, gaps=["missing_confirmed_holding"])
            if src.get("point_base_m") is None:
                return dict(src, gaps=["missing_base_transform"])
            if frame.get("pose_source") == "stationary_bracket":
                src["before_capture_s"] = frame["poses"][arm].get("sdk_timestamp")
            observed = _observe_contact(ctx, target, arm, camera, baseline.get("width_m", 0.),
                                        _threshold(ctx, baseline.get("threshold")),
                                        baseline.get("tolerance_m", tolerance_m), None, observation=src)
            src = _require_holding(ctx, arm, target, observed)
            if src["gaps"]:
                return src
        bind_instance(ctx, target, src, arm)

        def landmark(item):
            return (measure(ctx, frame, item) if isinstance(item, (dict, str))
                    else dict(point_base_m=xyz(item).tolist(), gaps=[]))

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
                    min_baseline_m=None):
    """One align_objects step, then remeasure. Set max_translation_m for a bounded probe.
    Rotation requires target_markers, a direction reference, angular tolerance and both step limits.
    """
    return align_objects(ctx, target, destination, tolerance_m, arm=arm, camera=camera, axes=axes,
                         offset_m=offset_m, speed_percent=speed_percent, attempts=1, save=save,
                         target_markers=target_markers, destination_markers=destination_markers,
                         R_base_goal=R_base_goal, rotation_tolerance_rad=rotation_tolerance_rad,
                         max_rotation_rad=max_rotation_rad, max_translation_m=max_translation_m,
                         min_baseline_m=min_baseline_m)


def register(catalog):
    catalog.register("placement_pose")(placement_pose)

    def add(fn, *deps, observation=False):
        catalog.register(fn.__name__, context=True, kind="skill", dependencies=deps,
                         observation=observation)(fn)
    add(capture_keyframe, "capture", observation=True)
    add(find_object, "capture_keyframe", "segment", observation=True)
    add(probe_view, "adjust_view", "find_object")
    add(activate_observe, "probe_view")
    add(probe_grasp, "find_object", "set_gripper_width", "get_gripper_feedback")
    add(probe_lift, "find_object", "get_gripper_feedback", "move_l")
    add(check_holding, "find_object", "get_gripper_feedback", observation=True)
    add(probe_alignment, "capture_keyframe", "segment", "move_l")
    add(align_objects, "probe_alignment")
    add(pick_object, "probe_grasp", "probe_lift")
    add(place_object, "find_object", "set_gripper_width", "get_gripper_feedback", "move_l")
    add(pick_and_place, "pick_object", "place_object")
