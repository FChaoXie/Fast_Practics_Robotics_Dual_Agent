"""Read-only journal checks for previously dispatched trial closes and lifts."""
from __future__ import annotations

import json
import math

from harness.runtime.journal import compact, same_action_value


# Visual rechecks never repair a concurrent loss of contact or gripper fault.
VISUAL_GAPS = frozenset({"object_not_at_gripper", "target_not_found", "missing_sensor_point", "missing_depth",
                         "missing_3d_point", "instance_relocalization_required"})
LIFT_GAPS = VISUAL_GAPS | {"object_did_not_follow", "lift_not_observed", "missing_new_frame"}
# An inconclusive contact reading revokes the proof. It may only be
# remeasured against a completed trial, never accepted as positive contact.
PRE_LIFT_RECHECK_GAPS = VISUAL_GAPS | {"ambiguous_grasp", "below_review_effort"}
LIFT_RECHECK_GAPS = LIFT_GAPS | PRE_LIFT_RECHECK_GAPS
LIFT_REVIEW_LIMITS = ("co_motion_tolerance_m", "rise_tolerance_m", "minimum_rise_m")
REVIEW_FIELDS = (*LIFT_REVIEW_LIMITS, "width_tol_m", "contact_effort_nm")


def validate_lift_limits(values):
    """Limit edits to interpreting fresh measurements, never action arguments."""
    if not isinstance(values, dict) or not values or values.keys() - set(REVIEW_FIELDS):
        raise ValueError("A completed lift accepts only " + ", ".join(REVIEW_FIELDS) +
                         " for fresh observations. The recorded action is unchanged.")
    for key, value in values.items():
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Expected a finite, nonnegative {key}.")
        if key == "contact_effort_nm" and value <= 0:
            raise ValueError("Expected a positive measured contact_effort_nm in Nm.")


def _closure_edits(trial):
    edit = trial.get("width_review")
    if edit is None:
        return {}
    if not isinstance(edit, dict) or not trial.get("action_id") or edit.get("close_id") != trial["action_id"]:
        raise ValueError("The contact settings do not match this closure.")
    if "contact_effort_nm" in edit and edit.get("operator_confirmed") is not True:
        raise ValueError("Contact review requires operator confirmation.")
    values = {k: edit[k] for k in ("width_tol_m", "contact_effort_nm") if k in edit}
    validate_lift_limits(values)
    return values


def closure_width(trial, policy):
    """An approved contact boundary belongs to one measured closure."""
    default = trial.get("width_tol_m", policy.get("width_tol_m", 0.))
    return _closure_edits(trial).get("width_tol_m", default)


def closure_effort(trial):
    """Return an approved measurement criterion only, never a gripper command."""
    return _closure_edits(trial).get("contact_effort_nm")


def validated_review_criteria(stage, action_id):
    """Return only overrides bound to this completed lift, never its historical settings."""
    if "review_criteria" not in stage:
        return {}
    saved = stage["review_criteria"]
    if not isinstance(saved, dict) or not action_id or saved.get("action_id") != action_id:
        raise ValueError("The stored review settings do not match the completed lift.")
    limits = {key: value for key, value in saved.items() if key not in ("action_id", "operator_confirmed")}
    validate_lift_limits(limits)
    return limits


def review_limits(stage, action_id, policy, trial=None, *, criteria=None):
    """Resolve historical and active measurement criteria for one lift.

    The station's closing tolerance still governs controller receipts. The
    width override here is only an interpretation of new contact readings.
    A numeric effort limit supplements the original adaptive load test.
    """
    saved = validated_review_criteria(stage, action_id)
    if criteria is None:
        criteria = stage.get("lift_criteria") or {}
    trial = trial or {}
    original = {key: criteria.get(key) for key in LIFT_REVIEW_LIMITS}
    # Preserve the actual detection boundary of trials recorded before the
    # minimum observable displacement had its own parameter.
    if original["minimum_rise_m"] is None:
        original["minimum_rise_m"] = original["rise_tolerance_m"]
    if ("minimum_rise_m" in saved and "lift_m" in criteria
            and saved["minimum_rise_m"] >= criteria["lift_m"]):
        raise ValueError("minimum_rise_m must be smaller than the commanded lift.")
    original["width_tol_m"] = criteria.get("width_tol_m", trial.get("width_tol_m", policy.get("width_tol_m", 0.)))
    validate_lift_limits(original)
    report = {key: dict(original_m=value, effective_m=saved.get(key, value))
              for key, value in original.items()}
    effort = criteria.get("contact_effort_nm")
    prior = trial.get("threshold")
    station = policy.get("contact_effort_nm")
    for value in (effort, prior, station):
        if value is not None:
            validate_lift_limits({"contact_effort_nm": value})
    baseline = max(effort or 0., prior or 0.) or None
    minimum = max(baseline or 0., station or 0.) or None
    approved = stage.get("review_criteria", {}).get("operator_confirmed") is True
    previous = closure_effort(trial)
    effective = saved.get("contact_effort_nm", previous if previous is not None else minimum)
    if (minimum is not None and effective < minimum and not approved
            and ("contact_effort_nm" in saved or previous is None)):
        raise ValueError(f"Requested contact_effort_nm={effective:g} must be at least {minimum:g} Nm.")
    report["contact_effort_nm"] = dict(original_nm=baseline, effective_nm=effective)
    return report


def advancing_exposures(first, second):
    """Require a comparable device counter or clock for each physical RGB-D stream."""
    for stream in ("color", "depth"):
        comparable = False
        for suffix in ("device_frame_id", "device_time_s"):
            key = f"{stream}_{suffix}"
            a, b = first.get(key), second.get(key)
            if a is None or b is None:
                continue
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (a, b)) or b <= a:
                return False
            comparable = True
        if not comparable:
            return False
    return True


def original_close(ctx, arm, state):
    """Return the original receipt only while this arm has had no intervening write."""
    log, cell = ctx.session.log, ctx.cell
    row = log.db.execute(
        "SELECT id, job, path, state, intent, details FROM actions WHERE cell=? AND state!='NOT_SENT' "
        "AND json_extract(intent,'$.device')=? ORDER BY rowid DESC LIMIT 1", (cell.id, arm)).fetchone()
    return _close_receipt(ctx, state, row)


def _close_receipt(ctx, state, row):
    log, cell = ctx.session.log, ctx.cell
    if (not row or row["id"] != state["action_id"] or row["state"] != "COMPLETED"
            or (not ctx.path.startswith("direct") and row["job"] != ctx.job["id"])
            or log.motion_lock(cell.id) or log.outstanding(cell.id)):
        return None
    intent = json.loads(row["intent"])
    if (intent.get("operation") != "set_gripper_width" or intent.get("calibration") != cell.revision
            or intent.get("args", {}).get("width_m") != state["width_m"]):
        return None
    if cell.inventory.platform == "piper":
        receipt = json.loads(row["details"])
        fb = receipt.get("feedback", {})
        closure = fb.get("closure")
        if (fb.get("stable") is not True or fb.get("gaps") or closure not in ("load_detected", "target_reached")
                or state.get("closure") not in (None, closure)):
            return None
        if state.get("threshold") is None:
            if (not state.get("before") or receipt.get("gripper_before") != state["before"]
                    or closure == "load_detected" and fb.get("load_source") != "change_from_baseline"):
                return None
        if closure == "target_reached" and not residual_load(state, fb):
            return None
    return row


def residual_load(state, feedback, threshold=None):
    """A narrow opening may fall in the controller's target window.

    Require a positive residual and measured load on that very reading. A
    fully closed jaw, an empty receipt or a later reopening cannot qualify.
    """
    width, effort = feedback.get("width_m"), feedback.get("effort_nm")
    if (not all(type(x) in (float, int) and math.isfinite(x) for x in (width, effort))
            or width <= state["width_m"] or feedback.get("held") is False
            or feedback.get("faults") or feedback.get("enabled") is False):
        return False
    if threshold is None:
        threshold = closure_effort(state)
    if threshold is None:
        threshold = state.get("threshold")
    if threshold is not None and abs(effort) < threshold:
        return False
    if state.get("threshold") is not None:
        return True
    before = state.get("before") or {}
    reference = before.get("effort_nm")
    return (type(reference) in (int, float) and math.isfinite(reference)
            and width < before.get("width_m", 0.) and abs(effort) > abs(reference))


def pending_close(session, job):
    """Resolve an unresolved pre-lift closure for this cursor, including nested trials."""
    from harness.runtime.execution import Invocation
    from harness.resilience.failure_context import path_of

    cursor = path_of(job)
    observation = job.get("failure", {}).get("observation") or {}
    if not isinstance(observation, dict):
        return None
    candidates = []
    for arm, state in job.get("grasp_baselines", {}).items():
        if (state.get("recheck") != "pending" or state.get("invalid_gaps") or state.get("lift_path")
                or state.get("calibration") != session.cell.revision or not state.get("action_id")):
            continue
        row = original_close(Invocation(session, job, cursor), arm, state)
        if not row or not row["path"].endswith(".close.1"):
            continue
        path = row["path"].removesuffix(".close.1")
        stage = job.get("manipulation", {}).get(path, {})
        if (stage.get("close", {}).get("action_id") != row["id"]
                or stage.get("before_close", {}).get("target") != state["target"]):
            continue
        related = (observation.get("arm") == arm and observation.get("target") == state["target"]
                   and observation.get("last_action_id") == row["id"])
        if path == cursor or path.startswith(cursor + ".") or related:
            candidates.append(dict(path=path, arm=arm, target=state["target"], action_id=row["id"],
                                   close_id=row["id"], calibration=session.cell.revision, phase="close"))
    return candidates[0] if len(candidates) == 1 else None


def lift_receipt_id(db, job_id, path):
    """Identify a completed trial for the reply UI. Revalidation checks the full intent."""
    row = db.execute(
        "SELECT id FROM actions WHERE job=? AND path=? AND state='COMPLETED' "
        "AND json_extract(intent,'$.operation')='move_l'", (job_id, path + ".lift.1")).fetchone()
    return row[0] if row else None


def has_lift_receipt(db, job_id, path):
    return lift_receipt_id(db, job_id, path) is not None


def completed_lift(ctx, arm, state, path, stage):
    """Validate the consecutive close and lift against the cell journal, across all jobs."""
    log, cell = ctx.session.log, ctx.cell
    rows = log.db.execute(
        "SELECT id,job,path,state,intent,details FROM actions WHERE cell=? AND state!='NOT_SENT' "
        "AND json_extract(intent,'$.device')=? ORDER BY rowid DESC LIMIT 2", (cell.id, arm)).fetchall()
    if len(rows) != 2 or not _close_receipt(ctx, state, rows[1]):
        return None
    row = rows[0]
    receipt = compact(log._receipt(row))
    intent = json.loads(row["intent"])
    expected = dict(tool="move_l", calibration=cell.revision, args=dict(intent.get("args", {}), arm=arm))
    # Stages records the caller's request before Invocation.submit supplies
    # the arm's default speed. Compare the complete effective intent.
    stored = stage.get("lift_intent", {})
    if "speed_percent" not in stored.get("args", {}):
        criteria = stage.get("lift_criteria", {})
        speed = (criteria["default_speed_percent"] if "default_speed_percent" in criteria
                 else cell.inventory.devices[arm].get("speed_percent"))
        if speed is not None:
            stored = dict(stored, args=dict(stored.get("args", {}), speed_percent=speed))
    if (row["job"] != ctx.job["id"] or row["path"] != path + ".lift.1"
            or row["state"] != "COMPLETED" or intent.get("operation") != "move_l"
            or intent.get("calibration") != cell.revision
            or not same_action_value(stored, expected)
            or not same_action_value(stage.get("lift", receipt), receipt)):
        return None
    if cell.inventory.platform == "piper":
        feedback = receipt["details"].get("feedback", {})
        if feedback.get("stable") is not True or feedback.get("gaps") or not feedback.get("controller_reached"):
            return None
    return receipt


def _lift_history(ctx, path, receipt):
    return ctx.session.log.db.execute(
        "SELECT event FROM events WHERE job=? AND seq >= "
        "(SELECT min(seq) FROM events WHERE job=? AND json_extract(event,'$.kind')='tool' "
        "AND json_extract(event,'$.name')='probe_lift' AND json_extract(event,'$.path')=? "
        "AND json_extract(event,'$.output.receipt.action_id')=?) "
        "AND json_extract(event,'$.kind')='tool' AND json_extract(event,'$.name') IN "
        "('probe_grasp','probe_lift','check_holding','get_gripper_feedback') ORDER BY seq",
        (ctx.job["id"], ctx.job["id"], path, receipt["action_id"]))


def legacy_ambiguous_lift(ctx, arm, state, path, receipt, stage, contact_gap):
    """Recognize the old invalidation bug only from a matching recorded exposure.

    The old executor could report missing_grasp_baseline on re-entry without
    recording a second frame. The original ambiguous reading is not evidence
    of holding. Keep it as the freshness boundary for two new observations.
    """
    sample = stage.get("last_lift_sample") or {}
    if (state.get("lift_path") != path or not sample.get("frame_id")
            or not sample.get("sdk_timestamp") or "invalid_gaps" in state):
        return False
    matched = False
    for (raw,) in _lift_history(ctx, path, receipt):
        event = json.loads(raw)
        result = event.get("output") or {}
        if result.get("arm", event.get("args", {}).get("arm")) != arm:
            continue
        if event.get("error"):
            return False
        if event["name"] == "get_gripper_feedback":
            if contact_gap(result) not in (None, "ambiguous_grasp"):
                return False
            continue
        gaps = set(result.get("gaps", ()))
        if (event["name"] != "probe_lift" or event.get("path") != path
                or result.get("held") is not None or not gaps
                or result.get("receipt", {}).get("action_id") != receipt["action_id"]):
            return False
        if (matched and gaps == {"missing_grasp_baseline"} and not result.get("frame_id")
                and "feedback" not in result and event.get("args", {}).get("target") == state["target"]):
            continue
        feedback = result.get("feedback", {})
        if (not gaps <= LIFT_RECHECK_GAPS or result.get("target") != state["target"]
                or result.get("last_action_id") != receipt["action_id"]
                or result.get("calibration_version") != state["calibration"]
                or result.get("camera") != stage["before_lift"]["camera"]
                or contact_gap(feedback) != ("ambiguous_grasp" if "ambiguous_grasp" in gaps else None)):
            return False
        matched = ("ambiguous_grasp" in gaps
                   and all(result.get(k) == v for k, v in sample.items() if k != "sdk_timestamp")
                   and feedback.get("sdk_timestamp") == sample["sdk_timestamp"])
    return matched


def legacy_lift(ctx, arm, state, path, receipt, contact_gap):
    """An old 'invalid' flag alone cannot distinguish visual rejection from loss of load."""
    stream = _lift_history(ctx, path, receipt)
    first = next(stream, None)
    if not first:
        return None
    event = json.loads(first[0])
    output = event.get("output") or {}
    gaps = set(output.get("gaps", ()))
    if (event.get("error") or not gaps or not gaps <= LIFT_GAPS or output.get("held") is not None
            or output.get("last_action_id") != receipt["action_id"] or output.get("arm") != arm
            or output.get("calibration_version") != ctx.cell.revision or output.get("target") != state["target"]
            or contact_gap(output.get("feedback", {}))):
        return None
    for (raw,) in stream:
        later = json.loads(raw)
        result = later.get("output") or {}
        if result.get("arm", later.get("args", {}).get("arm")) != arm:
            continue
        if later.get("error") or (later["name"] == "get_gripper_feedback" and contact_gap(result)):
            return None
        if (later["name"] != "get_gripper_feedback" and
                (result.get("held") is not None or result.get("target") != state["target"] or
                 not set(result.get("gaps", ())) <= LIFT_GAPS | {"missing_grasp_baseline"})):
            return None
    return event


def legacy_visual_loss(ctx, arm, state, contact_gap):
    """Old checkpoints did not distinguish a bad frame from a lost object.

    Require the original skill result and a documented visual-only rejection.
    A check_holding candidate or a raw grip receipt alone is not a trial grasp.
    Never count old observations toward the two new samples.
    """
    if ctx.path.startswith("direct") or not state.get("grasp_rotation") or state.get("lift"):
        return False
    row = original_close(ctx, arm, state)
    if not row:
        return False
    path, sep, _ = row["path"].rpartition(".close.")
    stage = ctx.job.get("manipulation", {}).get(path, {})
    close = stage.get("close_intent", {})
    if (not sep or stage.get("close", {}).get("action_id") != row["id"]
            or close.get("tool") != "set_gripper_width"
            or close.get("args", {}).get("arm") != arm
            or close.get("args", {}).get("width_m") != state["width_m"]
            or stage.get("before_close", {}).get("target") != state["target"]):
        return False

    # Scope the scan to this job and the successful close, not other jobs or
    # earlier attempts. Validate the actual event fields, not model messages.
    stream = ctx.session.log.db.execute(
        "SELECT event FROM events WHERE job=? AND seq >= "
        "(SELECT max(seq) FROM events WHERE job=? AND json_extract(event,'$.kind')='tool' "
        "AND json_extract(event,'$.name')='probe_grasp' AND json_extract(event,'$.path')=? "
        "AND json_extract(event,'$.output.receipt.action_id')=?) "
        "AND json_extract(event,'$.kind')='tool' AND json_extract(event,'$.name') IN "
        "('probe_grasp','probe_lift','check_holding','get_gripper_feedback') ORDER BY seq",
        (row["job"], row["job"], path, row["id"]))
    trial = next(stream, None)
    if trial is None:
        return False
    result = json.loads(trial[0]).get("output") or {}
    if (result.get("candidate") is not True or result.get("arm") != arm
            or result.get("target") != state["target"] or result.get("action_id") != row["id"]
            or result.get("calibration_version") != ctx.cell.revision or result.get("gaps") != []):
        return False
    rejected = False
    for (raw,) in stream:
        event = json.loads(raw)
        output = event.get("output") or {}
        if output.get("arm", event.get("args", {}).get("arm")) != arm:
            continue
        if event["name"] == "get_gripper_feedback":
            if contact_gap(output):
                return False
            continue
        if (event.get("error") or output.get("held") is not None
                or output.get("target") != state["target"] or event["name"] == "probe_grasp"):
            return False
        gaps = set(output.get("gaps", []))
        if gaps and gaps <= VISUAL_GAPS:
            rejected = True
        elif gaps and not (rejected and gaps == {"missing_grasp_baseline"}):
            return False
    return rejected
