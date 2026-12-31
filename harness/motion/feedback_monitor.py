"""Read-only PiPER observations. Only a new, complete settled window can confirm a write."""
from __future__ import annotations

import math
from numbers import Real
import time

import numpy as np
from scipy.spatial.transform import Rotation

from harness.motion.kinematics import _joints, _transform


_STATUS = "get_arm_status"
_DRIVES = "get_arm_drives"
_SPEED = "get_joint_velocities"
_POSE = "get_end_pose"
_JOINTS = "get_joints"
_JAW = "get_gripper_feedback"
_CHANNELS = {
    "enable_arm": (_STATUS, _DRIVES),
    "move_j": (_STATUS, _DRIVES, _SPEED, _JOINTS),
    "move_l": (_STATUS, _DRIVES, _SPEED, _POSE),
    "set_gripper_width": (_STATUS, _JAW),
    "stationary": (_STATUS, _SPEED, _JOINTS, _POSE),
    "peer": (_STATUS, _DRIVES, _JOINTS, _SPEED),
    "controller": (_STATUS, _DRIVES, _JOINTS, _SPEED),
}
_PACKETS = {_JOINTS: 3, _SPEED: 6, _DRIVES: 6, _POSE: 3}


def _settings(cell, policy):
    return cell.config.get("feedback_monitor", {}) if policy is None else policy


def _read(cell, key, streams):
    return cell.backend.call(key, "get_feedback", streams=streams)


def _packet_times(sample, channels):
    """Freeze packet times even when the driver refreshes its cache in place."""
    return {name: list(row.get("packet_timestamps", [row.get("sdk_timestamp")]) or ())
            for name, row in sample.items() if name in channels}


def _times(sample, channels):
    times = []
    for name in channels:
        row = sample.get(name, {})
        stamps = row.get("packet_timestamps", [row.get("sdk_timestamp")])
        if (not stamps or ("packet_timestamps" in row and len(stamps) != _PACKETS.get(name, 1))
                or any(not isinstance(t, Real) or not math.isfinite(t) or t <= 0 for t in stamps)):
            raise LookupError(f"incomplete_feedback:{name}")
        times.extend(stamps)
    return np.asarray(times)


def controller_blockers(status, enabled):
    """Controller prerequisites shared by the status reader and active-arm dispatch."""
    code = status.get("motion_status")
    blockers = []
    if code not in (0, 1):
        blockers.append("incomplete_feedback:motion_status")
    elif code == 1:
        blockers.append("controller_not_reached")
    if len(enabled) != 6 or not all(enabled):
        blockers.append("drives_not_enabled")
    if status.get("ctrl_mode") != 1:
        blockers.append("not_in_can_control")
    return blockers


def check_arm_status(cell, arm=None, *, policy=None, wait_for_reached=False, interrupted=None):
    """Read one fresh status, or explicitly wait for a settled arrival without sending commands."""
    if not isinstance(wait_for_reached, bool):
        raise ValueError("wait_for_reached must be a boolean")
    key = cell.inventory.choose("arm", arm)
    if key not in cell.inventory.candidates("arm"):
        raise LookupError(f"Not an arm: {key}")
    if cell.inventory.platform in ("sim", "mujoco"):
        q = np.asarray(cell.backend.call(key, _JOINTS)["q_rad"], dtype=float)
        valid = q.shape == (cell.inventory.devices[key]["dof"],) and bool(np.isfinite(q).all())
        gaps = [] if valid else ["invalid_simulated_joint_state"]
        if wait_for_reached:
            gaps.append("controller_feedback_unavailable")
        return dict(arm=key, online=valid, enabled=None, faults=None, source="simulated_joints",
                    controller_reached=None, stationary=None, dispatch_ready=False if gaps else None,
                    gaps=gaps)
    settings = _settings(cell, policy)
    if wait_for_reached:
        # An observation may tighten the station limits, never relax them for recovery.
        settings = dict(settings)
        station = cell.config.get("feedback_monitor", {})
        for name in ("max_age_s", "max_speed_rad_s", "joint_tol_rad"):
            if name in station and name in settings:
                settings[name] = min(settings[name], station[name])
        for name in ("stable_samples", "stable_s"):
            if name in station:
                settings[name] = max(settings.get(name, 0), station[name])
        started = time.monotonic()
        try:
            report = _observe(cell, key, "controller", {}, time.time(), settings, interrupted)
        except OSError as exc:
            report = dict(online=False, stable=False, gaps=[f"{type(exc).__name__}: {exc}"])
        except Exception as exc:
            report = dict(stable=False, gaps=[f"{type(exc).__name__}: {exc}"])
        for field in ("online", "controller_reached", "stationary"):
            report.setdefault(field, None)
        return dict(report, arm=key, phase="controller_wait", waited_s=time.monotonic()-started,
                    dispatch_ready=report["stable"], readiness_scope="controller_only")
    for name in ("timeout_s", "max_age_s", "poll_s"):
        value = settings.get(name, 0.)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Expected valid observation timing: {name}")
    deadline = time.monotonic() + settings.get("timeout_s", 0.)
    while True:
        # Do not inherit a previous packet's arrival flag when this read is missing or unknown.
        details = dict(arm=key, online=None, enabled=None, faults=None, stationary=None,
                       controller_reached=None, dispatch_ready=None, phase="status")
        try:
            rows = _read(cell, key, (_STATUS, _DRIVES))
            status, drives = rows[_STATUS], rows[_DRIVES]
            details.update(status, enabled=drives["enabled"], faults=status["faults"]+drives["faults"])
            stamps = _times(rows, (_STATUS, _DRIVES))
            details["packet_times_s"] = _packet_times(rows, (_STATUS, _DRIVES))
            age = time.time() - stamps
            details.update(age_s=float(max(age)), skew_s=float(max(stamps) - min(stamps)))
            if "max_age_s" not in settings:
                return dict(details, gaps=["feedback_age_not_configured"])
            if min(age) >= 0 and max(age) <= settings["max_age_s"]:
                code = status.get("motion_status")
                details["controller_reached"] = code == 0 if code in (0, 1) else None
                blockers = [*details["faults"], *controller_blockers(status, details["enabled"])]
                if blockers:
                    details["dispatch_ready"] = False
                return dict(details, online=True, gaps=list(details["faults"]), dispatch_blockers=blockers)
            reason = "stale_feedback"
        except LookupError as exc:
            reason = str(exc)
        except Exception as exc:
            return dict(details, online=False, gaps=[f"{type(exc).__name__}: {exc}"])
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # One immediate, incomplete read cannot establish that an arm is offline.
            return dict(details, online=False if settings.get("timeout_s") else None, gaps=[reason])
        time.sleep(min(settings.get("poll_s", 0.), remaining))


def _validate(settings, operation):
    keys = ["timeout_s", "poll_s", "max_age_s", "stable_samples"]
    if _SPEED in _CHANNELS[operation]:
        keys.append("max_speed_rad_s")
    keys.extend({"move_j": ["joint_tol_rad"], "stationary": ["joint_tol_rad"], "peer": ["joint_tol_rad"],
                 "controller": ["joint_tol_rad"],
                 "move_l": ["position_tol_m", "rotation_tol_rad"],
                 "set_gripper_width": ["width_tol_m"]}.get(operation, []))
    if "stable_s" in settings:
        keys.append("stable_s")
    if operation == "set_gripper_width" and "contact_effort_nm" in settings:
        keys.append("contact_effort_nm")
    for key in keys:
        value = settings.get(key)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or invalid feedback setting: {key}")
        if key in ("max_age_s", "timeout_s", "poll_s", "contact_effort_nm") and value <= 0:
            raise ValueError(f"Expected positive feedback setting: {key}")
    if not isinstance(settings["stable_samples"], int) or settings["stable_samples"] < 1:
        raise ValueError("stable_samples must be a positive integer")


def loaded_after_closing(before, current, width_m, width_tol_m):
    """Compare two measured gripper states. Callers verify timestamps and stability.

    A change of load alone cannot identify the object or prove it is held.
    """
    for reading in (before, current):
        if (not isinstance(reading, dict) or reading.get("enabled") is not True
                or reading.get("faults") != []):
            return False
        for field in ("width_m", "effort_nm"):
            value = reading.get(field)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                return False
    return bool(0 <= width_m and 0 <= width_tol_m
                and width_m + width_tol_m < current["width_m"] < before["width_m"] - width_tol_m
                and abs(current["effort_nm"]) > abs(before["effort_nm"]))


def _motion(sample, policy):
    """Controller arrival and measured motion are independent PiPER signals."""
    code = sample[_STATUS].get("motion_status")
    if code not in (0, 1):
        raise LookupError("incomplete_feedback:motion_status")
    try:
        qd = _joints(sample[_SPEED]["qd_rad_s"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LookupError(f"incomplete_feedback:{_SPEED}") from exc
    limit = policy["max_speed_rad_s"]
    return dict(motion_status=code, controller_reached=code == 0, qd_rad_s=qd.tolist(),
                speed_rad_s=float(np.abs(qd).max()), max_speed_rad_s=limit,
                moving_joints=(np.flatnonzero(np.abs(qd) > limit) + 1).tolist())


def _evaluate(sample, op, args, policy, before=None):
    """Return the observed errors, separate from any task-level grasp verdict."""
    status = sample[_STATUS]
    faults = list(status["faults"])
    if "motion_status" not in status:
        raise LookupError("incomplete_feedback:motion_status")
    metrics = dict(motion_status=status["motion_status"], faults=faults)
    if op in ("controller", "dispatch"):
        metrics.update(arm_status=status.get("arm_status"), ctrl_mode=status.get("ctrl_mode"))
    elif op != "peer":
        metrics.update(arm_status=status["arm_status"], ctrl_mode=status["ctrl_mode"])
    gaps = []
    if _DRIVES in sample:
        drives = sample[_DRIVES]
        faults.extend(drives["faults"])
        if op != "peer":
            metrics["enabled"] = drives["enabled"]
            if op == "dispatch":
                gaps.extend(controller_blockers(status, drives["enabled"]))
            elif len(drives["enabled"]) != 6 or not all(drives["enabled"]):
                gaps.append("drives_not_enabled")
    if _SPEED in sample:
        metrics.update(_motion(sample, policy))
        if metrics["moving_joints"]:
            gaps.append("moving")
        if op in ("move_j", "move_l") and not metrics["controller_reached"]:
            gaps.append("controller_not_reached")
    if op in ("stationary", "peer", "controller", "dispatch"):
        try:
            metrics["q_rad"] = _joints(sample[_JOINTS]["q_rad"]).tolist()
        except (KeyError, TypeError, ValueError) as exc:
            raise LookupError(f"incomplete_feedback:{_JOINTS}") from exc
    if op in ("move_j", "move_l", "controller") and status.get("ctrl_mode") != 1:
        gaps.append("not_in_can_control")
    if op == "move_j":
        q = _joints(sample[_JOINTS]["q_rad"])
        error = float(np.max(np.abs(q - _joints(args["q_rad"]))))
        metrics.update(joint_error_rad=error, q_rad=q.tolist())
        if error > policy["joint_tol_rad"]:
            gaps.append("joint_target_not_reached")
    if _POSE in sample:
        metrics["pose"] = sample[_POSE]
        actual = _transform(sample[_POSE]["T_base_tcp"])
        if op == "move_l":
            goal = _transform(args["T_base_tcp"])
            distance = float(np.linalg.norm(actual[:3, 3]-goal[:3, 3]))
            angle = float(Rotation.from_matrix(actual[:3, :3] @ goal[:3, :3].T).magnitude())
            metrics.update(position_error_m=distance, rotation_error_rad=angle)
            if distance > policy["position_tol_m"] or angle > policy["rotation_tol_rad"]:
                gaps.append("tcp_target_not_reached")
    if op == "set_gripper_width":
        jaw = sample[_JAW]
        if jaw.get("faults") is None or jaw.get("enabled") is not True:
            gaps.append("gripper_status_unknown_or_disabled")
        faults.extend(jaw.get("faults") or [])
        width, effort = jaw["width_m"], jaw["effort_nm"]
        if not math.isfinite(width) or not math.isfinite(effort):
            raise ValueError("Invalid gripper feedback")
        metrics.update(width_m=width, effort_nm=effort, enabled=jaw.get("enabled"),
                       sdk_timestamp=jaw.get("sdk_timestamp"))
        error = width - args["width_m"]
        if abs(error) <= policy["width_tol_m"]:
            metrics["closure"] = "target_reached"
        elif (error > 0 and "contact_effort_nm" in policy and
              abs(effort) >= policy["contact_effort_nm"]):
            metrics.update(closure="load_detected", load_source="contact_effort_nm")
        elif "contact_effort_nm" not in policy and loaded_after_closing(
                before, jaw, args["width_m"], policy["width_tol_m"]):
            metrics.update(closure="load_detected", load_source="change_from_baseline",
                           closed_by_m=before["width_m"]-width,
                           load_increase_nm=abs(effort)-abs(before["effort_nm"]))
        else:
            gaps.append("gripper_target_not_reached")
    return metrics, faults + gaps


def _packet_window(data, channels, after, settings, metrics):
    if _JOINTS in channels:
        metrics["packet_times_s"] = _packet_times(data, channels)
        # Retain raw values even when the timestamps below fail validation.
        # Only _evaluate() may use validated readings to decide motion.
        for name, field in ((_STATUS, "motion_status"), (_JOINTS, "q_rad"), (_SPEED, "qd_rad_s")):
            if field in data.get(name, {}):
                metrics[field] = data[name][field]
    stamps = _times(data, channels)
    age = time.time() - stamps
    metrics.update(age_s=float(max(age)), first_packet_s=float(min(stamps)),
                   last_packet_s=float(max(stamps)), skew_s=float(np.ptp(stamps)))
    if min(stamps) <= after or min(age) < 0 or max(age) > settings["max_age_s"]:
        raise LookupError("stale_feedback")
    return stamps


def _observe(cell, key, op, args, after, settings, interrupted, before=None):
    _validate(settings, op)
    channels = _CHANNELS[op]
    deadline = time.monotonic() + settings["timeout_s"]
    metrics, gaps = {}, ["no_feedback"]
    previous, first, count = None, None, 0
    observation = op in ("stationary", "peer", "controller")
    reached_count, reached_since, initial_status = 0, None, None
    low_q = high_q = None
    last_motion = None
    min_width = max_width = closure = None
    if before is not None:
        stamp = before.get("sdk_timestamp") if isinstance(before, dict) else None
        if (not isinstance(stamp, Real) or isinstance(stamp, bool) or not math.isfinite(stamp)
                or stamp <= 0 or not 0 <= after-stamp <= settings["max_age_s"]):
            before = None
    while time.monotonic() < deadline:
        if interrupted and interrupted():
            return dict(stable=False, gaps=["interrupted"])
        try:
            metrics = {}
            data = _read(cell, key, channels)
            stamps = _packet_window(data, channels, after, settings, metrics)
            if op == "controller":
                metrics.update(online=True, **{k: data[_STATUS][k] for k in (
                    "sdk_timestamp", "source", "mode_feed", "err_code", "teach_status", "trajectory_num")
                    if k in data[_STATUS]})
            reading, gaps = _evaluate(data, op, args, settings, before)
            metrics.update(reading)
            if "gripper_target_not_reached" in gaps and "contact_effort_nm" not in settings and before is None:
                gaps.append("missing_or_stale_gripper_baseline")
            if metrics["faults"]:
                return dict(metrics, stable=False, gaps=gaps)
            if previous is not None and (stamps < previous).any():
                raise LookupError("feedback_time_reversed")
            fresh = previous is None or (stamps > previous).all()
            if observation:
                q = np.asarray(metrics["q_rad"])
                if not count:
                    low_q = high_q = q
                low_q, high_q = np.minimum(low_q, q), np.maximum(high_q, q)
                delta = high_q - low_q
                changed = (np.flatnonzero(delta > settings["joint_tol_rad"]) + 1).tolist()
                metrics.update(delta_rad=delta.tolist(),
                               joint_tol_rad=settings["joint_tol_rad"], changed_joints=changed,
                               window_start_s=first if count else float(max(stamps)))
                if changed:
                    gaps.append("joint_position_changed")
                if op == "controller":
                    # Drive/mode readiness and physical standstill are separate observations.
                    controls = [g for g in gaps if g in ("drives_not_enabled", "not_in_can_control")]
                    gaps = [g for g in gaps if g not in controls]
                    if initial_status is None:
                        initial_status = metrics["motion_status"]
                    metrics["initial_motion_status"] = initial_status
                    if controls or gaps or not metrics["controller_reached"]:
                        reached_count, reached_since = 0, None
                    elif fresh:
                        if not reached_count:
                            reached_since = float(max(stamps))
                        reached_count += 1
                    metrics["reached_samples"] = reached_count
                    if changed or metrics["moving_joints"]:
                        metrics["stationary"] = False
                    elif not fresh and count >= settings["stable_samples"]:
                        # A slower stream may repeat between ticks. Report the last proven
                        # window without counting this poll as another arrival sample.
                        duration = max(0., float(min(previous)) - first)
                        if duration >= settings.get("stable_s", 0.):
                            metrics.update(stationary=True, stable_samples=count, stable_s=duration)
                if gaps:
                    last_motion = dict(metrics, gaps=list(gaps))
                if op == "peer":
                    if gaps:
                        return dict(metrics, stable=False, gaps=gaps)
                    # Preserve the existing single-snapshot path for an arrived
                    # peer. A non-arrived peer needs a full stationary window.
                    if metrics["controller_reached"] and not count:
                        return dict(metrics, stable=True, stable_samples=1, gaps=[])
            if gaps:
                count = 0
            elif fresh:
                if op == "set_gripper_width":
                    width = metrics["width_m"]
                    if count:
                        min_width, max_width = min(min_width, width), max(max_width, width)
                        if closure != metrics["closure"] or max_width-min_width > settings["width_tol_m"]:
                            count = 0
                    if not count:
                        min_width = max_width = width
                        closure = metrics["closure"]
                if not count:
                    first = float(max(stamps))
                previous = stamps
                count += 1
                duration = max(0., float(min(stamps)) - first)
                metrics.update(stable_samples=count, stable_s=duration)
                single_load = metrics.get("load_source") == "change_from_baseline" and count == 1
                if not single_load and count >= settings["stable_samples"] and duration >= settings.get("stable_s", 0.):
                    if observation:
                        metrics["stationary"] = True
                    if op != "controller" or (reached_count >= settings["stable_samples"]
                            and max(0., float(min(stamps)) - reached_since) >= settings.get("stable_s", 0.)):
                        return dict(metrics, stable=True, gaps=[])
            if op == "controller":
                gaps.extend(controls)
                if not metrics["controller_reached"]:
                    gaps.append("controller_not_reached")
            if not gaps:
                gaps = ["stability_window_incomplete" if fresh else "repeated_feedback"]
        except LookupError as exc:
            count, gaps = 0, [str(exc)]
            reached_count, reached_since = 0, None
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(settings["poll_s"], remaining))
    if last_motion and gaps[0] in ("repeated_feedback", "stability_window_incomplete"):
        metrics["last_motion"] = last_motion
        gaps.extend(last_motion["gaps"])
    return dict(metrics, stable=False, gaps=["feedback_timeout", *gaps])


def wait_still(cell, arm, *, policy=None):
    """Read a settled TCP pose for stationary keyframes. No brake, stop, or enable command."""
    key = cell.inventory.choose("arm", arm)
    try:
        return _observe(cell, key, "stationary", {}, time.time(), _settings(cell, policy), None)
    except Exception as exc:
        return dict(stable=False, gaps=[f"{type(exc).__name__}: {exc}"])


def confirm_action(cell, device, operation, args, receipt_details, *, policy=None, interrupted=None):
    """Generate evidence after dispatch. The caller commits it in the durable action log.

    Without a policy, or on stop, timeout or ambiguity, the action stays unresolved.
    Even a confirmed gripper action says nothing about whether an object was picked up.
    """
    settings = _settings(cell, policy)
    if (settings.get("enabled") is not True or receipt_details.get("state") != "IN_FLIGHT"
            or operation not in _CHANNELS or operation in ("stationary", "peer", "controller")):
        return dict(receipt_details)
    try:
        sent = receipt_details["sent_at_s"]
        if not math.isfinite(sent) or sent <= 0:
            raise ValueError("Missing send timestamp")
        if operation == "set_gripper_width" and args.get("contact_effort_nm") is not None:
            # The task declares a measured load criterion separately from the
            # requested torque. It cannot weaken a station criterion.
            load = args["contact_effort_nm"]
            if isinstance(load, bool) or not math.isfinite(load) or load <= 0:
                raise ValueError("Invalid contact_effort_nm")
            settings = dict(settings, contact_effort_nm=max(load, settings.get("contact_effort_nm", load)))
        before = receipt_details.get("gripper_before") if operation == "set_gripper_width" else None
        observation = _observe(cell, device, operation, args, sent, settings, interrupted, before)
    except Exception as exc:
        observation = dict(stable=False, gaps=[f"{type(exc).__name__}: {exc}"])
    observation.update(phase="completion", completion_confirmed=observation["stable"])
    return dict(receipt_details, state="COMPLETED" if observation["stable"] else "IN_FLIGHT",
                feedback=observation, gaps=observation["gaps"])
