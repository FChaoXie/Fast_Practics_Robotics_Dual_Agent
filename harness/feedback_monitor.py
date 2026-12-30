"""Read-only PiPER observations. Only a new, complete settled window can confirm a write."""
from __future__ import annotations

import math
from numbers import Real
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import _joints, _transform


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
    "stationary": (_STATUS, _SPEED, _POSE),
}


def _settings(cell, policy):
    return cell.config.get("feedback_monitor", {}) if policy is None else policy


def _read(cell, key, streams):
    return cell.backend.call(key, "get_feedback", streams=streams)


def _times(sample, channels):
    times = []
    for name in channels:
        row = sample[name]
        stamps = row.get("packet_timestamps", [row.get("sdk_timestamp")])
        if not stamps or any(t is None or not math.isfinite(t) or t <= 0 for t in stamps):
            raise LookupError(f"incomplete_feedback:{name}")
        times.extend(stamps)
    return np.asarray(times)


def check_arm_status(cell, arm=None, *, policy=None):
    """Observe a controller without moving or clearing faults. Missing evidence is explicit."""
    key = cell.inventory.choose("arm", arm)
    if key not in cell.inventory.candidates("arm"):
        raise LookupError(f"Not an arm: {key}")
    if cell.inventory.platform in ("sim", "mujoco"):
        q = np.asarray(cell.backend.call(key, _JOINTS)["q_rad"], dtype=float)
        valid = q.shape == (cell.inventory.devices[key]["dof"],) and bool(np.isfinite(q).all())
        return dict(arm=key, online=valid, enabled=None, faults=None, source="simulated_joints",
                    gaps=[] if valid else ["invalid_simulated_joint_state"])
    settings = _settings(cell, policy)
    for name in ("timeout_s", "max_age_s", "poll_s"):
        value = settings.get(name, 0.)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Expected valid observation timing: {name}")
    deadline = time.monotonic() + settings.get("timeout_s", 0.)
    details = dict(arm=key, online=None, enabled=None, faults=None)
    while True:
        try:
            rows = _read(cell, key, (_STATUS, _DRIVES))
            status, drives = rows[_STATUS], rows[_DRIVES]
            details.update(status, enabled=drives["enabled"], faults=status["faults"]+drives["faults"])
            stamps = _times(rows, (_STATUS, _DRIVES))
            age = time.time() - stamps
            details.update(age_s=float(max(age)), skew_s=float(max(stamps) - min(stamps)))
            if "max_age_s" not in settings:
                return dict(details, gaps=["feedback_age_not_configured"])
            if min(age) >= 0 and max(age) <= settings["max_age_s"]:
                return dict(details, online=True, gaps=list(details["faults"]))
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
    keys.extend({"move_j": ["joint_tol_rad"], "move_l": ["position_tol_m", "rotation_tol_rad"],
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


def _evaluate(sample, op, args, policy, before=None):
    """Return the observed errors, separate from any task-level grasp verdict."""
    status = sample[_STATUS]
    faults = list(status["faults"])
    metrics = dict(arm_status=status["arm_status"], motion_status=status["motion_status"],
                   ctrl_mode=status["ctrl_mode"], faults=faults)
    gaps = []
    if _DRIVES in sample:
        drives = sample[_DRIVES]
        faults.extend(drives["faults"])
        metrics["enabled"] = drives["enabled"]
        if len(drives["enabled"]) != 6 or not all(drives["enabled"]):
            gaps.append("drives_not_enabled")
    if _SPEED in sample:
        speed = float(np.max(np.abs(_joints(sample[_SPEED]["qd_rad_s"]))))
        metrics["speed_rad_s"] = speed
        if status["motion_status"] != 0 or speed > policy["max_speed_rad_s"]:
            gaps.append("moving")
    if op in ("move_j", "move_l") and status["ctrl_mode"] != 1:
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


def _observe(cell, key, op, args, after, settings, interrupted, before=None):
    _validate(settings, op)
    channels = _CHANNELS[op]
    deadline = time.monotonic() + settings["timeout_s"]
    metrics, gaps = {}, ["no_feedback"]
    previous, first, count = None, None, 0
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
            data = _read(cell, key, channels)
            stamps = _times(data, channels)
            age = time.time() - stamps
            if min(stamps) <= after or min(age) < 0 or max(age) > settings["max_age_s"]:
                raise LookupError("stale_feedback")
            metrics, gaps = _evaluate(data, op, args, settings, before)
            if "gripper_target_not_reached" in gaps and "contact_effort_nm" not in settings and before is None:
                gaps.append("missing_or_stale_gripper_baseline")
            metrics.update(age_s=float(max(age)), first_packet_s=float(min(stamps)),
                           last_packet_s=float(max(stamps)))
            if metrics["faults"]:
                return dict(metrics, stable=False, gaps=gaps)
            if previous is not None and (stamps < previous).any():
                raise LookupError("feedback_time_reversed")
            fresh = previous is None or (stamps > previous).all()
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
                    return dict(metrics, stable=True, gaps=[])
            if not gaps:
                gaps = ["stability_window_incomplete" if fresh else "repeated_feedback"]
        except LookupError as exc:
            count, gaps = 0, [str(exc)]
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(settings["poll_s"], remaining))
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
            or operation not in _CHANNELS or operation == "stationary"):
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
    return dict(receipt_details, state="COMPLETED" if observation["stable"] else "IN_FLIGHT",
                feedback=observation, gaps=observation["gaps"])
