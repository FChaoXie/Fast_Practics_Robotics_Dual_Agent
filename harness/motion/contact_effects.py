"""Capability and evidence checks for optional physical contact backends."""
from __future__ import annotations

from numbers import Real
from time import time

import numpy as np

from harness.adapters.mujoco import Mujoco
from harness.adapters.synthetic import Replay, Sim


def providers(inventory, backend, role):
    """Do not bind physical capabilities based on a JSON declaration alone."""
    if role == "simulation":
        if inventory.platform in ("sim", "mujoco") and (backend is None or isinstance(backend, (Sim, Mujoco))):
            return [inventory.platform]
        return []
    arms = inventory.candidates("arm")
    if role == "contact_preview" and inventory.platform == "mujoco":
        return arms if backend is None or isinstance(backend, Mujoco) else []
    if inventory.platform in ("sim", "mujoco", "replay") or isinstance(backend, (Mujoco, Replay)):
        return []
    if not callable(getattr(backend, "call", None)):
        return []
    if role == "contact_preview":
        return [key for key in arms if inventory.devices[key].get(role) is True
                and callable(getattr(backend, "preview_contacts", None))]
    if (not callable(getattr(backend, "guarded_contact", None))
            or inventory.motion_checks.get("enabled") is not True
            or inventory.feedback_monitor.get("enabled") is not True):
        return []
    # Match the existing probe_contact dispatch requirements. This checks
    # configuration only and never opens an arm or samples a sensor.
    from harness.motion.feedback_monitor import _validate
    try:
        _validate(inventory.feedback_monitor, "move_l")
    except ValueError:
        return []
    result = []
    for key in arms:
        spec = inventory.devices[key]
        guard = spec.get(role)
        if (spec.get("kinematics") and isinstance(guard, dict)
                and isinstance(guard.get("sensor_id"), str) and guard["sensor_id"].strip()
                and type(guard.get("speed_percent")) is int and 0 < guard["speed_percent"] <= 100):
            result.append(key)
    return result


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)


def read_contact(ctx, controller, arm, phase, receipt=None):
    """Read a new physical force sample after the motion has settled, or reject it."""
    action_id = receipt["action_id"] if receipt else None
    feedback = receipt["details"].get("feedback", {}) if receipt else {}
    max_age = ctx.cell.config["feedback_monitor"]["max_age_s"]
    if receipt:
        sent = receipt["details"].get("sent_at_s")
        stamp = feedback.get("last_packet_s")
        if (receipt["state"] != "COMPLETED" or feedback.get("stable") is not True
                or feedback.get("gaps") != [] or "T_base_tcp" not in feedback.get("pose", {})
                or not _number(stamp) or not _number(sent) or stamp <= sent
                or not 0 <= time() - stamp <= max_age):
            raise LookupError("missing_settled_tcp_feedback")
    spec = ctx.cell.inventory.devices[arm]["guarded_contact"]
    after = time()
    sample = controller.sample(phase=phase, action_id=action_id, after_s=after)
    if (not isinstance(sample, dict) or sample.get("arm") != arm
            or sample.get("source") != "force_torque" or sample.get("sensor_id") != spec["sensor_id"]
            or sample.get("virtual") is not False or sample.get("calibrated") is not True
            or sample.get("guard_active") is not True or sample.get("gaps") != []
            or sample.get("action_id") != action_id or type(sample.get("contact")) is not bool):
        raise LookupError(f"{phase}: invalid_guarded_contact")
    stamp = sample.get("time_s")
    if not _number(stamp) or stamp <= after or not 0 <= time() - stamp <= max_age:
        raise LookupError(f"{phase}: stale_guarded_contact")
    normal, lateral = sample.get("normal_n"), sample.get("lateral_n")
    if (not _number(normal) or normal < 0 or np.shape(lateral) != (2,)
            or not all(_number(x) for x in lateral)):
        raise LookupError(f"{phase}: invalid_contact_force")
    record = dict(sample)
    record.pop("reading", None)  # Thresholds must consume the validated sensor fields.
    if receipt:
        record["T_base_tcp"] = feedback["pose"]["T_base_tcp"]
    ctx.event("probe_sample", phase=phase, observation=record)
    return record
