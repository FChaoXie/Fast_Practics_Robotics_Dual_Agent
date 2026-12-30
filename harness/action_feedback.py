"""Observe previously submitted commands. A feedback check can never submit a command."""
from __future__ import annotations

import json
import time
from .feedback_monitor import confirm_action


def policy_for(cell, task):
    return {**cell.config.get("feedback_monitor", {}), **task.get("feedback_monitor", {})}


def refresh(session, job, receipt):
    """Only complete the original action ID, using its frozen target and fresh feedback."""
    if receipt.state != "IN_FLIGHT":
        return receipt
    policy = policy_for(session.cell, job["task"])
    if not policy.get("enabled"):
        return receipt
    log = session.log
    row = log.db.execute("SELECT * FROM actions WHERE id=? AND cell=? AND job=?",
                         (receipt.action_id, session.cell.id, job["id"])).fetchone()
    if not row or row["state"] != "IN_FLIGHT":
        return log._receipt(row) if row else receipt
    intent = json.loads(row["intent"])
    if intent.get("operation") == "stop_motion" or intent.get("calibration") != session.cell.revision:
        return receipt
    args = intent["args"]

    def cancelled():
        return bool(log.load(job["id"])["signal"] or log.motion_lock(session.cell.id))

    evidence = confirm_action(session.cell, intent["device"], intent["operation"], args,
                              receipt.details, policy=policy, interrupted=cancelled)
    if evidence.get("feedback"):
        return log.record_feedback(receipt, evidence)
    return receipt


def refresh_pending(session, job):
    row = session.log.outstanding(session.cell.id, job["id"])
    if row and row["state"] == "IN_FLIGHT":
        return refresh(session, job, session.log._receipt(row))


class MotionCheckGap(Exception):
    """A read-only pre-command check could not select a feasible target."""


def _fresh_joints(cell, arm, policy):
    from .feedback_monitor import _times
    deadline = time.monotonic() + policy["timeout_s"]
    while True:
        try:
            data = cell.backend.call(arm, "get_feedback", streams=("get_joints",))
            ages = time.time() - _times(data, ("get_joints",))
            if min(ages) >= 0 and max(ages) <= policy["max_age_s"]:
                return data["get_joints"]["q_rad"]
        except LookupError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MotionCheckGap("stale_joint_feedback")
        time.sleep(min(remaining, policy["poll_s"]))


def needs_inter_arm(cell, operation):
    return cell.inventory.inter_arm and operation in ("move_j", "move_l", "set_gripper_width")


def prepare(ctx, device, operation, args):
    """Plan one new write and return its optional post-reservation snapshot guard."""
    from .feedback_monitor import check_arm_status
    from .journal import compact
    from .motion_planner import check_motion

    cell, job = ctx.cell, ctx.job
    station = cell.config.get("motion_checks", {})
    spec = cell.inventory.devices[device]
    dual = needs_inter_arm(cell, operation)
    if dual and (not station.get("enabled") or not spec.get("kinematics")):
        raise MotionCheckGap("inter_arm_configuration")
    if operation == "stop_motion" or not spec.get("kinematics"):
        return
    enabled = station.get("enabled", False)
    nearby = args.pop("nearby", None) if operation == "move_l" else None
    if not enabled and nearby is None:
        return
    frozen = job.get("nearby_goals", {}).get(ctx.path)
    requested = compact(dict(arm=device, target=args.get("T_base_tcp"), options=nearby))
    if ctx.session.log.has_receipt(job["id"], ctx.path):
        # Feedback/recovery uses the sent target, never plans from the new pose.
        if frozen is not None:
            if frozen["request"] != requested:
                raise MotionCheckGap("A changed nearby goal needs a new step")
            args["T_base_tcp"] = frozen["target"]
        return
    settings = policy_for(cell, job["task"])
    def read_status():
        status = check_arm_status(cell, device, policy=settings)
        ctx.event("arm_status", path=ctx.path, report=status)
        if status["gaps"]:
            job["last_motion_check"] = compact(dict(operation=operation, path=ctx.path, status=status))
            raise MotionCheckGap(", ".join(status["gaps"]))
        return time.monotonic() - status["age_s"]

    if enabled:
        status_at = read_status()
    if not dual and operation not in ("move_l", "move_j"):
        return
    options = dict(nearby or {})
    if "peer_q_rad" in options or "_guard" in options:
        raise MotionCheckGap("inter_arm_override_forbidden")
    if "seed_rad" in options:
        options["seeds_rad"] = [options.pop("seed_rad"), *options.get("seeds_rad", [])]
    # A seed supplied by R can aid the IK search, never stand in for a start measurement.
    if enabled:
        options["seed_rad"] = _fresh_joints(cell, device, settings)
    limits = {**station.get("trajectory", {}), **job["task"].get("constraints", {}).get("trajectory", {})}
    for field in ("max_joint_step_rad", "times_s", "max_speed_rad_s", "max_acceleration_rad_s2"):
        if field in limits:
            options[field] = limits[field]
    if "times_s" in options:
        options["samples"] = len(options["times_s"])
    guard = None
    event = "nearby_search" if nearby is not None else "motion_check"
    try:
        if dual:
            from .inter_arm_feedback import InterArmGuard
            guard = InterArmGuard(cell, device, options["seed_rad"], settings)
        if operation == "set_gripper_width":
            # Each finger is enveloped over the full stroke, so a static check suffices.
            event = "gripper_collision_check"
            low, high = station["inter_arm"]["model"]["gripper_width_m"]
            if not low <= args["width_m"] <= high:
                raise MotionCheckGap("inter_arm_gripper_range")
            check = guard.check([guard.start])
            report = dict(arm=device, collision_checked=True, inter_arm=check, gaps=check["gaps"])
        else:
            report = check_motion(cell, device, operation, args, _guard=guard, **options)
        if dual and not report["gaps"] and not report.get("collision_checked"):
            raise MotionCheckGap("inter_arm_unchecked")
    except MotionCheckGap as exc:
        report = dict(arm=device, collision_checked=False, gaps=[str(exc)])
    ctx.event(event, path=ctx.path, report=report)
    # Send a small diagnostic summary to R. Full candidate traces stay local.
    candidates = report.get("candidates", [])
    summary = {k: v for k, v in report.items() if k != "candidates"}
    summary.update(operation=operation, path=ctx.path, candidate_count=len(candidates))
    if candidates:
        summary.update(nominal=candidates[0], last_candidate=candidates[-1])
    job["last_motion_check"] = compact(summary)
    if report["gaps"]:
        raise MotionCheckGap(", ".join(report["gaps"]))
    if enabled and time.monotonic() - status_at > settings["max_age_s"]:
        # A slow multi-seed search may outlive the original status observation.
        read_status()
    if operation == "move_l":
        if nearby is not None:
            job.setdefault("nearby_goals", {})[ctx.path] = dict(request=requested, target=report["T_base_tcp"])
            ctx.session._checkpoint(job)
        args["T_base_tcp"] = report["T_base_tcp"]
    return guard
