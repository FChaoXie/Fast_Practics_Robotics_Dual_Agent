"""Observe previously submitted commands. A feedback check can never submit a command."""
from __future__ import annotations

import json
import math
from numbers import Real
import time
from harness.motion.feedback_monitor import check_arm_status, confirm_action
from harness.operator.parameter_policy import active_settings


def policy_for(cell, task):
    station = cell.config.get("feedback_monitor", {})
    overrides = task.get("feedback_monitor", {})
    policy = {**station, **overrides}
    # Only a confirmed review on this invocation may supply the empirical
    # criterion. It is not the controller's minimum for a new receipt.
    policy.pop("_operator_contact_effort_nm", None)
    policy.update(active_settings(task))
    # Match the per-command measured-load criterion in confirm_action. Other
    # feedback tolerances remain task-configurable station defaults.
    if "contact_effort_nm" in station and "contact_effort_nm" in overrides:
        values = (station["contact_effort_nm"], overrides["contact_effort_nm"])
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0
               for v in values):
            raise ValueError("contact_effort_nm must be a positive finite measured torque threshold")
        policy["contact_effort_nm"] = max(values)
    return policy


def wait_for_controller(session, job, arm, *, timeout_s=None, policy=None):
    """Observe one arm after a rejected dispatch. Never retry, enable or acknowledge an action."""
    cell, log = session.cell, session.log
    settings = policy_for(cell, job["task"]) if policy is None else dict(policy)
    if timeout_s is not None:
        settings["timeout_s"] = timeout_s

    def interrupted():
        signal = log.db.execute("SELECT signal FROM jobs WHERE id=?", (job["id"],)).fetchone()
        return not signal or bool(signal[0] or log.motion_lock(cell.id) or log.outstanding(cell.id))

    result = check_arm_status(cell, arm, policy=settings, wait_for_reached=True, interrupted=interrupted)
    if result["dispatch_ready"] and interrupted():
        result.update(dispatch_ready=False, gaps=["interrupted"])
    job["last_controller_wait"] = result
    log.event(job["id"], "controller_wait", report=result)
    return result


def record_dispatch(job, receipt, device, operation):
    """Keep the actual receipt separate from any newer or older geometry preview."""
    rejected = receipt.state == "NOT_SENT"
    job["last_dispatch"] = dict(
        phase="dispatch", arm=device, operation=operation, path=receipt.path,
        action_id=receipt.action_id, state=receipt.state, error=receipt.details.get("error"),
        completion_confirmed=receipt.state == "COMPLETED")
    check = job.get("last_motion_check")
    if check and check.get("path") == receipt.path:
        check.update(dispatch_rejected=rejected, action_id=receipt.action_id,
                     dispatch_state=receipt.state)
        if rejected:
            check["dispatch_ready"] = False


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
    if not row:
        return receipt
    intent = json.loads(row["intent"])
    if row["state"] != "IN_FLIGHT":
        receipt = log._receipt(row)
        record_dispatch(job, receipt, intent["device"], intent["operation"])
        return receipt
    if intent.get("operation") == "stop_motion" or intent.get("calibration") != session.cell.revision:
        return receipt
    args = intent["args"]

    def cancelled():
        return bool(log.load(job["id"])["signal"] or log.motion_lock(session.cell.id))

    evidence = confirm_action(session.cell, intent["device"], intent["operation"], args,
                              receipt.details, policy=policy, interrupted=cancelled)
    if evidence.get("feedback"):
        receipt = log.record_feedback(receipt, evidence)
        record_dispatch(job, receipt, intent["device"], intent["operation"])
    return receipt


def refresh_pending(session, job):
    row = session.log.outstanding(session.cell.id, job["id"])
    if row and row["state"] == "IN_FLIGHT":
        return refresh(session, job, session.log._receipt(row))


class MotionCheckGap(Exception):
    """A read-only pre-command check could not select a feasible target."""


def _fresh_joints(cell, arm, policy):
    from harness.motion.feedback_monitor import _times
    deadline = time.monotonic() + policy["timeout_s"]
    while True:
        try:
            data = cell.backend.call(arm, "get_feedback", streams=("get_joints",))
            stamps = _times(data, ("get_joints",))
            ages = time.time() - stamps
            if min(ages) >= 0 and max(ages) <= policy["max_age_s"]:
                return data["get_joints"]["q_rad"], stamps.tolist()
        except LookupError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MotionCheckGap("stale_joint_feedback")
        time.sleep(min(remaining, policy["poll_s"]))


_GUARDED = ("move_j", "move_l", "set_gripper_width")


def needs_inter_arm(cell, operation):
    return cell.inventory.inter_arm and operation in _GUARDED


def needs_dispatch_guard(cell, operation):
    return operation in _GUARDED and cell.inventory.guarded_dispatch


def prepare(ctx, device, operation, args):
    """Plan one new write and return its optional post-reservation snapshot guard."""
    from harness.runtime.journal import compact
    from harness.motion.motion_planner import check_motion

    cell, job = ctx.cell, ctx.job
    station = cell.config.get("motion_checks", {})
    spec = cell.inventory.devices[device]
    dual = needs_inter_arm(cell, operation)
    if needs_dispatch_guard(cell, operation):
        gap = cell.inventory.dispatch_configuration_gap()
        if gap == "inter_arm_configuration":
            raise MotionCheckGap(f"{gap}: the capsule guard requires two modeled arms "
                                 "and a configured inter_arm model")
        if gap or not spec.get("kinematics"):
            raise MotionCheckGap("active_arm_configuration")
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
            job["last_motion_check"] = compact(dict(operation=operation, path=ctx.path, arm=device,
                                                    phase="status", status=status, dispatch_ready=False))
            raise MotionCheckGap(", ".join(status["gaps"]))
        return status, time.monotonic() - status["age_s"]

    status = {}
    if enabled:
        status, status_at = read_status()
    if operation not in _GUARDED:
        # Enabling a disabled drive cannot require that it is already enabled.
        return
    options = dict(nearby or {})
    if "peer_q_rad" in options or "_guard" in options:
        raise MotionCheckGap("inter_arm_override_forbidden")
    if "seed_rad" in options:
        options["seeds_rad"] = [options.pop("seed_rad"), *options.get("seeds_rad", [])]
    # A seed supplied by R can aid the IK search, never stand in for a start measurement.
    if enabled:
        options["seed_rad"], joint_times = _fresh_joints(cell, device, settings)
    limits = {**station.get("trajectory", {}), **job["task"].get("constraints", {}).get("trajectory", {})}
    for field in ("max_joint_step_rad", "times_s", "max_speed_rad_s", "max_acceleration_rad_s2"):
        if field in limits:
            options[field] = limits[field]
    if "times_s" in options:
        options["samples"] = len(options["times_s"])
    guard = None
    event = "nearby_search" if nearby is not None else "motion_check"
    try:
        if enabled:
            from harness.motion.inter_arm_feedback import DispatchGuard
            def rechecked(reason, samples):
                active = samples.get(device, {})
                job["last_motion_check"].update(
                    phase="dispatch_recheck", dispatch_ready=not reason,
                    dispatch_blockers=[reason] if reason else [], online=active.get("online"),
                    controller_reached=active.get("controller_reached"), recheck=compact(samples))
                if reason:
                    ctx.event("inter_arm_recheck" if dual else "active_arm_recheck",
                              path=ctx.path, reason=reason, feedback=samples)

            guard = DispatchGuard(cell, device, options["seed_rad"], settings, on_recheck=rechecked)
            guard.observe_active_times(dict(status["packet_times_s"], get_joints=joint_times))
        if operation == "set_gripper_width":
            report = dict(arm=device, collision_checked=False, gaps=[])
            if dual:
                # Each finger is enveloped over the full stroke, so a static check suffices.
                event = "gripper_collision_check"
                low, high = station["inter_arm"]["model"]["gripper_width_m"]
                if not low <= args["width_m"] <= high:
                    raise MotionCheckGap("inter_arm_gripper_range")
                check = guard.check([guard.start])
                report.update(collision_checked=True, inter_arm=check, gaps=check["gaps"])
        else:
            report = check_motion(cell, device, operation, args, _guard=guard if dual else None, **options)
        if dual and not report["gaps"] and not report.get("collision_checked"):
            raise MotionCheckGap("inter_arm_unchecked")
    except MotionCheckGap as exc:
        report = dict(arm=device, collision_checked=False, gaps=[str(exc)])
    if guard is not None and guard.peer_feedback is not None:
        report["peer_feedback"] = guard.peer_feedback
    # A geometrically feasible path can still be rejected by the dispatch guard.
    scope = "inter_arm" if dual else "active_arm"
    def blockers_for(reading):
        return [f"{scope}_feedback:{device}:{gap}" for gap in reading.get("dispatch_blockers", ())]
    blockers = [*report["gaps"], *blockers_for(status)]
    report.update(phase="pre_dispatch", online=status.get("online"),
                  controller_reached=status.get("controller_reached"), stationary=None,
                  dispatch_ready=False if blockers else None, dispatch_blockers=blockers)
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
        status, _ = read_status()
        guard.observe_active_times(status["packet_times_s"])
        blockers = blockers_for(status)
        job["last_motion_check"].update(
            online=status["online"], controller_reached=status.get("controller_reached"),
            dispatch_ready=False if blockers else None, dispatch_blockers=blockers)
    if operation == "move_l":
        if nearby is not None:
            job.setdefault("nearby_goals", {})[ctx.path] = dict(request=requested, target=report["T_base_tcp"])
            ctx.session._checkpoint(job)
        args["T_base_tcp"] = report["T_base_tcp"]
    return guard
