"""Per-arm grasp decisions survive planner revisions. Device facts keep their own provenance."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

from harness.runtime.execution import NotDispatched

_release = ContextVar("fpma_placement_release", default=None)


@contextmanager
def releasing(ctx, arm, width_m, epoch, *, seated):
    """Grant only the checked placement's immediate gripper write, never the whole skill."""
    token = _release.set((ctx.job["id"], ctx.path + ".release.1", arm, width_m, epoch, seated))
    try:
        yield
    finally:
        _release.reset(token)


def placement_release(job, path, *, seated_only=False):
    binding = _release.get()
    return bool(binding and binding[:2] == (job["id"], path) and (not seated_only or binding[5]))


def remember(job, report):
    """A report binds the decision to one closure, not all future objects on the arm."""
    arm = report["arm"]
    fields = ("action_id", "close_id", "source", "path", "target", "physical_proof", "calibration",
              "phase", "frame_id", "status", "accepted")
    job.setdefault("holding_decisions", {})[arm] = deepcopy({k: report[k] for k in fields if k in report})


def decision(job, arm):
    entry = job.get("holding_decisions", {}).get(arm)
    state = job.get("grasp_baselines", {}).get(arm, {})
    if (entry and entry.get("status") != "revoked" and entry.get("close_id")
            and entry["close_id"] == state.get("action_id")
            and entry.get("target") == state.get("target")):
        return entry


def accepted(session, job, arm):
    """Resolve a reported decision independently of today's camera or TCP position.

    The decision lasts through ordinary motion. Only the same closure on the same
    arm can carry it. Historical frames and old action arguments are never revived.
    """
    row = decision(job, arm)
    if (not row or row.get("source") not in ("operator", "model")
            or row.get("status") == "observation_invalidated" or row.get("accepted") is False
            or row.get("accepted") and row["source"] == "model" and not row.get("frame_id")
            or not row.get("action_id") or not row.get("path")):
        return
    state = job["grasp_baselines"][arm]
    if (state.get("invalid_gaps") or state.get("recheck") == "invalid"
            or row.get("calibration") != state.get("calibration")
            or state.get("calibration") != session.cell.revision):
        return
    stage = job.get("manipulation", {}).get(row["path"], {})
    close = row.get("phase") == "close"
    receipt = stage.get("close" if close else "lift", {})
    before = stage.get("before_close" if close else "before_lift", {})
    if (receipt.get("state") != "COMPLETED" or receipt.get("action_id") != row["action_id"]
            or before.get("arm") != arm or before.get("target") != row["target"]
            or before.get("calibration_version") != session.cell.revision
            or close and (row["action_id"] != row["close_id"] or state.get("lift_path"))
            or not close and (state.get("lift_path") != row["path"]
                              or stage.get("lift_criteria", {}).get("close_id") != row["close_id"])):
        return
    from harness.grasp.manipulation import _grasp
    from harness.runtime.execution import Invocation
    ctx = Invocation(session, job, row["path"])
    if _grasp(ctx, arm, row["target"]) is not state:
        return
    if not row.get("accepted"):
        # Migrate only a complete pair of persisted records from the previous
        # executor. A bare "held" flag or a free-text model answer is not one.
        report = job.get("holding_report", {})
        if (report.get("arm") != arm or report.get("status") not in ("held", "reported_held")
                or any(row.get(k) != report.get(k) for k in
                       ("path", "target", "action_id", "close_id", "calibration", "source", "phase"))
                or row["source"] == "model" and not report.get("frame_id")):
            return
        from harness.grasp.grasp_recovery import completed_lift, original_close
        if not (original_close(ctx, arm, state) if close else completed_lift(ctx, arm, state, row["path"], stage)):
            return
        row.update(accepted=True, frame_id=report.get("frame_id"))
        report.update(accepted=True, message=decision_message(row, arm))
        update = job.get("operator_update", {})
        if update.get("decision") == "reported_held" and update.get("path") == row["path"]:
            update["message"] = report["message"]
    return row


def decision_message(row, arm):
    return (f"Accepted {row['source']} holding decision for {arm}. Preserve the original grasp and "
            "completed actions. Continue with the remaining geometry and operations. "
            "The decision does not change measured evidence.")


def usable(session, job, arm):
    """A decision can resolve a prerequisite, never a required physical observation."""
    row = accepted(session, job, arm)
    scope = job.get("operator_scope", {})
    if row and not row.get("physical_proof"):
        if (job.get("task", {}).get("verification") or {}).get("id") in ("grasp", "grasp_candidate"):
            return
        if scope.get("mode") == "once" and scope.get("review_child"):
            return
    return row


@contextmanager
def invoking(ctx, name, args):
    canonical = ctx.session.catalog.specs[name].canonical or name
    if canonical in ("probe_grasp", "probe_lift", "pick_object", "pick_and_place") and ctx.job.get("holding_decisions"):
        from harness.grasp.manipulation import _worker
        arm = _worker(ctx, args.get("arm"))
        row = decision(ctx.job, arm)
        original = row and (row["path"] == ctx.path or row["path"].startswith(ctx.path + "."))
        skip_trial = (row and row.get("phase") == "close" and canonical == "probe_lift"
                      and row["target"] == args.get("target") and usable(ctx.session, ctx.job, arm))
        if row and not skip_trial and (not original or not row["physical_proof"]
                                       and not ctx.job.get("operator_scope") and not usable(ctx.session, ctx.job, arm)):
            raise NotDispatched("holding_already_confirmed: preserve the grasp and continue the next operation")
    if canonical == "check_holding" and ctx.job.get("holding_decisions") and not ctx.job.get("operator_scope"):
        from harness.grasp.manipulation import _worker
        arm = _worker(ctx, args.get("arm"))
        row = decision(ctx.job, arm)
        if row and not row.get("physical_proof") and not usable(ctx.session, ctx.job, arm):
            raise NotDispatched("holding_preserved: no automatic repeat of an accepted holding report")
    if placement_release(ctx.job, ctx.path):
        _, _, arm, width_m, _, _ = _release.get()
        if canonical != "set_gripper_width" or args.get("arm") != arm or args.get("width_m") != width_m:
            raise NotDispatched("holding_preserved: changed placement release intent")
    yield


def guard(ctx, arm, operation):
    """Apply the same rule to primitives, aliases and dynamically nested skills."""
    release = placement_release(ctx.job, ctx.path)
    row = decision(ctx.job, arm)
    if not (release or row) or ctx.session.log.has_receipt(ctx.job["id"], ctx.path):
        return
    if release:
        _, _, expected_arm, _, epoch, _ = _release.get()
        if (operation != "set_gripper_width" or arm != expected_arm
                or (ctx.session.log.latest_action(ctx.cell.id) or "") != epoch):
            raise NotDispatched("holding_preserved: placement observation no longer current")
    if not row:
        return
    state = ctx.job["grasp_baselines"][arm]
    if (state.get("invalid_gaps") or state.get("recheck") == "invalid"
            or (row.get("source") in ("operator", "model") or not state.get("lift"))
            and not usable(ctx.session, ctx.job, arm)):
        raise NotDispatched("holding_preserved: the holding decision is unavailable or has been invalidated")
    if operation == "set_gripper_width" and not release:
        raise NotDispatched("holding_preserved: use verified placement before release")


def released(job, arm):
    # A completed dispatch can precede the opening feedback. A failed read
    # must leave the original hold protected while E resumes that same write.
    if (pending := _release.get()) and pending[0] == job["id"] and pending[2] == arm:
        return
    job.get("holding_decisions", {}).pop(arm, None)
    if job.get("holding_report", {}).get("arm") == arm:
        job.pop("holding_report")


def verified_release(job, arm, close_id, release_action_id):
    from harness.operator.gripper_scope import complete
    baseline = job.get("grasp_baselines", {}).get(arm)
    if baseline and baseline.get("action_id") == close_id:
        job.setdefault("released_grasps", {})[arm] = dict(
            target=baseline["target"], lift_path=baseline.get("lift_path"),
            action_id=close_id, release_action_id=release_action_id)
        job["grasp_baselines"].pop(arm)
        for key in ("_test_lift", "_transport_motion"):
            job.get("observed_effects", {}).pop(arm + key, None)
        released(job, arm)
    complete(job, arm, close_id, release_action_id)
