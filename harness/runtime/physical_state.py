"""Per-arm grasp decisions survive planner revisions. Device facts keep their own provenance."""
from contextlib import contextmanager
from contextvars import ContextVar

from harness.runtime.execution import NotDispatched

_active = ContextVar("fpma_tools", default=())


def remember(job, report):
    """A report binds the decision to one closure, not all future objects on the arm."""
    arm = report["arm"]
    fields = ("action_id", "close_id", "source", "path", "target", "physical_proof", "calibration", "phase")
    job.setdefault("holding_decisions", {})[arm] = {k: report[k] for k in fields if k in report}


def decision(job, arm):
    entry = job.get("holding_decisions", {}).get(arm)
    state = job.get("grasp_baselines", {}).get(arm, {})
    if entry and entry["close_id"] == state.get("action_id") and entry["target"] == state.get("target"):
        return entry


@contextmanager
def invoking(ctx, name, args):
    canonical = ctx.session.catalog.specs[name].canonical or name
    if canonical in ("probe_grasp", "probe_lift", "pick_object", "pick_and_place") and ctx.job.get("holding_decisions"):
        from harness.grasp.manipulation import _worker
        arm = _worker(ctx, args.get("arm"))
        row = decision(ctx.job, arm)
        original = row and (row["path"] == ctx.path or row["path"].startswith(ctx.path + "."))
        if row and (not original or not row["physical_proof"] and not ctx.job.get("operator_scope")):
            raise NotDispatched("holding_already_confirmed: preserve the grasp and continue the next operation")
    if canonical == "check_holding" and ctx.job.get("holding_decisions") and not ctx.job.get("operator_scope"):
        from harness.grasp.manipulation import _worker
        row = decision(ctx.job, _worker(ctx, args.get("arm")))
        if row and not row.get("physical_proof"):
            raise NotDispatched("holding_preserved: no automatic repeat of an accepted holding report")
    token = _active.set((*_active.get(), canonical))
    try:
        yield
    finally:
        _active.reset(token)


def guard(ctx, arm, operation):
    """Apply the same rule to primitives, aliases and dynamically nested skills."""
    row = decision(ctx.job, arm)
    if not row or ctx.session.log.has_receipt(ctx.job["id"], ctx.path):
        return
    state = ctx.job["grasp_baselines"][arm]
    if not state.get("lift") or state.get("invalid_gaps"):
        raise NotDispatched("holding_preserved: only independent observations until motion evidence is available")
    if operation == "set_gripper_width" and "place_object" not in _active.get():
        raise NotDispatched("holding_preserved: use verified placement before release")


def released(job, arm):
    job.get("holding_decisions", {}).pop(arm, None)
    if job.get("holding_report", {}).get("arm") == arm:
        job.pop("holding_report")
