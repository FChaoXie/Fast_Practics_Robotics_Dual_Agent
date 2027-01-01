"""One reservation and one result per supervised model attempt, including specialist calls."""
from contextlib import contextmanager
from copy import deepcopy
from time import monotonic
from uuid import uuid4

from harness.planner import progress


def task_view(job):
    view = deepcopy(job["task"])
    view["budget"] = progress.effective_budget(job)
    return view


@contextmanager
def attempt(session, job, kind, history, *, purpose=None, review_only=False, model=None, **details):
    """Reserve before dispatch. A crash leaves the reservation visible, never an automatic refund."""
    progress.charge_request(job, kind)
    identity = uuid4().hex
    history.update(progress=progress.reasoning(job, review_only=review_only),
                   budget=progress.budget_snapshot(job))
    meta = dict(request_id=identity, request_kind=kind, purpose=purpose or kind)
    images = history.get("images", ())
    fields = dict(history["progress"], **details)
    fields.update(meta, attached_image_ids=[item["id"] for item in images],
                  image_upload_allowed=history.get("image_upload_allowed", False))
    session._checkpoint(job)
    session.log.event(job["id"], "reasoning_request", **fields)
    # Standalone clients may retry a dropped connection. Inside a job the
    # supervisor owns all retries, including repairs with implicit budgets.
    from harness.planner.planning import JsonModel
    if isinstance(model, JsonModel):
        allow_retry = model.allow_transport_retry
        model.allow_transport_retry = False
    started = monotonic()
    try:
        yield
    except BaseException as exc:
        outcome = dict(outcome="error", error_type=type(exc).__name__)
        if hasattr(exc, "diagnostic"):
            outcome["diagnostic"] = exc.diagnostic
        raise
    else:
        outcome = dict(outcome="returned")
        usage = getattr(model, "usage", None)
        if isinstance(usage, dict):
            outcome["usage"] = usage
    finally:
        if isinstance(model, JsonModel):
            model.allow_transport_retry = allow_retry
        session.log.event(job["id"], "reasoning_result", **meta, **outcome,
                          elapsed_ms=(monotonic() - started) * 1000)
