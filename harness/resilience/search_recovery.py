"""Read-only recovery for a failed instance search. Region proposals have no object identity."""
from harness.planner.advice import search_hint, target_key
from harness.planner.exploration import digest
from harness.planner.progress import limits
from harness.operator.directives import active_policy, conflict


def recover_search(ctx, frame, target, result):
    """Count one completed semantic search, not contrast passes or pose estimates."""
    selection = result["selection"]
    prompts = list(dict.fromkeys(a["prompt"] for a in result.get("attempts", ()) if a["purpose"] == "target"))
    reason = selection["reason"] if selection["selected_index"] is None else None
    _recover(ctx, "segment", frame, target, result, reason, prompts)


def recover_region(ctx, frame, selector, result):
    """Keep the colour measurement and its original gaps, even if another region is found."""
    gaps = result.get("gaps", [])
    reason = next((g for g in gaps if g in ("target_not_found", "component_not_found", "ambiguous_component")), None)
    if not reason and gaps:
        return
    _recover(ctx, "measure_region", frame, selector, result, reason, [])


def _recover(ctx, tool, frame, target, result, reason, prompts):
    if ctx is None or not hasattr(ctx, "call") or not isinstance(frame, dict):
        return
    job = ctx.job
    camera = frame.get("camera")
    scope = getattr(ctx, "search_scope", None) or {}
    target_id = scope.get("target_id")
    if target_id and scope.get("method") != tool and digest(scope.get("target")) != digest(target):
        target_id = None
    if target_id:
        identity = ["id", target_id]
    elif isinstance(target, str):
        hint = search_hint(job, target, camera)
        identity = ["label", target_key(hint["target"] if hint else target)]
    else:
        identity = ["selector", target]
    key = digest([tool, camera, identity, job.get("last_action_id") or frame.get("last_action_id"),
                  job["task"].get("scene"), scope.get("scene")])
    counters = job.setdefault("search_misses", {})
    if reason is None:
        counters.pop(key, None)
        return
    count = counters.pop(key, 0) + 1
    counters[key] = count
    if len(counters) > 32:
        del counters[next(iter(counters))]
    if count < 2 and len(prompts) < 2 and reason == "target_not_found" and not result.get("box_xyxy"):
        return
    # One extra read on the same pixels, including when a wrist has no world pose.
    request = dict(tool=tool, target=target, target_id=target_id, camera=camera, frame_id=frame.get("frame_id"),
                   failed_searches=count, prompts=prompts, reason=reason,
                   effect=ctx.session.catalog.specs[tool].effect, fallback="discover_regions")
    budget = job["task"].get("budget", {})
    maximum = limits(job)["calls"]
    if (maximum is not None and job.get("calls", 0) >= maximum
            or budget.get("max_read_methods", 4) < 2 or budget.get("max_recoveries", 5) < 1):
        request["fallback_skipped"] = "budget"
    elif "discover_regions" not in ctx.session.catalog.specs:
        request["fallback_skipped"] = "unavailable"
    elif conflict(ctx.session.catalog, job, "discover_regions", args=dict(frame=frame), target_id=target_id):
        request["fallback_skipped"] = "operator_policy"
    else:
        try:
            # Full image avoids compounding an inaccurate reference crop.
            request["regions"] = ctx.call("discover_regions", frame=frame)
        except (ValueError, RuntimeError, TypeError, LookupError) as exc:
            request["fallback_error"] = str(exc)[:200]
    request["instruction"] = ("Review the proposed boxes against the image. Segment again with a box prompt or use another observation. "
                              "If necessary, compose a skill or define a read-only tool and explain the missing capability.")
    if active_policy(ctx.session.catalog, job):
        request["instruction"] = ("Respect the operator's selected tool, target and prompt mode. Supply missing "
                                  "inputs from current observations or report which capability is missing.")
    result["search_recovery"] = request
    job["search_recovery"] = request
    ctx.event("search_recovery", path=ctx.path, **request)
