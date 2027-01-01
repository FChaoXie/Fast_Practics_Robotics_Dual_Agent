"""Read-only recovery for a failed instance search. Region proposals have no object identity."""
from copy import deepcopy

from harness.planner.advice import search_hint, target_key
from harness.planner.exploration import digest
from harness.planner.progress import BudgetSpent, limits
from harness.operator.directives import active_policy, conflict


def _exposure(ctx, frame):
    """Cache per task, camera, exposure, calibration and action, never just by target."""
    from harness.runtime.observations import frame_metadata
    info = frame_metadata(frame)
    if not info or not info.get("camera") or info.get("stale"):
        return None
    return (ctx.job["id"], str(info["camera"]), info["frame_id"], ctx.cell.revision,
            ctx.session.log.latest_action(ctx.cell.id))


def remember_regions(ctx, frame, output):
    """An explicit full-frame read and an automatic search share the same proposals."""
    if not isinstance(frame, dict) or not isinstance(output, dict):
        return
    key = _exposure(ctx, frame)
    if not key:
        return
    cache = ctx.session.region_proposals
    cache[key] = deepcopy(output)
    if len(cache) > 32:
        del cache[next(iter(cache))]


def prepare_regions(ctx, frame):
    """Collect optional, unlabelled proposals before identifying an object in this frame."""
    from harness.runtime.execution import Invocation, observation_only
    from harness.runtime.journal import ActionInterrupted, MotionLocked, Unresolved
    if not isinstance(ctx, Invocation) or not isinstance(frame, dict) or frame.get("rgb") is None:
        return {}
    if ctx.region_context is not None and getattr(ctx, "_proposal_frame", None) is frame:
        return ctx.region_context
    ctx._proposal_frame = frame
    context = ctx.region_context = {}
    job, session = ctx.job, ctx.session
    name = "discover_regions"
    budget = job["task"].get("budget", {})
    args = dict(frame=frame)
    target_id = (ctx.search_scope or {}).get("target_id")
    if name not in session.catalog.specs or not session.resolve(name)["bound"]:
        context["fallback_skipped"] = "unavailable"
    elif conflict(session.catalog, job, name, args=args, target_id=target_id):
        context["fallback_skipped"] = "operator_policy"
    elif budget.get("max_read_methods", 4) < 2:
        context["fallback_skipped"] = "budget"
    else:
        key = _exposure(ctx, frame)
        maximum = limits(job)["calls"]
        if key and key in session.region_proposals:
            context["regions"] = deepcopy(session.region_proposals[key])
        elif maximum is not None and job.get("calls", 0) >= maximum:
            context["fallback_skipped"] = "budget"
        else:
            # A named side branch keeps the original child indices and physical
            # receipt paths stable, including across upgrades of a paused job.
            prior = job.pop("failure_origin", None)
            stamp = getattr(session, "_read_stamp", None)
            try:
                reader = Invocation(session, job, ctx.path + ".regions", search_scope=ctx.search_scope)
                with observation_only(session, independent=True):
                    context["regions"] = reader.invoke(name, args)
            except (ActionInterrupted, MotionLocked, Unresolved, BudgetSpent):
                raise
            except Exception as exc:
                # Region proposals cannot invalidate a usable primary observation.
                context["fallback_error"] = f"{type(exc).__name__}: {exc}"[:200]
            finally:
                job.pop("failure_origin", None)
                if prior is not None:
                    job["failure_origin"] = prior
                session._read_stamp = stamp
    return context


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
    request.update(prepare_regions(ctx, frame))
    request["instruction"] = ("Use any valid current measurement first. Proposals alone do not identify an object. "
                              "Try a bounded region, point cloud or matching landmarks on calibrated views. "
                              "A box must come from the exact image it describes. If its view is blocked, request "
                              "the other wrist for localization in the operator base. Do not repeat the same search.")
    if active_policy(ctx.session.catalog, job):
        request["instruction"] = ("Respect the operator's selected tool, target and prompt mode. Supply missing "
                                  "inputs from current observations or report which capability is missing.")
    result["search_recovery"] = request
    job["search_recovery"] = request
    ctx.event("search_recovery", path=ctx.path, **request)
