"""Stationary alternatives and scoped requests for planner-supplied viewpoints."""
from __future__ import annotations

from harness.operator.directives import conflict
from harness.planner.exploration import digest
from harness.registry.catalog import substitute


_LOCALIZE = {"find_object", "segment", "locate", "measure_region", "measure", "inspect",
             "check_quality", "discover_regions", "evaluate_view", "activate_observe", "probe_view",
             "measure_end_levels", "measure_assembly", "capture", "capture_keyframe", "capture_multi"}
_GRASP = {"probe_lift", "check_holding", "verify_grasp", "probe_grasp", "grasp_object"}
_NO_VIEW = ("calibration", "extrinsic", "arm_not_still", "stale_", "motion_not_completed",
            "keyframe_position_changed", "keyframe_rotation_changed", "operator_policy",
            "missing_reference_m", "invalid_quality_input", "mixed_frame", "box_frame_changed")


def _canonical(session, job, name):
    name = job.get("tool_aliases", {}).get(name, name)
    spec = session.catalog.specs.get(name)
    return (spec.canonical or name) if spec else None


def missing_observation(session, job, step, result):
    """A good global view score does not cancel an explicit target-level visibility gap."""
    if not isinstance(result, dict):
        return []
    name = _canonical(session, job, step.get("tool"))
    spec = session.catalog.specs.get(name)
    if name not in _LOCALIZE and not (spec and spec.observation and not spec.writes):
        return []
    measurement = result.get("measurement")
    gaps = []
    for row in (result, measurement):
        if not isinstance(row, dict):
            continue
        missing = row.get("missing_features")
        if isinstance(missing, str):
            missing = [missing]
        if isinstance(missing, (list, tuple)):
            gaps.extend("missing_feature:" + item for item in missing if isinstance(item, str) and item)
        if row.get("target_visible") is False or row.get("occluded") is True:
            gaps.append("target_occluded")
    # Only exact field names have machine-readable semantics. Never infer a
    # mandatory threshold or geometric feature from free-form evidence_needed.
    required = step.get("required_features")
    if isinstance(required, (list, tuple)):
        for field in required:
            if isinstance(field, str) and field and not any(
                    isinstance(row, dict) and row.get(field) is not None
                    for row in (result, measurement)):
                gaps.append("missing_feature:" + field)
    return list(dict.fromkeys(gaps))


def _camera(failure, args, bindings):
    observation = failure.get("observation")
    if not isinstance(observation, dict):
        observation = {}
    for row in [failure.get("origin"), *failure.get("frames", ()), observation.get("measurement"),
                observation, failure.get("search"), args]:
        if isinstance(row, dict) and isinstance(row.get("camera"), str):
            return substitute(row["camera"], bindings)
    for key in ("frame", "measurement"):
        frame = substitute(args.get(key), bindings)
        if isinstance(frame, dict) and isinstance(frame.get("camera"), str):
            return frame["camera"]


def _portable_target(name, origin, args, bindings):
    """An instance or complete RGB selector transfers. Pixel selections and indices never do."""
    target = args.get("target", args.get("selector"))
    if any(args.get(k) is not None for k in ("box_xyxy", "roi_xyxy", "roi", "selected_mask", "component")):
        return
    if name not in _LOCALIZE or name in ("check_quality", "evaluate_view"):
        # In a composite the failed feature may belong to the destination, not the carried part.
        inner = origin.get("target", origin.get("selector"))
        if inner is not None and isinstance(target, (str, dict)):
            selected = substitute(target, bindings)
            if isinstance(selected, dict) and selected.get("instance_id") and selected.get("target") == inner:
                inner = selected
        target = inner
    if target is None and name in ("measure_region", "inspect", "measure"):
        target = {k: args[k] for k in ("lower", "upper", "component", "roi") if k in args}
    target = substitute(target, bindings)
    if isinstance(target, dict):
        if target.keys() == {"instance_id", "target"} and isinstance(target.get("instance_id"), str):
            return target
        if target and target.keys() <= {"lower", "upper"}:
            return target
    elif isinstance(target, str) and target.strip() and not target.startswith("$"):
        return target


def _cameras(inventory, source, operator, observer):
    """Prefer the complementary wrist, then any fixed overview on a dual-wrist station."""
    host = inventory.devices[source].get("mounted_on")
    wrists = {arm: inventory.candidates("camera", mounted_on=arm) for arm in (operator, observer)}
    if host in wrists:
        other = observer if host == operator else operator
        yield from wrists[other]
        if wrists[other]:
            arms = inventory.candidates("arm")
            yield from (c for c in inventory.candidates("camera")
                        if inventory.devices[c].get("mounted_on") not in arms)
    elif wrists[observer]:
        yield from wrists[observer]
        yield from wrists[operator]


def _steps(session, job, camera, arm, target_id, target, criteria, search):
    """Respect tool and camera directives before asking for even a diagnostic exposure."""
    from harness.grasp.holding_reports import independent
    planned = [("capture_keyframe", "other_wrist", dict(camera=camera, arm=arm, save=False))]
    # A text find_object re-enters segment. A new camera cannot repair a
    # provider outage, a ban, or an explicit requirement for boxed input.
    unavailable = isinstance(target, str) and (
        search.get("reason") == "segment_unavailable" or "segment" not in session.catalog.specs
        or conflict(session.catalog, job, "segment", args=dict(target=target), target_id=target_id))
    if target is not None and not unavailable:
        args = dict(camera=camera, arm=arm, frame="$other_wrist", target=target, save=False)
        if criteria:
            args["criteria"] = criteria
        planned.append(("find_object", "other_wrist_location", args))
    planned.append(("discover_regions", "other_wrist_regions", dict(frame="$other_wrist")))
    steps, automatic = [], True
    for tool, key, args in planned:
        if tool == "discover_regions" and len(steps) == 2:
            # find_object already stages regions, once, on the same frame.
            continue
        allowed = (job.get("tool_aliases", {}).get(tool, tool) == tool
                   and independent(session, job, tool, resolve_alias=False)
                   and not conflict(session.catalog, job, tool, args=args, target_id=target_id))
        if allowed:
            issue = conflict(session.catalog, job, tool, args=args, target_id=target_id, candidate=True)
            if issue == "operator_guidance_unresolved":
                automatic = False
            elif issue:
                allowed = False
        if not allowed:
            if tool == "capture_keyframe":
                return None
            continue
        row = {"tool": tool, "as": key, "args": args}
        if target_id:
            row["target_id"] = target_id
        steps.append(row)
    return steps, automatic


def stationary_candidates(session, job, state):
    """Suggest only permitted, untried stationary views. Never grant motion or replace a pinned read."""
    inventory = session.cell.inventory
    try:
        arms = inventory.candidates("arm")
        cameras = list(inventory.candidates("camera"))
        roles = inventory.resolve_roles(None)
        arm = roles.get("operator")
        if arm not in arms:
            arm = arms[0] if len(arms) == 1 else None
        attempted = set(state.get("attempted_cameras", ()))
        if any(inventory.devices[c].get("mounted_on") == arm for c in attempted if c in cameras):
            cameras.sort(key=lambda c: inventory.devices[c].get("mounted_on") != roles.get("observer"))
        options = []
        for camera in cameras:
            if camera in attempted:
                continue
            args = dict(camera=camera, save=False)
            if arm is not None:
                args["arm"] = arm
            name = "capture_keyframe"
            if (job.get("tool_aliases", {}).get(name, name) != name or name not in session.catalog.specs
                    or not session.resolve(name)["bound"] or session.resolve(name)["writes"]
                    or conflict(session.catalog, job, name, args=args, target_id=state.get("target_id"))):
                continue
            # Explicit camera bans remain binding. A free-form instruction can
            # require R to choose between legal views, never automatic execution.
            issue = conflict(session.catalog, job, name, args=args, target_id=state.get("target_id"), candidate=True)
            if not issue or issue == "operator_guidance_unresolved":
                options.append(dict(tool=name, args=args))
        return options
    except (ValueError, TypeError, LookupError, AttributeError):
        return []


def request_motion_plan(session, job, state, rejected):
    """Ask R for a motion proposal. Neither a request nor a static view grants a write."""
    from harness.validation.completion import requires_action
    if (state.get("invalid") or state.get("feature_ready") or getattr(session, "observation_only", False)
            or job.get("operator_scope") or job.get("reobserve") or job.get("signal")
            or session.pending_images.get(job.get("id"))
            or (state.get("gap") and not state.get("view_recoverable"))
            or not (state.get("objective") or state.get("purpose"))
            or not (job.get("task", {}).get("goal") and requires_action(job)
                    or job.get("probes") or job["task"].get("probes"))):
        return
    advice = [item.get("id") for item in job.get("human_advice", ()) if item.get("status") != "superseded"]
    objective = state.get("objective") or state["purpose"]
    fields = state.get("missing_features") or [state.get("feature")]
    frames = state.get("frames", [])
    epoch = state.get("epoch")
    revision = session.cell.revision
    key = digest([objective, fields, state.get("evidence"), frames, advice, job.get("run_epoch"),
                  epoch, revision, job.get("task", {}).get("constraints")])
    request_id = "view-" + key[:20]
    previous = job.get("viewpoint_request", {})
    needed = sorted({arm for row in rejected for arm in row.get("need_joints", ())})
    instruction = ("Supply fresh get_joints for the listed arms and preview the proposed path first. "
                   if needed else "")
    instruction += ("Return a distinct, authorized wrist view for this feature in its mounting arm base, "
                    "or cite current evidence and reference the next authorized action. "
                    "If blocked, identify the input or decision and the alternatives ruled out. "
                    "Stationary photos, repeated computations and camera aliases are not new motion proposals.")
    request = dict(request_id=request_id, objective=objective, phase=job.get("phase"),
                   target_id=state.get("target_id"), instance_id=state.get("instance_id"),
                   scene=state.get("scene"), scene_id=state.get("scene_id"), located=state.get("located"),
                   view_recoverable=state.get("view_recoverable", False),
                   feature=state.get("feature"), missing_features=fields, count=state["count"],
                   evidence=state.get("evidence", state.get("features", [])), frames=frames,
                   run_epoch=job.get("run_epoch"), calibration=revision, epoch=epoch,
                   failed_views=state.get("views", {}), rejections=rejected, need_joints=needed,
                   original_error=state.get("original_error"), active_directives=advice,
                   instruction=instruction)
    job["viewpoint_request"] = request
    if job.get("id") and job.get("cell") and previous.get("request_id") != request_id:
        session.log.event(job["id"], "viewpoint_request", **request)
    return request


def view_request(session, job, *, failure=None):
    """Use the failed leaf even if the containing skill has already dispatched motion.

    The alternate measurement is supplemental. A pinned source, previous write,
    failed quality gate or verification condition can never be displaced here.
    """
    failure = job.get("failure", {}) if failure is None else failure
    step = failure.get("step") or failure
    if not isinstance(step, dict) or not isinstance(step.get("tool"), str):
        return
    handoff = failure.get("independent_observations", {}).get("handoff")
    if (handoff and handoff.get("requested_feature") in ("center", "location")
            and handoff.get("frame_id") == session._latest_exposures.get(handoff.get("camera"))):
        return
    origin = failure.get("origin") or {}
    name = _canonical(session, job, step["tool"])
    leaf = _canonical(session, job, origin.get("tool"))
    reason = str(failure.get("error") or ", ".join(map(str, failure.get("gaps") or ())))
    guidance = job.get("probe_guidance") or {}
    stalled = (reason == "stalled_observation" and guidance.get("view_recoverable")
               and failure.get("view_recoverable", True)
               and step.get("target_id") == guidance.get("target_id")
               and (not step.get("feature") or step["feature"] == guidance.get("feature")))
    if stalled:
        reason = guidance.get("original_error") or "missing_feature:" + (guidance.get("feature") or "location")
    target_gap = stalled or any(flag in reason for flag in ("missing_feature:", "target_occluded"))
    transient = origin.get("exception") in ("OSError", "TimeoutError", "ConnectionError")
    if (not name or name in _GRASP or leaf in _GRASP
            or (name not in _LOCALIZE and leaf not in _LOCALIZE and not target_gap)
            or (failure.get("deterministic") and not stalled) or any(flag in reason for flag in _NO_VIEW)
            or (transient and failure.get("read_attempts", 0) < 2)
            or job.get("operator_scope", {}).get("mode") == "once"
            or job.get("task", {}).get("budget", {}).get("max_read_methods", 4) < 2):
        return
    args = step.get("args", {})
    if not isinstance(args, dict):
        return
    # Camera-free task reads already use the normal alternatives loop, which
    # can satisfy and publish the original step without consulting the planner.
    if (failure.get("step") and name in ("find_object", "measure", "inspect", "capture", "capture_keyframe")
            and args.get("camera") is None and args.get("frame") is None
            and not job.get("operator_scope")):
        return
    inventory = session.cell.inventory
    try:
        roles = inventory.resolve_roles(step.get("roles"))
        bindings = {**job.get("facts", {}), "roles": roles, "task": job["task"]}
        source = _camera(failure, args, bindings)
        if not isinstance(source, str):
            return
        source = inventory.choose("camera", source)
        operator, observer = roles["operator"], roles["observer"]
        if (operator == observer or source not in inventory.candidates("camera")
                or not {operator, observer} <= set(inventory.candidates("arm"))):
            return
        target = _portable_target(name, origin, args, bindings)
        criteria = substitute(args.get("criteria"), bindings) if name in _LOCALIZE else None
    except (LookupError, ValueError, TypeError, AttributeError):
        return
    target_id = step.get("target_id") if name in _LOCALIZE or stalled else origin.get("target_id")
    feature = next(
        (part.strip().split(":", 1)[1] for part in reason.split(",") if part.strip().startswith("missing_feature:")),
        step.get("feature") or "location")
    scope = digest([target_id or target, target.get("instance_id") if isinstance(target, dict) else None,
                    feature, criteria, job["task"].get("scene"), step.get("scene"), operator,
                    session.log.latest_action(job["cell"]), session.cell.revision,
                    job.get("operator_scope", {}).get("question"),
                    [row.get("id") for row in job.get("human_advice", ()) if row.get("status") != "superseded"]])
    attempted = set(job.get("view_attempts", {}).get(scope, ()))
    # A planner revision may already have tested the complementary wrist.
    # Changing prose or camera order alone must not restart the same search.
    attempted.update(row["camera"] for row in failure.get("attempted_reads", ())
                     if isinstance(row.get("camera"), str)
                     and row.get("tool") in (leaf, "capture", "capture_keyframe"))
    search = failure.get("search") or job.get("search_recovery") or {}
    for camera in _cameras(inventory, source, operator, observer):
        if camera in attempted or camera == source:
            continue
        proposal = _steps(session, job, camera, operator, target_id, target, criteria, search)
        if not proposal:
            continue
        steps, automatic = proposal
        if step.get("scene") is not None:
            for row in steps:
                row["scene"] = step["scene"]
        return dict(source_camera=source, camera=camera, arm=operator, target_id=target_id,
                    target=target, feature=feature, reason=reason, scope=scope,
                    automatic=automatic, steps=steps,
                    instruction="Honor the latest human instructions. Inspect the available alternate evidence "
                                "first. Localize from this exposure in the operator base. Never reuse image "
                                "selections, verify a grasp, issue motion here or replace a pinned quality check. "
                                "If both wrists are occluded, a normal authorized plan may move the operator "
                                "aside or reposition a camera, then reacquire the target.")
