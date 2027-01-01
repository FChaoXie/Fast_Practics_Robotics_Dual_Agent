"""Task-local evidence counters and bounded selection from explicitly planned probes."""
import hashlib
import json
import math
import re

from harness.registry.catalog import substitute
from harness.planner.feature_progress import (decision_state, feature_state, image_region,
                                              objective, reasons, record_attempt)
from harness.validation.completion import requires_action
from harness.runtime.journal import compact
from harness.runtime.observations import current, frames_for, reference_paths, references

from harness.registry.tool_contracts import ESTIMATES, PROBES, COMPUTE

VOLATILE = {"color_device_frame_id", "depth_device_frame_id", "camera_stream_id", "keyframe_path",
            "color_device_time_s", "depth_device_time_s", "time_s", "time", "sdk_timestamp",
            "frame_id", "observation_id", "evaluations", "elapsed_ms", "stamp", "sync_id",
            "snapshot_id", "rgb", "depth"}


def digest(value):
    def data(x):
        if isinstance(x, dict):
            return {k: data(v) for k, v in x.items() if k not in VOLATILE}
        if isinstance(x, (tuple, list)):
            return [data(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(data(compact(value)), sort_keys=True).encode()).hexdigest()


def _target(step):
    """target_id links different estimation methods without passing extra kwargs to tools."""
    args = step.get("args", {})
    if step.get("target_id"):
        return step["target_id"]
    if "part" in args or "first" in args or "fixture_xy" in args:
        return {k: args[k] for k in ("part", "target", "first", "second", "fixture_xy", "masks") if k in args}
    if "target" in args or "selector" in args:
        return args.get("target", args.get("selector"))
    return {k: args[k] for k in ("lower", "upper", "roi", "component", "mask", "cloud",
                                 "uv", "pixel", "pixel_a", "pixel_b", "uv_left", "uv_right",
                                 "masks") if k in args}


def _scene(job, step):
    args = step.get("args", {})
    # Cameras can differ for an explicitly associated target. Never merge two
    # unrelated image regions from different cameras just because both are red.
    sensor = None if step.get("target_id") else [step.get("roles"), args.get("camera"), args.get("arm")]
    target = _target(step)
    if not step.get("target_id") and isinstance(target, str) and target.startswith("$"):
        actual = _lookup(job, target)
        if actual is not None:
            target = actual
    return digest([job["task"].get("scene"), step.get("scene"), target, sensor])


# Only these documented outputs justify switching methods without a new exposure.
# An arbitrary explanation or a new variable name is not a new observation.
_COMPLEMENTS = {"fit_line": "axis", "fit_plane": "normal", "fit_circle": "radius_m",
                "estimate_obb": "axes", "cloud_stats": "span", "triangulate": "ray_gap_m",
                "segment": "selected_index", "find_object": "instance_ref", "height_profile": "bins",
                "discover_regions": "regions", "inspect_image": "image_review",
                "to_world": "world_sample", "deproject": "camera_sample"}

# A viewpoint can address missing visual evidence. Do not use motion to
# compensate for invalid arguments, stale inputs or a sensor/transform failure.
_VIEW_GAPS = {"target_not_found", "target_occluded", "missing_depth", "missing_3d_point",
              "ambiguous_component", "component_not_found", "min_pixels", "min_valid_pixels",
              "min_valid_fraction", "max_spread_m", "max_error_m"}


def _view_recoverable(row, error):
    if row.get("stale") or not (row or error):
        return False
    gaps = list(row.get("gaps") or ())
    gaps.extend(reasons(error))
    return all(isinstance(gap, str) and (gap in _VIEW_GAPS or gap.startswith("missing_feature:"))
               for gap in gaps)


def _quality_gate(step):
    return (step["tool"] in ("inspect", "inspect_region", "find_object")
            and bool(step.get("args", {}).get("criteria")))


def _estimate(step):
    return step["tool"] in ESTIMATES or (bool(step.get("target_id")) and step["tool"] in
                                         ("segment", "height_profile", "discover_regions", "inspect_image"))


def _feature(step):
    default = {"segment": "mask", "inspect_image": "image"}.get(step["tool"], "center")
    return step.get("feature") or default


def _purpose(job, step):
    if scope := objective(job, step):
        return scope[0]
    target = step.get("args", {}).get("target")
    if isinstance(target, str) and target.startswith("$"):
        target = _lookup(job, target)
    instance = target.get("instance_id") if isinstance(target, dict) else None
    return digest([_scene(job, step), instance, job.get("phase"), _feature(step),
                   sorted(str(k) for k in step.get("required_features") or ())])


def _input_versions(job, step):
    versions = job.get("fact_versions", {})
    return {key: versions[key] for key in references(step.get("args", {})) if key in versions
            and not job.get("fact_nodes", {}).get(key, {}).get("frames")}


def _new_input(job, step, state):
    seen = state.get("inputs", {})
    return any(k in seen and seen[k] != version for k, version in _input_versions(job, step).items())


def _complement(job, step, state):
    field = _COMPLEMENTS.get(step["tool"])
    camera = _camera(job, step, None)
    # A failed wrapper read never inspected its nested image (v60 -> v61).
    # Only the exact field correction gets this opportunity, once.
    if (step["tool"] == "inspect_image" and state.get("image_correction")
            and step.get("args", {}).get("image") == state["image_correction"]):
        return True
    if step["tool"] == "inspect_image":
        region = image_region(job, step)
        problem = feature_state(job, step)
        if region and problem:
            return region not in problem.get("reviews", ())
    return (_new_input(job, step, state)
            or (_quality_gate(step) and "quality_passed" not in state.get("features", ()))
            or (isinstance(camera, str) and camera not in state.get("attempted_cameras", ())) or
            bool(field and field not in state.get("features", ()) and step["tool"] not in state.get("methods", ())))


def _camera(job, step, value):
    if isinstance(value, dict) and value.get("camera"):
        return value["camera"]
    args = step.get("args", {})
    frame = args.get("frame")
    if isinstance(frame, str) and frame.startswith("$"):
        frame = _lookup(job, frame)
    camera = frame.get("camera") if isinstance(frame, dict) else args.get("camera")
    if isinstance(camera, str) and camera.startswith("$"):
        return _lookup(job, camera)
    if camera:
        return camera
    # A crop or cloud is often referenced only by a variable. Resolve its original
    # camera through recorded lineage so a second real view can still add evidence.
    nodes = job.get("fact_nodes", {})
    ids = {fid for path in reference_paths(args) for fid in frames_for(nodes, path)}
    if len(ids) == 1:
        for key, node in nodes.items():
            if node.get("tool") in ("capture", "capture_keyframe") and set(node.get("frames", ())) == ids:
                source = job.get("facts", {}).get(key)
                if isinstance(source, dict):
                    return source.get("camera")


def _lookup(job, ref):
    value = job.get("facts", {})
    for part in ref[1:].split("."):
        if not isinstance(value, dict):
            return
        value = value.get(part)
    return value


def _record(job, step, value, error, epoch):
    bank = job.setdefault("observation_progress", {})
    key = _purpose(job, step)
    prior = bank.get(key, {})
    if prior.get("epoch") != epoch:
        prior = {}
    row = value.get("measurement", value) if isinstance(value, dict) else {}
    if not isinstance(row, dict):
        row = {}
    features = set(prior.get("features", ()))
    cameras = set(prior.get("cameras", ()))
    camera = _camera(job, step, row)
    attempted = set(prior.get("attempted_cameras", ()))
    views = dict(prior.get("views", {}))
    if isinstance(camera, str):
        attempted.add(camera)
        gaps = row.get("gaps") or []
        reason = (reasons(error) or [str(gaps[0]) if gaps else "observed"])[0]
        views[camera] = dict(method=step["tool"], result=reason[:80])
    located = (_located(value) and step["tool"] != "segment" and not error
               and not row.get("gaps") and not row.get("stale"))
    new = set()
    if not error and not row.get("gaps"):
        new = {k for k in _COMPLEMENTS.values() if row.get(k) is not None}
        if isinstance(row.get("selection"), dict) and row["selection"].get("selected_index") is not None:
            new.add("selected_index")
        if located:
            new.add("location")
            if step["tool"] in ("to_world", "deproject"):
                new.add(_COMPLEMENTS[step["tool"]])
        if step["tool"] == "discover_regions" and row.get("candidates"):
            new.add("regions")
        if step["tool"] == "inspect_image" and row.get("id"):
            new.add("image_review")
    better_view = bool(new and isinstance(camera, str) and camera not in cameras)
    if better_view:
        cameras.add(camera)
    # Compare fulfillment of the actual requested criteria rather than pixel
    # noise or arbitrary world-space jitter. A successful quality transition
    # only counts once for the same physical objective.
    quality = value.get("quality") if isinstance(value, dict) else None
    if (_quality_gate(step) and isinstance(quality, dict) and quality.get("ok") is True
            and not error and not row.get("gaps")):
        new.add("quality_passed")
    progress = bool(new - features) or better_view or _new_input(job, step, prior)
    count = 1 if progress else prior.get("count", 0) + 1
    state = dict(count=count, scene=_scene(job, step), purpose=key, method=step["tool"], epoch=epoch,
                 feature=_feature(step), scene_id=step.get("scene") or job["task"].get("scene"),
                 target=compact(_target(step)), target_id=step.get("target_id"), located=located,
                 gap=bool(error), view_recoverable=_view_recoverable(row, error),
                 features=sorted(features | new), cameras=sorted(cameras),
                 attempted_cameras=sorted(attempted), views=views,
                 methods=sorted(set(prior.get("methods", ())) | {step["tool"]}),
                 inputs={**prior.get("inputs", {}), **_input_versions(job, step)})
    if step["tool"] == "inspect_image" and error.startswith("KeyError: 'rgb'"):
        image = step.get("args", {}).get("image")
        if isinstance(image, str) and image.startswith("$") and "." not in image:
            state["image_correction"] = image + ".result"
    if step["tool"] == "inspect_image" and (state.get("image_correction") or prior.get("image_blocked")):
        state["image_blocked"] = True
    record_attempt(job, step, value, row, error, state)
    bank[key] = state
    return state


def observe_batch(job, step, estimates, error, *, epoch=None):
    """Nested readers of one feature within the same skill amount to one attempt."""
    grouped = {}
    for method, args, measurement, gap in estimates:
        child = dict(step, tool=method, args=args)
        grouped[_purpose(job, child)] = child, measurement, gap or error
    for child, measurement, gap in grouped.values():
        observe(job, child, measurement, gap, epoch=epoch)


def _located(value):
    m = compact(value)
    if isinstance(m, list):
        return len(m) == 3 and all(type(x) in (float, int) for x in m)
    if not isinstance(m, dict):
        return False
    if "measurement" in m:
        return _located(m["measurement"])
    if "objects" in m:
        return len(m["objects"]) == 1 and _located(m["objects"][0])
    for key, size in (("point_base_m", 3), ("point_world_m", 3), ("point_camera_m", 3),
                      ("center", 3), ("pick_xy", 2), ("delta_m", 3), ("levels_m", 2)):
        xyz = m.get(key)
        if isinstance(xyz, list) and len(xyz) == size and all(type(x) in (float, int) for x in xyz):
            return True
    return _positive(m.get("median_m")) or type(m.get("left_m")) in (float, int)


def reset(job):
    for field in ("pose_attempts", "stagnation", "probe_guidance", "viewpoint_request", "pending_probe_request"):
        job.pop(field, None)


def observe(job, step, value, error, *, writes=False, epoch=None):
    name = step["tool"]
    rejected = error.startswith("MotionCheckGap: no_feasible_candidate")
    if name in PROBES or (writes and not rejected and not error.startswith("QualityGap:")):
        reset(job)
        if name in ("probe_view", "activate_observe") and isinstance(value, dict):
            receipt = value.get("receipt") or {}
            if (value.get("frame_id") and epoch and value.get("last_action_id") == epoch
                    and receipt.get("state") == "COMPLETED" and receipt.get("action_id") == epoch):
                # Persist the new exposure's outcome separately from dispatch.
                # A receipt alone neither counts as an attempt nor closes a gap.
                camera = value.get("camera")
                result = (reasons(error) or value.get("gaps") or ["observed"])[0]
                state = dict(epoch=epoch, target_id=step.get("target_id"), located=_located(value),
                             views={camera: dict(method=name, result=result)} if camera else {})
                record_attempt(job, step, value, value, error, state)
        return
    if _estimate(step):
        state = _record(job, step, value, error, epoch)
        job.pop("probe_guidance", None)
        job["pose_attempts"] = job["stagnation"] = state
        return
    if name not in COMPUTE and not rejected and not error.startswith("QualityGap:"):
        job.pop("stagnation", None)
        return
    args = step.get("args", {})
    prior = job.get("pose_attempts", {})
    if (name in ("check_quality", "verify_view") and prior.get("count", 0) >= 2
            and prior.get("epoch") == epoch and args.get("measurement") == "$" + job.get("last", "")):
        job["stagnation"] = dict(prior, gap=bool(error))
        return
    scene = digest([_scene(job, step), args.get("measurement"), args.get("criteria")])
    current = digest([name, error or value])
    prev = job.get("stagnation", {})
    same = scene == prev.get("scene") and epoch == prev.get("epoch")
    # Pure previews and IK retain the old no-progress policy. A new feasible
    # path is progress, unlike small depth fluctuations at a fixed object.
    count = prev["count"] + 1 if same and (current == prev.get("result") or
                                         (error and prev.get("gap"))) else 1
    job["stagnation"] = dict(count=count, scene=scene, result=current, gap=bool(error), epoch=epoch,
                             target_id=step.get("target_id"), target=compact(_target(step)))


def _stalled(state):
    return not state.get("invalid") and (state.get("count", 0) >= 2 or state.get("view_exhausted"))


def _blocked_review(job, state, step):
    # A wrapper error consumes no exposure. Preserve the deterministic
    # prohibition on retrying it or aliases, with one corrected field read.
    return (step["tool"] == "inspect_image" and state.get("image_blocked")
            and not _complement(job, step, state))


def needs_revision(job, step, session):
    """Before a third duplicate, return a physical plan to R. Preserve read-only jobs."""
    if (job.get("plan_source") != "model" or job.get("quality_hold") or not _estimate(step)
            or getattr(session, "observation_only", False)):
        return False
    state = decision_state(job, step, job.get("observation_progress", {}).get(_purpose(job, step), {}))
    if ((not _stalled(state) and not _blocked_review(job, state, step)) or _complement(job, step, state)
            or state.get("epoch") != session.log.latest_action(job["cell"])):
        return False
    if requires_action(job) or step.get("probes") or job.get("probes") or job["task"].get("probes"):
        return True
    outline = " ".join(str(line) for line in job.get("reference_outline", ()))
    names = set(re.findall(r"[a-zA-Z_]\w*", outline, re.ASCII))
    names.update(s["tool"] for s in job["steps"])
    return any(n in session.catalog.specs and session.resolve(n)["writes"] for n in names)


def _planar(args):
    # Rotation about an offset marker can move the TCP in Z even with axes="xy".
    # Such a correction needs an explicit action and its own evidence.
    axes = args.get("axes", "xy")
    return (isinstance(axes, (str, list, tuple)) and bool(axes) and set(axes) <= {"x", "y"}
            and args.get("destination") is not None and _positive(args.get("max_translation_m"))
            and not args.get("target_markers") and not args.get("destination_markers")
            and all(args.get(k) is None for k in ("R_base_goal", "rotation_tolerance_rad",
                                                  "max_rotation_rad", "min_baseline_m")))


def evaluate_candidate(session, job, state, probe):
    """Return priority and physical identity. No device calls and no motion authorization here."""
    def reject(reason, status="rejected"):
        return dict(status=status, reason=reason)

    def accept(rank, key, **details):
        return dict(status="eligible", rank=rank, key=key, **details)

    if not isinstance(probe, dict):
        return reject("invalid_probe")
    if "step_ref" in probe:
        return reject("original_step_only")
    name = probe.get("tool")
    if not isinstance(name, str) or name not in PROBES or probe.get("eligible", True) is not True:
        return reject("not_an_automatic_probe")
    if job.get("tool_aliases", {}).get(name, name) != name:
        return reject("tool_substituted")
    if job.get("quality_hold") and name != "probe_view":
        return reject("quality_hold")
    if state.get("invalid"):
        return reject("refresh_observation", "needs_input")
    if session.pending_images.get(job.get("id")):
        return reject("review_pending_images", "needs_input")
    if state.get("missing_features") and name != "probe_view":
        return reject("missing_feature", "needs_input")
    if state.get("located") is False:
        # Only an independently planned wrist pose scoped to this target may
        # reacquire it. A missing position never enables alignment or contact.
        target_id = probe.get("target_id")
        if (name != "probe_view" or not isinstance(target_id, str) or not target_id.strip()
                or not state.get("view_recoverable")):
            return reject("unscoped_or_unrecoverable_view")
    for key, actual in (("target_id", state.get("target_id")), ("feature", state.get("feature")),
                        ("instance_id", state.get("instance_id")),
                        ("scene", state.get("scene_id")), ("phase", job.get("phase"))):
        if key in probe and probe[key] != actual:
            return reject(key + "_mismatch")
    args = probe.get("args", {})
    if not isinstance(args, dict):
        return reject("invalid_arguments")
    try:
        from harness.operator.directives import conflict
        from harness.planner.phase import require_action
        from harness.runtime.batch import require_observation
        from harness.runtime.plan_guard import check_inputs
        inv = session.cell.inventory
        if getattr(session, "observation_only", False) or job.get("operator_scope"):
            return reject("restricted_scope")
        if (session.log.outstanding(session.cell.id) or session.log.motion_lock(session.cell.id)
                or job.get("status") in ("PAUSED", "CANCELLED") or job.get("signal")):
            return reject("pending_receipt_or_locked")
        if state.get("epoch") != session.log.latest_action(session.cell.id):
            return reject("stale_observation", "needs_input")
        if not session.resolve(name)["bound"]:
            return reject("unavailable_tool")
        if gap := inv.dispatch_configuration_gap():
            return reject(gap)
        check_inputs(session, job, probe)
        require_observation(session, job, probe, job["facts"])
        require_action(session, job, probe)
        for key in set(references([args, probe.get("depends_on")])) - {"roles", "task"}:
            node = job.get("fact_nodes", {}).get(key, {})
            if (not current(job, key) or node.get("stale_input")
                    or node.get("observation_derived") and (node.get("epoch") != state.get("epoch")
                                                           or node.get("calibration") != session.cell.revision)):
                return reject("stale_or_missing:" + key, "needs_input")
        roles = inv.resolve_roles(probe.get("roles"))
        args = substitute(args, {**job["facts"], "roles": roles, "task": job["task"]})
        session.catalog.input_signatures[name].bind(**args)
        if (not probe.get("target_id") and state.get("target") and args.get("target")
                and state["target"] not in (args["target"], probe["args"].get("target"))):
            return reject("target_mismatch")
        if (state.get("instance_id") and isinstance(args.get("target"), dict)
                and args["target"].get("instance_id", state["instance_id"]) != state["instance_id"]):
            return reject("instance_mismatch")
        camera = inv.choose("camera", args["camera"]) if args.get("camera") else None
        if camera is not None and camera not in inv.candidates("camera"):
            return reject("unknown_camera")
        if args.get("arm") and inv.choose("arm", args["arm"]) not in inv.candidates("arm"):
            return reject("unknown_arm")
        policy_args = args
        if name == "probe_view":
            host = inv.devices[camera].get("mounted_on")
            if host not in inv.candidates("arm"):
                return reject("camera_not_mounted")
            if "arm" in probe and inv.choose("arm", probe["arm"]) != host:
                return reject("camera_host_mismatch")
            # probe_view does not accept an arm argument. Apply operator
            # directives to the actual moving arm without changing the call.
            policy_args = dict(args, arm=host, camera=camera)
        issue = conflict(session.catalog, job, name, args=policy_args, target_id=probe.get("target_id"), candidate=True)
        if issue:
            return reject(issue)
        if name == "probe_view":
            from harness.perception.active_view import pose
            from harness.planner.view_assessment import assess
            goal = pose(args["T_base_camera"])
            # Rewording the target, changing the result name or referring to the
            # same pose via another role must not repeat a physical viewpoint.
            key = digest([name, camera, goal.tolist()])
            if key in job.get("attempted_probes", ()):
                return reject("already_attempted")
            report = assess(session, job, state, host, camera, goal, args)
            if report.get("status"):
                return report
            rank = (1, 0 if report.get("relative_change") else 1, host != roles.get("observer"),
                    -(report.get("inter_arm_distance_m") or 0.), -(report.get("margin_rad") or 0.),
                    report.get("path_length_rad") or 0.)
            return accept(rank, key, **report)
        tolerance = args.get("tolerance_m")
        if name == "probe_grasp" and tolerance is None:
            from harness.motion.action_feedback import policy_for
            tolerance = policy_for(session.cell, job["task"]).get("grasp_localization_tol_m")
        if (state.get("gap") or not args.get("target") or not _positive(tolerance)
                or name != "probe_lift" and (not state.get("located") or not state.get("target"))):
            return reject("missing_target_or_tolerance", "needs_input")
        from harness.runtime.execution import Invocation
        from harness.runtime.physical_state import decision, usable
        from harness.grasp.manipulation import _grasp, _lift_path, _worker
        ctx = Invocation(session, job, "probe_selection")
        if name == "probe_alignment":
            if not _planar(args):
                return reject("unbounded_or_nonplanar")
            arm = inv.choose("arm", args.get("arm"))
            station = inv.devices[arm]
            baseline = _grasp(ctx, arm, args["target"])
            # align_objects will still check the live object, frame, contact and
            # trajectory. Never move an unassociated object merely to try XY.
            # Legacy holding decisions may be upgraded by usable(). Apply
            # any such upgrade only to a private copy while ranking choices.
            snapshot = dict(job, holding_decisions={k: dict(v) for k, v in job.get("holding_decisions", {}).items()},
                            holding_report=dict(job.get("holding_report") or {}),
                            operator_update=dict(job.get("operator_update") or {}))
            if not (compact(args["target"]) in station.get("rigid_markers", ())
                    or station.get("held_target_feedback") is True
                    or baseline and (usable(session, snapshot, arm)
                                     or baseline.get("candidate") and baseline.get("lift"))):
                return reject("missing_holding_association", "needs_input")
            key = digest([name, arm, args["target"], args["destination"],
                          sorted(set(args.get("axes", "xy"))), args.get("offset_m", [0, 0, 0])])
            return accept((0, args["max_translation_m"]), key, arm=arm, camera=camera)
        arm = _worker(ctx, args.get("arm"))
        baseline = _grasp(ctx, arm)
        # A queued lift after an accepted closure only republishes that
        # decision. It cannot supply new motion or evidence for E.
        if decision(job, arm) or _lift_path(ctx, arm, baseline):
            return reject("grasp_already_decided")
        # Deduplicate trials within a grasp, not for the entire task. A
        # verified release starts a new cycle even for the same object.
        release = job.get("released_grasps", {}).get(arm, {}).get("release_action_id")
        identity = [name, arm, args["target"]]
        key = digest([*identity, release] if release else identity)
        if name == "probe_grasp":
            if not baseline.get("candidate") and "grasp_rotation" not in baseline:
                return accept((3, 0), key, arm=arm, camera=camera)
        elif (baseline.get("candidate") is True and baseline.get("target") == args["target"]
              and "lift" not in baseline and _positive(args.get("lift_m"))):
            return accept((3, 0), key, arm=arm, camera=camera)
        return reject("grasp_prerequisite")
    except (LookupError, ValueError, TypeError, AttributeError, ArithmeticError) as exc:
        reason = str(exc)[:180] or type(exc).__name__
        needs = isinstance(exc, LookupError) or reason.startswith(("missing_condition", "missing_feature:"))
        return reject(reason, "needs_input" if needs else "rejected")


def eligible(session, job, state, probe):
    return evaluate_candidate(session, job, state, probe)["status"] == "eligible"


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def schedule_requested(session, job, request, index):
    """Resolve R's deferred proposals after their declared dependencies, before replan.

    A step_ref is evaluated by the original step only. This path cannot move
    a step across an unfinished read, a condition, or another physical action.
    """
    options = job.get("probes") or []
    request = request or {}
    stage = job.get("phase_contract") or {}
    state = dict(job.get("pose_attempts") or {})
    focus = {k: request.get(k) or stage.get(k) or state.get(k) for k in ("target_id", "feature", "instance_id")}
    if not request and not state and not stage and options and all(
            isinstance(p, dict) and p.get("tool") == "probe_view" for p in options):
        # On a first-turn, view-only proposal R must identify a single objective.
        for field in ("target_id", "feature"):
            if all(p.get(field) == options[0].get(field) for p in options):
                focus[field] = options[0].get(field)
    if any(state.get(k) and state[k] != v for k, v in focus.items()):
        state = {}
    epoch = session.log.latest_action(session.cell.id)
    state.update(focus)
    state.update(epoch=request.get("epoch", state.get("epoch", epoch)),
                 scene=request.get("scene", state.get("scene", digest(focus))),
                 scene_id=request.get("scene_id", state.get("scene_id")),
                 count=request.get("count", state.get("count", 0)))
    if request:
        state.update(missing_features=request.get("missing_features", []),
                     view_recoverable=request.get("view_recoverable", True),
                     refresh_required=request.get("refresh_required", False),
                     located=request.get("located", state.get("located", False)))
    elif not state.get("purpose"):
        # No preceding estimate. Only an explicit, independently positioned
        # wrist observation can be considered. Never invent a grasp baseline.
        state.update(located=False, view_recoverable=True)
    guidance = job["probe_guidance"] = dict(focus, count=state["count"], located=state.get("located"),
                                           instruction="Reassess the supplied candidate and its prerequisites.")
    reason = None
    if (request.get("run_epoch", job.get("run_epoch")) != job.get("run_epoch")
            or request.get("calibration", session.cell.revision) != session.cell.revision
            or state.get("epoch") != epoch or request.get("phase", job.get("phase")) != job.get("phase")):
        reason = "stale_request"
    elif (job.get("plan_source") == "operator" or job.get("operator_scope") or job.get("reobserve")
          or getattr(session, "observation_only", False)):
        reason = "restricted_scope"
    elif (not 0 <= index <= len(job["steps"])
          or index < len(job["steps"]) and job["steps"][index]["tool"] != "replan"):
        reason = "pending_step"
    elif any(isinstance(p, dict) and "step_ref" in p for p in options):
        reason = "original_step_only"
    elif not focus["target_id"] or not focus["feature"]:
        reason = "missing_observation_objective"
    if reason:
        guidance["rejections"] = [dict(status="rejected", reason=reason)]
        return
    return _select(session, job, options, state, index, retry=False, requested=True)


def schedule(job, step, index, *, retry=False, session=None, before_repeat=False):
    state = (job.get("observation_progress", {}).get(_purpose(job, step), {}) if before_repeat
             else job.get("stagnation", {}))
    state = decision_state(job, step, state)
    if not _stalled(state):
        if before_repeat and _blocked_review(job, state, step):
            job["probe_guidance"] = dict(count=state["count"], target_id=state.get("target_id"),
                                         feature=state.get("feature"), view_recoverable=False,
                                         instruction="Refresh the image input before another review.")
        return
    if not retry and index < len(job["steps"]):
        upcoming = job["steps"][index]
        # Preserve explicit actions (including stop), safety checks, independent
        # evidence and the original quality gate. Only preempt redundant reads
        # of this same objective or a request for another planning round.
        if upcoming["tool"] != "replan" and (
                not _estimate(upcoming) or state.get("purpose") != _purpose(job, upcoming)
                or _complement(job, upcoming, state)):
            return
    blocked = session and (session.log.outstanding(session.cell.id) or session.log.motion_lock(session.cell.id))
    stale = session and state.get("epoch") != session.log.latest_action(session.cell.id)
    alternate = None
    if not blocked and session and retry:
        from harness.resilience.viewpoint import view_request
        alternate = view_request(session, job)
    alternatives = []
    if session and not blocked:
        from harness.resilience.viewpoint import stationary_candidates
        alternatives = stationary_candidates(session, job, state)
    if blocked:
        instruction = "Resolve the pending receipt or motion lock before issuing another command."
    elif stale:
        instruction = "Refresh this observation after the latest command before selecting any probe."
    elif alternate:
        instruction = alternate["instruction"]
    elif state.get("located") is False:
        instruction = ("Use the permitted stationary alternatives for localization in the operator base. "
                       if alternatives else
                       "No new permitted stationary view. Change the search region or reference. ")
        instruction += ("Without localization do not make contact. For a visibility gap, authorize a probe_view "
                        "with this target_id and an independent wrist pose. Keep all motion checks. "
                        "Never use a view change to confirm a grasp.")
    elif job.get("quality_hold"):
        instruction = "Propose only a constrained probe_view candidate, then repeat the measurement under the original criteria."
    else:
        instruction = ("Return a short executable plan for this stage. If evidence suffices, take the next "
                       "authorized action. Otherwise prefer a wrist probe_view with T_base_camera or an XY-only "
                       "probe_alignment with max_translation_m, then remeasure. A test lift needs a grasp baseline "
                       "for the same arm and target. Confirm orientation before insertion.")
    job["probe_guidance"] = dict(count=state["count"], target=state.get("target"), method=state.get("method"),
                                 target_id=state.get("target_id"), feature=state.get("feature"),
                                 located=state.get("located"), instruction=instruction,
                                 missing_features=state.get("missing_features", []),
                                 original_error=state.get("original_error"),
                                 view_recoverable=state.get("view_recoverable", False),
                                 alternatives=alternatives, views=state.get("views", {}))
    # An explicitly empty list withdraws broader candidates for this scope.
    options = step.get("probes", job.get("probes", job["task"].get("probes", [])))
    if (not session or blocked or stale or not isinstance(options, list)
            or job.get("plan_source") == "operator" or job.get("operator_scope")
            or job.get("status") in ("PAUSED", "CANCELLED") or job.get("reobserve")):
        return
    # A third measurement followed by a planned motion or a safety check
    # must not cause that motion to be performed twice or before its gate.
    if not retry:
        for remaining in job["steps"][index:]:
            if _estimate(remaining):
                continue
            if remaining["tool"] != "replan":
                return
            break
    return _select(session, job, options, state, index, retry=retry)


def _select(session, job, options, state, index, *, retry, requested=False):
    tried = job.get("attempted_probes", [])
    choices, rejected = [], []
    for i, probe in enumerate(options):
        candidate = evaluate_candidate(session, job, state, probe)
        identity = probe.get("candidate_id", i) if isinstance(probe, dict) else i
        candidate["candidate_id"] = identity
        if candidate["status"] != "eligible":
            rejected.append(candidate)
            continue
        key = candidate["key"]
        legacy = digest([state["scene"], probe["tool"], probe.get("args"), probe.get("roles")])
        if key not in tried and legacy not in tried:
            choices.append((candidate, probe))
        else:
            rejected.append(dict(candidate_id=identity, status="rejected", reason="already_attempted"))
    if choices:
        decision, probe = min(choices, key=lambda item: item[0]["rank"])
        key = decision["key"]
        tried = job["attempted_probes"] = [*tried, key]
        paths = job.get("paths", {})
        # Preserve pre-existing receipt ownership even when insertion precedes
        # the failed step. A retry must never accidentally own a probe's receipt.
        new_paths = {str(i+(i >= index)): paths.get(str(i), f"v{job['version']}/{i}")
                     for i in range(len(job["steps"]))}
        new_paths[str(index)] = f"v{job['version']}/probe-{len(tried)}"
        job["paths"] = new_paths
        inserted = dict(probe, local_probe=True)
        inserted.setdefault("as", "last_probe")
        job["steps"].insert(index, inserted)
        reset(job)
        return {"probe": probe["tool"], "scene": state["scene"], "attempts": state["count"],
                "candidate_id": decision["candidate_id"], "phase": job.get("phase"),
                "target_id": state.get("target_id"), "feature": state.get("feature"),
                "camera": decision.get("camera"), "decision": decision, "alternatives": rejected,
                "retry_original": retry, "path": new_paths[str(index)]}
    from harness.resilience.viewpoint import request_motion_plan
    guidance = job["probe_guidance"]
    guidance["rejections"] = rejected
    if session.pending_images.get(job.get("id")):
        guidance["instruction"] = "Review the pending images before selecting a physical action."
    elif not requested and (request := request_motion_plan(session, job, state, rejected)):
        guidance.update(request_id=request["request_id"], instruction=request["instruction"])
