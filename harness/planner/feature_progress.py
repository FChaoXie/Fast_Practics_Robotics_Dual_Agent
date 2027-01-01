"""A durable problem ledger, separate from transient methods and geometry."""
from __future__ import annotations

import re

from harness.runtime.journal import compact
from harness.runtime.observations import frames_for, reference_paths


def reasons(error):
    """Normalize exception wrappers while retaining the original error in the ledger."""
    if not error:
        return []
    message = re.sub(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Gap):\s*", "", str(error))
    return [part.strip(" '") for part in message.split(",") if part.strip()]


def objective(job, step):
    """A sensor, a plan revision or an action ID is not an objective identity."""
    from harness.planner.exploration import _feature, _lookup, _target, digest
    contract = job.get("phase_contract") or {}
    if (contract.get("target_id") != step.get("target_id") or not step.get("target_id")
            or step.get("feature") and contract.get("feature") not in (None, step["feature"])):
        contract = {}
    feature = step.get("feature") or contract.get("feature")
    required = step.get("required_features") or contract.get("required_features") or ()
    if not feature and not required:
        # Legacy plans without a named objective retain their method-level counter.
        return
    if not isinstance(required, (list, tuple)) or feature and not isinstance(feature, str):
        return
    fields = sorted({k for k in required if isinstance(k, str) and k})
    feature = feature or (fields[0] if fields else _feature(step))
    target = step.get("args", {}).get("target")
    if isinstance(target, str) and target.startswith("$"):
        target = _lookup(job, target)
    instance = target.get("instance_id") if isinstance(target, dict) else None
    instance = instance or step.get("instance_id") or contract.get("instance_id")
    version = contract.get("criteria_version", job.get("criteria_version"))
    identity = step.get("target_id") or instance or target or _target(step)
    key = digest([job.get("id"), job.get("phase"), instance, identity,
                  feature, fields, version, step.get("scene") or job["task"].get("scene")])
    return key, instance, feature, (fields or [feature])


def feature_state(job, step):
    scope = objective(job, step)
    return job.get("feature_progress", {}).get(scope[0], {}) if scope else {}


def exposures(job, step, row=None):
    nodes = job.get("fact_nodes", {})
    ids = {str(fid) for path in reference_paths(step.get("args", {})) for fid in frames_for(nodes, path)}
    for value in [row, *step.get("args", {}).values()]:
        if isinstance(value, dict):
            if value.get("frame_id"):
                ids.add(str(value["frame_id"]))
            for frame in value.get("source_frames") or ():
                if isinstance(frame, dict) and frame.get("frame_id"):
                    ids.add(str(frame["frame_id"]))
    return sorted(ids)


def image_region(job, step, row=None):
    """An alias or a resize of the same crop is not a new review opportunity."""
    from harness.planner.exploration import _lookup, digest
    ids = exposures(job, step, row)
    if ids:
        crop = step.get("args", {}).get("crop_xyxy")
        if isinstance(crop, str) and crop.startswith("$"):
            crop = _lookup(job, crop)
        return digest([ids, crop])


def _present(value):
    value = compact(value)
    if isinstance(value, (list, dict)):
        return bool(value) and all(_present(v) for v in (value.values() if isinstance(value, dict) else value))
    return value is not None and value is not False and value != ""


def record_attempt(job, step, value, row, error, state):
    scope = objective(job, step)
    if not scope:
        return
    key, instance, feature, required = scope
    bank = job.setdefault("feature_progress", {})
    prior = bank.get(key, {})
    frames = exposures(job, step, row)
    # Same-frame derivatives and nested readers cannot manufacture independent trials.
    epoch = [job.get("run_epoch"), state["epoch"], row.get("calibration_version")]
    old_epoch = prior.get("epoch", [])
    same_scene = (old_epoch[:2] == epoch[:2] and
                  (not old_epoch[-1] or not epoch[-1] or old_epoch[-1] == epoch[-1]))
    trials = list(prior.get("exposures", ())) if same_scene else []
    duplicate = bool(frames) and all(fid in trials for fid in frames)
    gaps = reasons(error) or list(row.get("gaps") or ())
    wrong_action = ("last_action_id" in row and (row["last_action_id"] or None) != (state["epoch"] or None))
    invalid = row.get("stale") or wrong_action or any(
        x.startswith(("stale_", "mixed_frame", "missing_dependency", "missing_condition",
                      "missing_intrinsics", "missing_extrinsics", "box_frame_changed", "invalid_",
                      "missing_new_frame"))
        for x in gaps if isinstance(x, str))
    obstructed = row.get("target_visible") is False or row.get("occluded") is True
    exhausted = bool(frames and (row.get("view_exhausted") is True or (
        row.get("target_visible") is False and row.get("occluded") is True)))
    quality = value.get("quality") if isinstance(value, dict) else None
    quality_ok = quality.get("ok") if isinstance(quality, dict) else None
    valid = not invalid and not obstructed and quality_ok is not False and all(
        isinstance(g, str) and g.startswith("missing_feature:") for g in gaps)
    missing = {g.partition(":")[2] for g in gaps if isinstance(g, str) and g.startswith("missing_feature:")}
    fields = []
    if valid and frames and step["tool"] not in ("to_world", "deproject", "inspect_image"):
        # A plane centre or an unsigned line cannot close an unrelated feature.
        for field in required:
            if field in missing:
                continue
            if any(isinstance(r, dict) and _present(r.get(field))
                   for r in (value, row)):
                fields.append(field)
            elif field in ("center", "location") and state["located"]:
                fields.append(field)
    if duplicate and frames == prior.get("frames") and valid:
        # Only combine same-exposure results. An unrelated calculation on the
        # same input cannot invalidate a still-current completed measurement.
        fields = sorted((set(fields) | set(prior.get("evidence", ()))) - missing)
    satisfied = len(fields) == len(required) and not gaps
    previous = set(prior.get("contributed", ()))
    hypotheses = row.get("remaining_hypotheses") if valid and frames else None
    narrowed = False
    if (isinstance(hypotheses, list) and hypotheses
            and all(isinstance(x, str) and x for x in hypotheses)):
        narrowed = set(hypotheses) < set(prior.get("hypotheses", ()))
    else:
        hypotheses = prior.get("hypotheses", [])
    count = prior.get("count", 0)
    passed = quality_ok is True and bool(step.get("args", {}).get("criteria")) and valid and bool(frames)
    improved = bool(set(fields) - previous or narrowed or passed and not prior.get("quality_passed"))
    if satisfied or improved:
        count = 0
    elif frames and not invalid and not duplicate:
        count += 1
    if satisfied or improved or invalid:
        for field in ("viewpoint_request", "pending_probe_request"):
            if job.get(field, {}).get("objective") == key:
                job.pop(field, None)
    if not invalid:
        trials.extend(fid for fid in frames if fid not in trials)
    reviews = list(prior.get("reviews", ())) if same_scene else []
    if step["tool"] == "inspect_image" and not error:
        region = image_region(job, step, row)
        if region and region not in reviews:
            reviews.append(region)
    views = dict(prior.get("views", {}))
    views.update(state["views"])
    camera = row.get("camera")
    if isinstance(camera, str) and camera in views and frames and not invalid:
        # Report measured poses only. The requested goal need not have been reached.
        views[camera] = dict(views[camera], frames=frames, missing_features=sorted(set(required) - set(fields)))
        if row.get("T_base_camera") is not None and row.get("arm"):
            views[camera].update(arm=row["arm"], T_base_camera=compact(row["T_base_camera"]))
        state["views"][camera] = views[camera]
    original = "" if satisfied else (str(error) if error and error != "stalled_observation"
                                      else prior.get("original_error", ""))
    progress = dict(feature=feature, target_id=state["target_id"], instance_id=instance,
                    phase=job.get("phase"), count=count, epoch=epoch,
                    exposures=trials[-64:], reviews=reviews[-64:], evidence=fields,
                    contributed=sorted(previous | set(fields)), quality_passed=bool(passed or prior.get("quality_passed")),
                    missing_features=sorted(set(required) - set(fields)), hypotheses=hypotheses,
                    original_error=original[:300], views=views, satisfied=satisfied,
                    invalid=bool(invalid), view_exhausted=exhausted and not satisfied,
                    frames=frames, method=step["tool"])
    bank[key] = progress
    state.update(objective=key, feature_count=count, feature=feature, instance_id=instance,
                 feature_ready=satisfied, missing_features=progress["missing_features"],
                 original_error=progress["original_error"], invalid=progress["invalid"],
                 view_exhausted=progress["view_exhausted"])


def decision_state(job, step, state):
    """Project the feature counter without modifying legacy diagnostics."""
    if not state.get("objective"):
        return state
    problem = job.get("feature_progress", {}).get(state["objective"])
    if not problem:
        return state
    return dict(state, count=problem["count"], views=problem["views"],
                evidence=problem["evidence"], frames=problem["frames"],
                feature_ready=problem["satisfied"], missing_features=problem["missing_features"],
                invalid=problem["invalid"], view_exhausted=problem.get("view_exhausted", False))
