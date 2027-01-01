"""Local observations and view selection with optional, policy-bound identity review."""
from __future__ import annotations

from uuid import uuid4

import numpy as np

from harness.perception import geometry, vision
from harness.motion.action_feedback import MotionCheckGap
from harness.runtime.execution import Invocation, NotDispatched
from harness.runtime.journal import ActionReceipt, Unresolved, action_values, compact, same_action_value
from harness.resilience.search_recovery import prepare_regions, recover_region


def pose(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], (0, 0, 0, 1))
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3))
            or np.linalg.det(matrix[:3, :3]) <= 0):
        raise ValueError("Expected a finite rigid pose")
    return matrix.copy()


def xyz(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected a finite xyz vector in metres")
    return p


def options(**values):
    return {k: v for k, v in values.items() if v is not None}


class Stages:
    """Stable paths for writes, even when the number of sensing calls changes on resume."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.record = ctx.job.setdefault("manipulation", {}).setdefault(ctx.path, {})
        self.stamps = ctx.job.setdefault("stage_inputs", {}).setdefault(ctx.path, {})

    def _stamp(self):
        from harness.runtime.observations import references
        job = self.ctx.job
        steps, position = job.get("steps", ()), job.get("position", 0)
        step = steps[position] if position < len(steps) else {}
        versions = job.get("fact_versions", {})
        return dict(run_epoch=job.get("run_epoch"), calibration=self.ctx.cell.revision,
                    action=self.ctx.session.log.latest_action(job["cell"]),
                    versions={k: versions.get(k) for k in references(step) if k not in ("roles", "task")})

    def _sent(self, name):
        log, job_id = self.ctx.session.log, self.ctx.job["id"]
        prefix = self.ctx.path + "." + name
        return log.has_receipt(job_id, prefix) or log.has_dispatched_child(job_id, prefix)

    def remember(self, name, value):
        self.record[name] = compact(value)
        self.stamps[name] = self._stamp()
        self.ctx.session._checkpoint(self.ctx.job)
        return value

    def once(self, name, fn):
        if name in self.record:
            if self._sent(name) or self.stamps.get(name) == self._stamp():
                return self.record[name]
            self.record.pop(name)
            self.stamps.pop(name, None)
        result = fn()
        if not result.get("gaps"):
            self.remember(name, result)
        return result

    def before(self, name, write, fn):
        """Refresh a prerequisite on re-entry until its associated write has been sent.

        After dispatch the old sample is a historical baseline. It cannot be replaced
        with a reading taken after the motion it was meant to measure.
        """
        if name in self.record:
            if write in self.record or self._sent(write):
                return self.record[name]
            self.record.pop(name)
            self.record.pop(write + "_intent", None)
        return self.once(name, fn)

    def call(self, name, tool, **args):
        branch = Invocation(self.ctx.session, self.ctx.job, self.ctx.path + "." + name)
        return branch.call(tool, **args)

    def write(self, name, tool, **args):
        intent = self.record.get(name + "_intent")
        if (intent is not None and name not in self.record and not self._sent(name)
                and self.stamps.get(name + "_intent") != self._stamp()):
            self.record.pop(name + "_intent")
            intent = None
        proposed = action_values(dict(tool=tool, args=args, calibration=self.ctx.cell.revision))
        if intent is not None and not same_action_value(intent, proposed):
            raise ValueError(f"Changed arguments or calibration for stage: {name}")
        if name in self.record:
            return self.record[name]
        # Freeze the absolute target before dispatch. Resume after an uncertain send
        # must reuse that exact request and its action path, even for relative probes.
        if intent is None:
            intent = self.remember(name + "_intent", proposed)
        result = self.call(name, intent["tool"], **intent["args"])
        if result.get("state") in ("IN_FLIGHT", "PENDING", "UNKNOWN"):
            raise Unresolved(ActionReceipt(**{k: result[k] for k in
                                              ("action_id", "job_id", "path", "state", "details")}))
        if result.get("state") != "COMPLETED" or result.get("gaps"):
            raise LookupError(result.get("gaps") or "motion_not_completed")
        return self.remember(name, result)


def _instances(ctx):
    if ctx.path.startswith("direct"):
        return ctx.session.__dict__.setdefault("_direct_instances", {})
    return ctx.job.setdefault("visual_instances", {})


def _reference_camera(frame, arm=None):
    """T_reference_camera for either a stationary object or one carried by the TCP."""
    if arm is None:
        return pose(frame["T_world_camera"])
    if frame.get("arm") != arm:
        raise ValueError("The camera observation must include the carrying arm")
    return np.linalg.solve(pose(frame["T_base_tcp"]), pose(frame["T_base_camera"]))


def _footprint(frame, bbox, z):
    x, y, w, h = bbox
    return np.asarray([[*vision.deproject([u, v], z, frame["K"], frame.get("D")), 1.]
                       for u in (x, x+w-1) for v in (y, y+h-1)])


def _exposure(frame):
    keys = ("camera", "frame_id", "camera_stream_id", "color_device_frame_id", "depth_device_frame_id",
            "color_device_time_s", "depth_device_time_s")
    return {k: frame.get(k) for k in keys}


def _same_mask(mask, box, prior):
    """Require overlapping prompts as well as near-identical measured silhouettes."""
    first_box, second_box = box, prior["box"]
    if any(max(first_box[i], second_box[i]) >= min(first_box[i+2], second_box[i+2]) for i in (0, 1)):
        return False
    if mask.shape != prior["shape"]:
        return False
    # Keep only packed masks for this exposure, including for high-resolution cameras.
    previous = np.unpackbits(prior["bits"], count=mask.size).reshape(mask.shape)
    common = int(np.count_nonzero(mask & previous))
    union = int(np.count_nonzero(mask | previous))
    return bool(common and common >= .90 * union)


def register_instance(ctx, frame, result, threshold):
    """Store a measured footprint, not a transferable pixel box or segmentation index."""
    mask = result.get("selected_mask")
    if (ctx is None or mask is None or result.get("gaps") or not result.get("box_xyxy")
            or not frame.get("frame_id") or not frame.get("camera") or frame.get("gaps")
            or frame.get("pose_source") == "supplied_snapshot"
            or frame.get("calibration_version") != ctx.cell.revision
            or frame.get("last_action_id") != (ctx.session.log.latest_action(ctx.cell.id) or "")
            or any(frame.get(k) is None for k in ("depth", "K", "T_world_camera"))):
        return
    latest = ctx.session._latest_exposures.get(frame["camera"])
    if latest and latest != frame["frame_id"]:
        return
    z = vision.depth_stats(frame["depth"], mask)["median_m"]
    if z is None:
        return
    points = _footprint(frame, result["selected_object"]["bbox_px"], z) @ _reference_camera(frame).T
    scope = ctx.search_scope or {}
    tid = scope.get("target_id")
    feature = scope.get("feature", "center")
    records = _instances(ctx)
    # Pixel associations live only in memory and only for a single actual exposure.
    # The stable identity and observation version survive checkpoints without the mask.
    caches = ctx.session.__dict__.setdefault("_instance_masks", {})
    camera = frame["camera"]
    exposure = _exposure(frame)
    if caches.get(camera, {}).get("exposure") != exposure:
        caches[camera] = dict(exposure=exposure, masks={})
    masks = caches[camera]["masks"]
    matches = []
    for token, prior in masks.items():
        row = records.get(token)
        if (not row or row.get("arm") or row.get("points") is None or row.get("calibration") != ctx.cell.revision
                or row.get("target_id") != tid or row.get("feature", "center") != feature
                or row.get("scene") != scope.get("scene")
                or not tid and row["target"] != result["target"]
                or _exposure(row) != exposure or not _same_mask(mask, result["box_xyxy"], prior)):
            continue
        # Check measured footprint and depth in addition to silhouette overlap.
        # Allow two projected pixels of boundary variation at the measured depth.
        pitch = z / min(frame["K"][0][0], frame["K"][1][1])
        if np.max(np.linalg.norm(points[:, :3] - np.asarray(row["points"])[:, :3], axis=1)) <= 2 * pitch:
            matches.append(token)
    if len(matches) == 1:
        token = matches[0]
        row = records[token]
        row["observation_version"] = row.get("observation_version", 1) + 1
        result.update(instance_ref=dict(instance_id=token, target=row["target"]),
                      instance_version=row["observation_version"])
        return
    if matches:
        result.update(gaps=["ambiguous_instance"], selection_status="ambiguous", selected_mask=None,
                      selected_object=None, selection=dict(result["selection"], selected_index=None,
                                                           reason="ambiguous_instance"))
        return
    token = uuid4().hex
    from harness.perception.instance_recovery import appearance
    descriptor = appearance(frame, mask)
    records[token] = dict(target=result["target"], points=points.tolist(), arm=None, target_id=tid,
                          observation_version=1, feature=feature, scene=scope.get("scene"),
                          appearances={camera: descriptor} if descriptor else {},
                          threshold=threshold, calibration=ctx.cell.revision, **exposure)
    masks[token] = dict(shape=mask.shape, bits=np.packbits(mask), box=tuple(result["box_xyxy"]))
    result["instance_version"] = 1
    result["instance_ref"] = dict(instance_id=token, target=result["target"])


def _instance(ctx, target):
    if not isinstance(target, dict) or "instance_id" not in target:
        return
    row = _instances(ctx).get(target["instance_id"])
    if (not row or row["calibration"] != ctx.cell.revision
            or target != dict(instance_id=target["instance_id"], target=row["target"])):
        raise ValueError("Unknown or changed instance_ref. Restore the original identity and calibration.")
    return row


def bind_instance(ctx, target, measurement, arm):
    """Change the tracking frame only when a grasp or release was actually observed."""
    row = _instance(ctx, target)
    if row is None:
        return
    points = measurement.get("instance_points_camera")
    if points is None:
        if (measurement.get("position_only") and measurement.get("instance_ref") == target
                and not measurement.get("gaps") and measurement.get("point_camera_m") is not None):
            # A centre can localize the target but cannot describe new silhouette corners.
            # On a change of reference frame retire the old projection, keeping identity.
            if row.get("arm") != arm:
                row.pop("last_exposure", None)
                row.update(arm=arm, points=None, **_exposure(measurement))
            return
        raise ValueError("Missing measured instance footprint")
    row.pop("last_exposure", None)
    row.update(arm=arm, points=(np.asarray(points) @ _reference_camera(measurement, arm).T).tolist(),
               **_exposure(measurement))


def _fresh_projection(row, frame):
    """Permit a counter reset only for projecting a stored footprint onto a new stream."""
    previous = row.get("last_exposure", row)
    if frame.get("frame_id") in (None, "", row["frame_id"], previous["frame_id"]):
        return False
    if previous["camera"] != frame.get("camera"):
        return True  # Different cameras do not share counters.
    stream = frame.get("camera_stream_id")
    if not stream or stream == previous.get("camera_stream_id"):
        return fresh(previous, frame)
    # A legacy checkpoint may lack a stream ID. A changed UUID or a later
    # host receive time alone cannot prove a new RGB-D exposure.
    directions = []
    for role in ("color", "depth"):
        index, stamp = role + "_device_frame_id", role + "_device_time_s"
        a, b = previous.get(index), frame.get(index)
        start, end = previous.get(stamp), frame.get(stamp)
        if (type(a) is not int or type(b) is not int or min(a, b) < 0 or a == b
                or any(type(t) not in (int, float) or not np.isfinite(t) for t in (start, end))
                or not 0 <= start < end):
            return False
        directions.append(b > a)
    return directions[0] == directions[1]


def _project_instance(frame, row):
    if (not _fresh_projection(row, frame)
            or frame.get("calibration_version") != row["calibration"]
            or frame.get("K") is None or frame.get("depth") is None or row.get("points") is None):
        return
    try:
        points = np.linalg.solve(_reference_camera(frame, row["arm"]), np.asarray(row["points"]).T).T
    except (KeyError, ValueError, np.linalg.LinAlgError):
        return
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        return
    uv = np.asarray([vision.project(p[:3], frame["K"], frame.get("D")) for p in points])
    size = frame["rgb"].shape[1::-1]
    if not np.isfinite(uv).all():
        return
    lo = np.maximum(0, np.floor(uv.min(axis=0)))
    hi = np.minimum(size, np.ceil(uv.max(axis=0)) + 1)
    if np.any(lo >= hi):
        return
    return np.r_[lo, hi].astype(int).tolist()


def _measurement(ctx, frame, target, *, track=False):
    reference = _instance(ctx, target)
    if reference is not None:
        box = _project_instance(frame, reference)
        if box is None:
            if not _fresh_projection(reference, frame):
                reason = "stale_exposure"
            elif frame.get("K") is None or frame.get("depth") is None:
                reason = "missing_rgbd_geometry"
            elif reference.get("points") is None:
                reason = "missing_footprint"
            else:
                reason = "projection_unavailable"
            if reason in ("stale_exposure", "missing_rgbd_geometry"):
                return dict(gaps=["instance_relocalization_required"], projection_reason=reason)
        from harness.perception.instance_recovery import match_instance
        existing = set(_instances(ctx))
        seg = match_instance(ctx, frame, target, reference, box)
        if box is None and seg.get("gaps"):
            return dict(gaps=["instance_relocalization_required"], projection_reason=reason)
    elif isinstance(target, dict):
        if "box_xyxy" in target or "instance_ref" in target or "selected_mask" in target:
            raise ValueError("Segment the original RGB-D frame with box_xyxy and pass $seg.instance_ref. "
                             "Do not reuse an old pixel box or mask on a new capture.")
        from harness.operator.directives import conflict
        if issue := conflict(ctx.session.catalog, ctx.job, "measure_region", args=dict(frame=frame, **target),
                             target_id=(ctx.search_scope or {}).get("target_id")):
            raise ValueError(issue)
        if track and target.keys() <= {"lower", "upper", "roi", "component"}:
            result = vision._region(frame, **target, track=True)
        else:
            result = vision.measure_region(frame, **target)
        recover_region(ctx, frame, target, result)
        return result
    elif not isinstance(target, str) or not target.strip():
        raise ValueError("Use a target selector or a nonempty object description")
    else:
        seg = ctx.call("segment", frame=frame, target=target)
    if reference is not None and "instance_ref" in seg:
        # This internal observation updates the caller's existing track.
        token = seg["instance_ref"]["instance_id"]
        # Never delete an independent association that predated this internal read.
        child = _instances(ctx).get(token) if token in existing else _instances(ctx).pop(token, None)
        if child and not seg.get("gaps"):
            for camera, description in child.get("appearances", {}).items():
                reference.setdefault("appearances", {}).setdefault(camera, description)
    selection = seg.get("selection", {})
    chosen = selection.get("selected_index", 0 if len(seg.get("masks", [])) == 1 else None)
    if seg.get("gaps") or chosen is None:
        return dict(gaps=seg.get("gaps") or ["ambiguous_instance"], selection=selection,
                    attempts=seg.get("attempts", []), **options(primary_gaps=seg.get("primary_gaps")))
    mask = seg["masks"][chosen]
    stats = dict(vision.mask_stats(mask), selection=selection)
    stats.update(vision.depth_stats(frame.get("depth"), mask), gaps=[])
    points = vision.point_cloud(frame, mask)
    if len(points):
        stats["point_camera_m"] = np.median(points, axis=0).tolist()
        if track:
            vision._add_tracking_features(stats, frame, mask)
        if reference is not None:
            stats["instance_points_camera"] = _footprint(frame, stats["bbox_px"], stats["median_m"]).tolist()
            stats["prompt_box_xyxy"] = box
            stats["source_frame_id"] = reference["frame_id"]
            if frame.get("camera_stream_id") and frame["camera"] == reference["camera"]:
                # Keep the original geometry and source frame. Repeated reads
                # must now advance relative to this pipeline's latest sample.
                reference["last_exposure"] = _exposure(frame)
    else:
        stats["gaps"].append("missing_sensor_point")
    return stats


def measure(ctx, frame, target, criteria=None, *, track=False, position_only=False,
            measured=None, evidence_limits=None):
    if frame.get("gaps"):
        return dict(gaps=frame["gaps"], camera=frame.get("camera"))
    reference = _instance(ctx, target)
    m, context = None, {}
    if position_only and measured is None:
        from harness.perception.measurement_evidence import handoff
        previous = handoff(ctx, target, frame.get("camera"), frame.get("arm"), criteria, frame=frame)
        if previous:
            return previous
    if position_only and reference is not None and _fresh_projection(reference, frame):
        from harness.perception.instance_recovery import segment_policy
        from harness.perception.measurement_evidence import candidates, choose
        limits = evidence_limits or {}
        if measured is None:
            _, measured = candidates(ctx, target, reference, (), limits, frame, None, None, criteria)
        if measured:
            box = _project_instance(frame, reference)
            _, _, required = segment_policy(ctx, frame, reference, box)
            if not required:
                m = choose(ctx, frame, target, reference, box, measured, limits)
    if m is None:
        # Skip even the optional proposal call when a valid centre is already available.
        context = prepare_regions(ctx, frame)
        m = _measurement(ctx, frame, target, track=track)
    if "regions" in context:
        m["region_proposals"] = context["regions"]
    quality = vision.check_quality(m, **(criteria or {}))
    gaps = list(quality["gaps"])
    p = m.get("point_camera_m")
    if p is None and not gaps:
        gaps.append("missing_3d_point")
    for label in ("base", "world"):
        transform = frame.get(f"T_{label}_camera")
        if transform is not None and p is not None:
            m[f"point_{label}_m"] = (pose(transform) @ np.r_[xyz(p), 1.])[:3].tolist()
    metadata = {k: frame[k] for k in ("arm", "camera", "frame_id", "camera_stream_id", "keyframe_path", "pose_source",
                "T_base_tcp", "T_base_camera", "T_world_camera", "time_s", "color_device_frame_id", "depth_device_frame_id",
                "color_device_time_s", "depth_device_time_s", "clock", "sync", "discarded_frames",
                "calibration_version", "last_action_id") if k in frame}
    if reference is not None and not gaps:
        m["instance_ref"] = target
    return dict(m, **metadata, target=target, quality=quality, gaps=gaps)


def find_object(ctx, target, camera=None, arm=None, criteria=None, save=False, *,
                frame=None, evidence=(), evidence_limits=None):
    """Localize from RGB, text or a persistent instance_ref. frame can be a current $keyframe.
    To use existing measured centres, keep the same target_id and pass evidence=["fact_name", ...]
    without dollar signs. Supports measure_region, bounded cloud fits and triangulate. evidence_limits
    uses agreement_m and, for triangulation, max_ray_gap_m and max_error_px. Ambiguous identities can
    be reviewed by R under image policy. Unsigned axes never determine insertion direction.
    For separate cameras, acquire both frames in the same arm base and provide a task-approved
    max_time_delta_s in evidence_limits, synchronized captures or explicit static_scene=true there.
    """
    from harness.perception.instance_recovery import _live
    from harness.perception.measurement_evidence import candidates, handoff
    if (not isinstance(evidence, (tuple, list)) or not all(isinstance(k, str) and k for k in evidence)
            or evidence_limits is not None and (not isinstance(evidence_limits, dict)
                or evidence_limits.keys() - {"agreement_m", "max_ray_gap_m", "max_error_px",
                                             "max_time_delta_s", "static_scene"}
                or type(evidence_limits.get("static_scene", False)) is not bool
                or any(type(x) not in (int, float) or not np.isfinite(x) or x < 0
                       for k, x in evidence_limits.items() if k != "static_scene"))):
        raise ValueError("Use measured fact names and finite nonnegative evidence limits")
    inv = ctx.cell.inventory
    camera = inv.choose("camera", camera) if camera else None
    arm = inv.choose("arm", arm) if arm else None
    if frame is not None:
        if (not isinstance(frame, dict)
                or getattr(ctx.session, "_live_keyframes", {}).get(frame.get("camera")) is not frame
                or not _live(ctx, frame) or camera and frame["camera"] != camera or arm and frame["arm"] != arm):
            return dict(gaps=["stale_frame"], camera=camera)
    reference = _instance(ctx, target)
    if frame is None and not evidence and not save:
        previous = handoff(ctx, target, camera, arm, criteria)
        if previous:
            return previous
    measured = {}
    if reference is not None:
        frame, measured = candidates(ctx, target, reference, evidence, evidence_limits or {},
                                     frame, camera, arm, criteria)
    if evidence and set(measured) != set(evidence):
        return dict(gaps=["instance_relocalization_required"], camera=camera,
                    missing_evidence=sorted(set(evidence) - measured.keys()))
    if frame is None:
        frame = ctx.call("capture_keyframe", camera=camera, arm=arm, save=save)
    elif save:
        from harness.perception.keyframes import save_keyframe
        save_keyframe(ctx, frame)
    return measure(ctx, frame, target, criteria, position_only=True, measured=measured,
                   evidence_limits=evidence_limits)


def fresh(first, second):
    """Compare only same-camera counters, falling back to each stream's own timestamps."""
    if first.get("frame_id") == second.get("frame_id"):
        return False
    if first.get("camera") == second.get("camera"):
        for stream in ("color", "depth"):
            for field in (stream + "_device_frame_id", stream + "_device_time_s"):
                a, b = first.get(field), second.get(field)
                if a is not None and b is not None:
                    if b <= a:
                        return False
                    break
    return True


def probe_view(ctx, camera, T_base_camera, target=None, criteria=None, speed_percent=None,
               save=False, nearby=None):
    """Move a wrist to T_base_camera in its own base, wait for completion and remeasure locally."""
    stages = Stages(ctx)
    receipt = stages.write("view", "adjust_view", camera=camera,
                           T_base_camera=pose(T_base_camera).tolist(),
                           **options(speed_percent=speed_percent, nearby=nearby))
    # A successful move is not a measurement. Require the following observation
    # to belong to this motion, even on re-entry after a completed receipt.
    result = ctx.call("find_object", camera=camera, target={} if target is None else target,
                      criteria=criteria, save=save)
    if (not result.get("gaps") and (not result.get("frame_id")
            or result.get("last_action_id") != receipt["action_id"])):
        result = dict(result, gaps=["missing_new_frame"])
    return dict(result, receipt=receipt, action_id=receipt["action_id"])


def relative_view_change(before_camera, after_camera, before_object, after_object):
    """Compare object poses in the optical frame, with all inputs in one common base."""
    previous = np.linalg.solve(pose(before_camera), pose(before_object))
    proposed = np.linalg.solve(pose(after_camera), pose(after_object))
    dot = (np.trace(previous[:3, :3].T @ proposed[:3, :3]) - 1.) / 2.
    return dict(changed=not np.allclose(previous, proposed, atol=1e-9, rtol=0),
                translation_m=float(np.linalg.norm(previous[:3, 3] - proposed[:3, 3])),
                rotation_rad=float(np.arccos(np.clip(dot, -1., 1.))),
                depth_m=float(proposed[2, 3]))


def _rank(goal, current):
    """Prefer visible centred points. With no target depth, prefer the larger baseline."""
    if current.get("point_base_m") is None:
        prev = current.get("T_base_camera")
        return -float(np.linalg.norm(goal[:3, 3] - pose(prev)[:3, 3])) if prev is not None else 0.
    x, y, z, _ = np.linalg.solve(goal, np.r_[current["point_base_m"], 1.])
    return float(np.hypot(x, y) / z) if z > 0 else float("inf")


def activate_observe(ctx, target, camera, candidate_poses=(), criteria=None,
                     offsets_m=(), speed_percent=None, save=False, nearby=None):
    """Recheck quality locally, rank and try permitted wrist poses until quality passes.
    candidate_poses are T_base_camera. offsets_m are permitted base xyz shifts from the first view.
    """
    stages = Stages(ctx)
    args = dict(camera=camera, target=target, criteria=criteria, save=save)
    if "initial" in stages.record and not any(
            a["path"].startswith(ctx.path + ".trial") and a["state"] != "NOT_SENT"
            for a in ctx.session.log.actions(ctx.job["id"])):
        stages.record.clear()
    if "initial" not in stages.record:
        initial = ctx.call("find_object", **args)
        if not initial["gaps"] or not initial.get("frame_id"):
            return dict(initial, trials=[], moved=False)
        stages.remember("initial", initial)
    current = stages.record["initial"]
    goals = [pose(t) for t in candidate_poses]
    for shift in offsets_m:
        start = pose(current["T_base_camera"])
        eye = start[:3, 3] + xyz(shift)
        if current.get("point_base_m") is not None:
            start = pose(geometry.look_at(eye, current["point_base_m"], -start[:3, 1]))
        else:
            start[:3, 3] = eye
        goals.append(start)
    trials, rejected = [], []
    unused = list(range(len(goals)))
    while unused:
        trial = str(len(trials))
        chosen = stages.record.get("choice" + trial)
        if chosen is None:
            chosen = min(unused, key=lambda i: _rank(goals[i], current))
            stages.remember("choice" + trial, chosen)
        unused.remove(chosen)
        trials.append(chosen)
        goal = goals[chosen]
        if any(np.array_equal(goal, goals[i]) for i in trials[:-1]):
            continue
        if "rejected" + trial in stages.record:
            rejected.append(chosen)
            continue
        if "attempt" + trial in stages.record:
            current = stages.record["attempt" + trial]
            continue
        try:
            result = stages.call("trial" + trial, "probe_view", T_base_camera=goal.tolist(),
                                 speed_percent=speed_percent, nearby=nearby, **args)
        except (NotDispatched, MotionCheckGap) as exc:
            if str(exc).partition(",")[0] != "no_feasible_candidate":
                raise
            rejected.append(chosen)
            # If the next view is dispatched and interrupted, resume there rather
            # than sending an earlier rejected pose from a different start point.
            stages.remember("rejected" + trial, str(exc))
            ctx.event("view_rejected", index=chosen, reason=str(exc))
            continue
        if not fresh(current, result):
            result["gaps"].append("missing_new_frame")
        ctx.event("view_trial", index=chosen, frame_id=result.get("frame_id"), gaps=result["gaps"])
        if not result["gaps"] or not result.get("frame_id"):
            return dict(result, trials=trials, rejected=rejected, moved=True)
        if unused:
            stages.remember("attempt" + trial, result)
        current = result
    if rejected and not current.get("receipt"):
        current = dict(current, gaps=[*current["gaps"], "no_feasible_candidate"])
    return dict(current, trials=trials, rejected=rejected, moved=bool(current.get("receipt")))
