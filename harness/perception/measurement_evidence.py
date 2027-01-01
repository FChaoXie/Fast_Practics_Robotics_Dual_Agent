"""Reuse measured, versioned object centres, never model-provided coordinates."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from harness.operator.directives import active_policy, camera_conflict, conflict
from harness.perception import vision
from harness.perception.active_view import _fresh_projection, pose, xyz
from harness.perception.instance_recovery import _live, _review
from harness.runtime.observations import current


def _valid(ctx, key):
    job, session = ctx.job, ctx.session
    node = job.get("fact_nodes", {}).get(key, {})
    return (node and not node.get("stale_input") and current(job, key)
            and node.get("calibration") == ctx.cell.revision
            and node.get("epoch") == session.log.latest_action(ctx.cell.id)
            and not conflict(session.catalog, job, node["tool"], target_id=node.get("target_id"),
                             args=_args(job, key), planning=True))


def _same_scope(ctx, node):
    scope = ctx.search_scope or {}
    actual = node.get("scope") or (None, None)
    return (scope.get("feature", "center") == node.get("feature", "center")
            and scope.get("scene") == actual[1])


def _args(job, key):
    return job.get("sources", {}).get(key, {}).get("step", {}).get("args", {})


def _input(ctx, key, field):
    raw = _args(ctx.job, key).get(field)
    if isinstance(raw, str) and raw.startswith("$") and "." not in raw:
        parent = raw[1:]
        if parent in ctx.job["fact_nodes"][key]["deps"] and _valid(ctx, parent):
            return parent


def _captured(ctx, key):
    node = ctx.job["fact_nodes"].get(key, {})
    data = ctx.job["facts"].get(key, {})
    if node.get("tool") not in ("capture", "capture_keyframe") or not _valid(ctx, key):
        return
    frame = getattr(ctx.session, "_live_keyframes", {}).get(data.get("camera"))
    if (frame and frame["frame_id"] == data.get("frame_id") and _live(ctx, frame)
            and not camera_conflict(active_policy(ctx.session.catalog, ctx.job), frame)):
        return frame


def _cloud(ctx, key):
    """Recover the measured frame and at most one calibrated camera transform."""
    nodes = ctx.job["fact_nodes"]
    parent = _input(ctx, key, "cloud")
    bounded = False
    matrix = None
    while parent:
        if (nodes[parent].get("target_id") not in (None, nodes[key]["target_id"])
                or nodes[parent].get("feature", "center") != "center"):
            return
        name, args = nodes[parent]["tool"], _args(ctx.job, parent)
        if name == "transform_points":
            if matrix is not None or not isinstance(args.get("matrix"), str):
                return
            matrix = args["matrix"]
            parent = _input(ctx, parent, "points")
            continue
        if name in ("cloud", "point_cloud"):
            if args.get("depth") is not None or args.get("T_world_camera") is not None:
                return
            if args.get("T_reference_camera") is not None:
                if matrix is not None or not isinstance(args["T_reference_camera"], str):
                    return
                matrix = args["T_reference_camera"]
            mask = args.get("mask")
            if mask is not None:
                if not isinstance(mask, str) or not mask.startswith("$"):
                    return
                source = mask[1:].partition(".")[0]
                if (not _valid(ctx, source) or source not in nodes[parent]["deps"]
                        or nodes[source].get("target_id") not in (None, nodes[key]["target_id"])
                        or nodes[source].get("feature", "center") != "center"
                        or nodes[source]["tool"] not in ("color_mask", "segment", "locate")):
                    return
                bounded = True
            if bounded:
                source = _input(ctx, parent, "frame")
                if not source:
                    return
                space = "T_world_camera" if name == "cloud" else None
                if matrix is not None:
                    # Never trust a literal pose, a second transform, or a pose
                    # borrowed from another exposure, even if numerically equal.
                    if space or matrix not in (f"${source}.T_base_camera", f"${source}.T_world_camera"):
                        return
                    space = matrix.split(".", 1)[1]
                return _captured(ctx, source), space
            return
        if name not in ("crop_cloud", "filter_cloud"):
            return
        bounded |= name == "crop_cloud"
        parent = _input(ctx, parent, "cloud")


def _candidate(ctx, key, tid, limits):
    job = ctx.job
    node = job.get("fact_nodes", {}).get(key, {})
    if (not tid or node.get("target_id") != tid or node.get("feature", "center") != "center"
            or not _same_scope(ctx, node)
            or not _valid(ctx, key)):
        return
    value, name = job["facts"][key], node["tool"]
    if not isinstance(value, dict) or value.get("gaps") or value.get("stale"):
        return
    stats, source, axis = {}, "sensor_depth", None
    if name == "measure_region":
        frame = _captured(ctx, _input(ctx, key, "frame"))
        if (not frame or frame["frame_id"] != value.get("frame_id") or not value.get("valid_pixels")
                or not any(_args(job, key).get(k) is not None for k in ("lower", "upper", "roi"))):
            return
        point = xyz(value["point_camera_m"])
        fields = ("pixels", "valid_pixels", "valid_fraction", "spread_m", "median_m", "bbox_px", "centroid_px")
        stats = {k: value[k] for k in fields}
    elif name in ("cloud_stats", "estimate_obb", "fit_line", "fit_plane"):
        origin = _cloud(ctx, key)
        if not origin or not origin[0]:
            return
        frame, space = origin
        point = xyz(value["center"])
        if name in ("fit_line", "estimate_obb"):
            axis = xyz(value["axis"] if name == "fit_line" else value["axes"][0])
        if space:
            transform = pose(frame[space])
            point = transform[:3, :3].T @ (point - transform[:3, 3])
            if axis is not None:
                axis = transform[:3, :3].T @ axis
    elif name == "triangulate":
        fields = ("left", "right") if _args(job, key).get("left") else ("frame_a", "frame_b")
        frames = [_captured(ctx, _input(ctx, key, field)) for field in fields]
        if (not all(frames) or frames[0]["camera"] == frames[1]["camera"]
                or value["frame_ids"] != [f["frame_id"] for f in frames]
                or any(k not in limits or not 0 <= value[m] <= limits[k] for k, m in
                       [("max_ray_gap_m", "ray_gap_m"), ("max_error_px", "error_px")])):
            return
        frame, source = frames[0], "triangulation"
        transform = pose(frame["T_world_camera"])
        point = transform[:3, :3].T @ (xyz(value["point_world_m"]) - transform[:3, 3])
        stats.update(error_px=value["error_px"], ray_gap_m=value["ray_gap_m"])
    else:
        return
    if (not frame or point[2] <= 0 or frame.get("T_base_camera") is None or
            set(node["frames"]) != set(value.get("frame_ids", [frame["frame_id"]]))):
        return
    if axis is not None:
        stats.update(axis_base=(pose(frame["T_base_camera"])[:3, :3] @ axis).tolist(), directed=False)
    uv = vision.project(point, frame["K"], frame.get("D"))
    h, w = frame["rgb"].shape[:2]
    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
        return
    base = (pose(frame["T_base_camera"]) @ np.r_[point, 1.])[:3]
    return frame, dict(stats, point_camera_m=point.tolist(), point_base_m=base.tolist(),
                       camera=frame["camera"], source=source, tool=name,
                       pixel_uv=uv, frame_ids=node["frames"], version=node["version"], gaps=[])


def _compatible(first, other, limits):
    """A matching scene label alone cannot establish temporal or spatial correspondence."""
    if first is other:
        return True
    if (first["camera"] == other["camera"] or first.get("frame_id") == other.get("frame_id")
            or not first.get("arm") or first["arm"] != other.get("arm")
            or first.get("calibration_version") != other.get("calibration_version")
            or first.get("last_action_id") != other.get("last_action_id")):
        return False
    if first.get("sync_id") and first["sync_id"] == other.get("sync_id"):
        return True
    if "max_time_delta_s" in limits:
        if not first.get("clock") or first["clock"] != other.get("clock"):
            return False
        timestamps = [f.get("time_s") for f in (first, other)]
        if not all(type(t) in (int, float) and np.isfinite(t) for t in timestamps):
            return False
        return abs(timestamps[0] - timestamps[1]) <= limits["max_time_delta_s"]
    return limits.get("static_scene") is True


def _in_reference(data, frame):
    """Only a measured 3-D point and physical axis transfer to another image."""
    point = np.linalg.solve(pose(frame["T_base_camera"]), np.r_[data["point_base_m"], 1.])[:3]
    if not np.isfinite(point).all() or point[2] <= 0:
        return
    uv = vision.project(point, frame["K"], frame.get("D"))
    h, w = frame["rgb"].shape[:2]
    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
        return
    result = {k: data[k] for k in ("source", "tool", "frame_ids", "version", "point_base_m",
                                    "axis_base", "directed", "gaps") if k in data}
    return dict(result, source_camera=data["camera"], camera=frame["camera"],
                point_camera_m=point.tolist(), pixel_uv=uv, reprojected=True)


def candidates(ctx, target, row, evidence, limits, frame, camera, arm, criteria):
    """No captured frame, no feature match, stale data or no measured support means no candidate."""
    scope = ctx.search_scope or {}
    tid = scope.get("target_id") or row.get("target_id") or target["target"]
    if row.get("target_id") and tid != row["target_id"]:
        return frame, {}
    accepted = {}
    keys = evidence or list(reversed(ctx.job.get("fact_nodes", {})))
    for key in keys:
        try:
            pair = _candidate(ctx, key, tid, limits)
            if not pair:
                continue
            original, data = pair
            if (not _fresh_projection(row, original)
                    or (arm and original["arm"] != arm)
                    or not vision.check_quality(data, **(criteria or {}))["ok"]):
                continue
            accepted[key] = pair
            if frame is None and (not camera or original["camera"] == camera):
                frame = original
        except (KeyError, IndexError, TypeError, ValueError, np.linalg.LinAlgError):
            continue
    found = {}
    if frame is None:
        return frame, found
    for key, (original, data) in accepted.items():
        if not _compatible(frame, original, limits):
            continue
        if original is not frame:
            # A camera pin applies to the output grid. Additional cameras must
            # have been explicitly selected as evidence or allowed by policy.
            if camera and not evidence:
                continue
            try:
                data = _in_reference(data, frame)
            except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
                continue
            if not data:
                continue
        found[key] = data
    return frame, found


def _regional_match(ctx, key, frame, row, box):
    """A single component in an arbitrary ROI is not in itself a unique association."""
    fact = ctx.job["facts"][key]
    x, y, w, h = fact["bbox_px"]
    args = _args(ctx.job, key)
    if (fact["components"] != 1 or args.get("roi") is not None
            or box is not None and not (box[0] <= x and box[1] <= y and x+w <= box[2] and y+h <= box[3])):
        return False
    # Check the appearance range registered for this view. Never assign an
    # arbitrary same-label colour patch or projected background to an instance.
    descriptor = row.get("appearances", {}).get(frame["camera"])
    if not descriptor or not any(args.get(k) is not None for k in ("lower", "upper")):
        return False
    crop = frame["rgb"][y:y+h, x:x+w]
    median = np.median(crop, axis=(0, 1))
    return bool(np.all(median >= np.asarray(descriptor["low"]) - 6)
                and np.all(median <= np.asarray(descriptor["high"]) + 6))


def choose(ctx, frame, target, row, box, found, limits):
    """The projected footprint is a prior. Disagreement or an uncertain identity goes to R."""
    keys = sorted(found, key=lambda k: bool(found[k].get("reprojected")))
    points = np.asarray([found[k]["point_base_m"] for k in keys])
    distances = []
    conflict_found = False
    for i, key in enumerate(keys):
        for j in range(i):
            delta = points[i] - points[j]
            distances.append(dict(first=keys[j], second=key, xy_m=float(np.linalg.norm(delta[:2])),
                                  dz_m=float(delta[2])))
            if np.linalg.norm(delta) > limits.get("agreement_m", 0.) + 1e-12:
                conflict_found = True
    sources = {(v["source"], *sorted(v["frame_ids"])) for v in found.values()}
    diagnostic = dict(distances=distances, independent_sources=len(sources))
    selected = None
    if not conflict_found:
        # A matching ID alone is not physical identity. Require unique regional support
        # inside the projected footprint or corroboration from independent observations.
        for key in keys:
            info = found[key]
            u, v = info["pixel_uv"]
            if box is not None and not (box[0] <= u < box[2] and box[1] <= v < box[3]):
                continue
            regional = (not info.get("reprojected") and info["tool"] == "measure_region"
                        and _regional_match(ctx, key, frame, row, box))
            corroborated = len(sources) > 1
            if (box is not None and (regional or corroborated)) or (regional and corroborated):
                selected = key
                break
        if not selected and box is not None and frame.get("depth") is not None:
            # A bounded cloud fit may be the only measured result. A unique RGB-D
            # component with stored appearance can resolve its identity locally.
            from harness.perception.instance_fusion import find_instance
            descriptor = row.get("appearances", {}).get(frame["camera"])
            mask, _ = find_instance(frame, dict(row, appearance=descriptor), box)
            if mask is not None:
                for key, info in found.items():
                    u, v = np.rint(info["pixel_uv"]).astype(int)
                    if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u]:
                        selected = key
                        break
    reviewed = selected is None
    if reviewed:
        selected = _review(ctx, frame, target, box, diagnostic, candidates=found)
    latest = set(ctx.session._latest_exposures.values())
    if not selected or not _live(ctx, frame) or not all(
            _valid(ctx, key) and ctx.job["fact_versions"][key] == v["version"]
            and latest.issuperset(v["frame_ids"]) for key, v in found.items()):
        return dict(gaps=["instance_relocalization_required"], diagnostic=diagnostic)
    result = deepcopy(found[selected])
    # Parallel axes are unsigned, never a substitute for ordered landmarks.
    if not conflict_found and "axis_base" not in result:
        axes = [(k, v["axis_base"]) for k, v in found.items() if "axis_base" in v]
        if len(axes) == 1:
            result.update(axis_base=axes[0][1], axis_evidence=axes[0][0], directed=False)
    result.update(selection=dict(reason="reviewed_measurement" if reviewed else "measured_center",
                                 evidence_id=selected, **diagnostic),
                  frame_ids=sorted({frame["frame_id"]}.union(*(v["frame_ids"] for v in found.values()))),
                  source_frame_id=row["frame_id"], measurement_inputs=keys,
                  instance_ref=target, position_only=True)
    ctx.event("instance_measurement", target=target, frame_id=frame["frame_id"], **result["selection"])
    return result


def handoff(ctx, target, camera, arm, criteria, *, frame=None):
    """Reuse only a current, accepted result of the same request. Never replay old pixels."""
    scope = ctx.search_scope or {}
    if getattr(ctx.session, "_independent_observations", False):
        return
    policy = active_policy(ctx.session.catalog, ctx.job)
    if (policy.get("required_methods", {}).get("segment")
            or policy.get("required_tools", {}).get("semantic_masks")):
        return
    tid = scope.get("target_id")
    if isinstance(target, dict) and "instance_id" in target:
        tid = tid or ctx.job.get("visual_instances", {}).get(target["instance_id"], {}).get("target_id")
    for key, value in reversed(ctx.job["facts"].items()):
        if not isinstance(value, dict) or (frame is None and not value.get("observation_handoff")):
            continue
        node = ctx.job["fact_nodes"].get(key, {})
        if (node.get("tool") != "find_object" or value.get("target") != target
                or node.get("target_id") != tid or not _same_scope(ctx, node)
                or frame is not None and frame["frame_id"] != value.get("frame_id")
                or not set(ctx.session._latest_exposures.values()).issuperset(value.get("frame_ids", ()))
                or camera and value.get("camera") != camera or arm and value.get("arm") != arm
                or value.get("gaps") or value.get("point_base_m") is None
                or camera_conflict(policy, value)
                or not _valid(ctx, key) or not _live(ctx, value)):
            continue
        quality = vision.check_quality(value, **(criteria or {}))
        if quality["ok"]:
            result = deepcopy(value)
            result.pop("observation_handoff", None)
            result.update(quality=quality, measurement_inputs=[key])
            ctx.event("instance_handoff_reused", fact=key, frame_id=value["frame_id"])
            return result
