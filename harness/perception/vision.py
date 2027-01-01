"""Side-effect free observations. Images are RGB, depths are optical Z in metres."""

import cv2
import numpy as np


def color_mask(image, lower, upper):
    """Inclusive bounds in RGB order."""
    rgb = np.asarray(image)
    return np.all((rgb >= lower) & (rgb <= upper), axis=-1)


def binary_mask(mask, shape=None):
    """Validate one instance before any Boolean conversion or NumPy broadcasting."""
    pixels = np.asarray(mask)
    if pixels.ndim != 2 or (shape is not None and pixels.shape != tuple(shape)):
        raise ValueError("Expected one H×W mask matching the image, select $seg.selected_mask")
    if pixels.dtype.kind == "b":
        return pixels
    if pixels.dtype.kind not in "iuf" or not any(
            np.all((pixels == 0) | (pixels == on)) for on in (1, 255)):
        raise ValueError("Expected a binary mask (0/1 or 0/255)")
    return pixels.astype(bool)


def mask_stats(mask):
    """Count pixels in a binary mask and report centroid, inclusive box and xywh bounding box."""
    y, x = np.nonzero(binary_mask(mask))
    center = [float(x.mean()), float(y.mean())] if x.size else None
    return {
        "pixels": int(x.size),
        "centroid_px": center,
        "area_px": int(x.size), "center_uv": center,
        "box": [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if x.size else None,
        "bbox_px": [int(x.min()), int(y.min()), int(np.ptp(x)) + 1,
                    int(np.ptp(y)) + 1] if x.size else None,
    }


def depth_stats(depth, mask=None):
    """Summarize measured depth only. Keep invalid pixels in the denominator."""
    if mask is None:
        mask = np.ones(np.shape(depth), dtype=bool) if depth is not None else np.empty(0, bool)
    else:
        mask = binary_mask(mask, np.shape(depth) if depth is not None else None)
    count = int(mask.sum())
    values = np.asarray(depth)[mask] if depth is not None else np.empty(0)
    values = values[np.isfinite(values) & (values > 0)]
    p05, p10, median, p90, p95 = map(float, np.percentile(values, [5, 10, 50, 90, 95])) if values.size else (None,) * 5
    return {
        "count": int(values.size), "p05_m": p05, "p95_m": p95,
        "pixels": count,
        "valid_pixels": int(values.size),
        "valid_fraction": values.size / count if count else 0.0,
        "median_m": float(median) if values.size else None,
        "spread_m": float(p90 - p10) if values.size else None,
    }


def _rays(pixels, K, D):
    uv = np.ascontiguousarray(pixels, dtype=float).reshape(-1, 1, 2)
    xy = cv2.undistortPoints(uv, np.asarray(K, dtype=float),
                             None if D is None else np.asarray(D, dtype=float))
    return np.column_stack((xy.reshape(-1, 2), np.ones(len(uv))))


def deproject(pixel, depth_m, K, D=None):
    """Convert one distorted pixel and its optical Z to the optical frame."""
    return (_rays([pixel], K, D)[0] * depth_m).tolist()


def project(point, K, D=None):
    """Project one optical-frame point to a distorted RGB image."""
    pixel, _ = cv2.projectPoints(
        np.asarray(point, dtype=float).reshape(1, 3), np.zeros(3), np.zeros(3),
        np.asarray(K, dtype=float), None if D is None else np.asarray(D, dtype=float)
    )
    return pixel.ravel().tolist()


def _transform(xyz, T):
    T = np.asarray(T)
    return xyz @ T[:3, :3].T + T[:3, 3]


def _cloud(frame, mask, T):
    """Return points and source pixels in raster order, preserving association."""
    if mask is not None:
        mask = binary_mask(mask, np.shape(frame["depth"]) if frame.get("depth") is not None else None)
    if frame.get("depth") is None or frame.get("K") is None:
        return np.empty((0, 3)), ([], [])
    depth = np.asarray(frame["depth"])
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask
    y, x = np.nonzero(valid)
    if not x.size:
        return np.empty((0, 3)), (y, x)
    rays = _rays(np.column_stack((x, y)), frame["K"], frame.get("D"))
    points = rays * depth[y, x, None]
    return (points if T is None else _transform(points, T)), (y, x)


def point_cloud(frame, mask=None, T_reference_camera=None):
    """Nx3 camera or reference points. Use one aligned binary mask ($seg.selected_mask) or omit for the whole image."""
    return _cloud(frame, mask, T_reference_camera)[0]


def _metadata(frame):
    return {key: frame[key] for key in (
        "camera", "frame_id", "time_s", "clock", "sync", "calibration_version", "last_action_id", "stale"
    ) if key in frame}


def _select(mask, component):
    # Ranking is deterministic even when objects have equal area.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ordered = sorted(range(1, count), key=lambda i: (
        -int(stats[i, cv2.CC_STAT_AREA]), stats[i, cv2.CC_STAT_TOP],
        stats[i, cv2.CC_STAT_LEFT]
    ))
    if not ordered:
        return mask, 0, ["target_not_found"]
    if component is None and len(ordered) > 1:
        return np.zeros_like(mask), len(ordered), ["ambiguous_component"]
    index = 0 if component in (None, "largest") else int(component)
    if index not in range(len(ordered)):
        return np.zeros_like(mask), len(ordered), ["component_not_found"]
    return labels == ordered[index], len(ordered), []


def _region(frame, lower=None, upper=None, roi=None, component=None,
            bounds_m=None, T_reference_camera=None, *, track=False):
    mask = color_mask(frame["rgb"], 0 if lower is None else lower,
                      255 if upper is None else upper)
    if roi is not None:
        x, y, width, height = roi
        rows, cols = np.ogrid[:mask.shape[0], :mask.shape[1]]
        mask &= (cols >= x) & (cols < x + width) & (rows >= y) & (rows < y + height)
    missing = None
    if bounds_m is not None and mask.any():
        lo, hi = bounds_m
        points, indices = _cloud(frame, mask, T_reference_camera)
        if not len(points):
            missing = "missing_intrinsics" if frame.get("K") is None else "missing_depth"
        mask[:] = False
        mask[indices] = np.all((points >= lo) & (points <= hi), axis=1)
    mask, count, gaps = _select(mask, component)
    if missing is not None:
        gaps = [missing]
    result = {
        **_metadata(frame), **mask_stats(mask), **depth_stats(frame.get("depth"), mask),
        "components": count, "point_camera_m": None, "gaps": gaps,
    }
    if not gaps and not result["valid_pixels"]:
        gaps.append("missing_depth")
    if result["valid_pixels"] and frame.get("K") is not None:
        if track and not gaps:
            _add_tracking_features(result, frame, mask)
        cloud = point_cloud(frame, mask)
        center = np.median(cloud, axis=0)
        result["point_camera_m"] = center.tolist()
        if frame.get("T_world_camera") is not None:
            result["point_world_m"] = _transform(center, frame["T_world_camera"]).tolist()
        if T_reference_camera is not None:
            result["point_reference_m"] = np.median(
                _transform(cloud, T_reference_camera), axis=0
            ).tolist()
    return result


def _add_tracking_features(result, frame, mask):
    """Use only the selected component and the corresponding sensor exposure."""
    from harness.grasp.grasp_features import extract_features
    features = extract_features(frame, mask)
    if features:
        result["tracking_features"] = features


def measure_region(frame, lower=None, upper=None, roi=None, component=None):
    """Measure a single component. An ambiguous selection reports a gap."""
    return _region(frame, lower, upper, roi, component)


def check_quality(measurement, min_pixels=None, min_valid_fraction=None, max_spread_m=None,
                  min_valid_pixels=None, max_error_m=None, reference_m=None):
    """Evaluate regional depth evidence using the task's own criteria."""
    for label, threshold in (("min_pixels", min_pixels), ("min_valid_pixels", min_valid_pixels),
                             ("min_valid_fraction", min_valid_fraction),
                             ("max_spread_m", max_spread_m), ("max_error_m", max_error_m)):
        if threshold is not None and (not np.isfinite(threshold) or threshold < 0
                or label == "min_valid_fraction" and threshold > 1
                or label.endswith("pixels") and int(threshold) != threshold):
            raise ValueError(f"Invalid quality threshold {label}")
    gaps = list(measurement.get("gaps", []))
    median = measurement.get("median_m")
    # A fit or stereo intersection measures a 3D centre, not a sample median.
    # Check its optical Z without inventing depth statistics or pixel coverage.
    metric_point = (median is None and measurement.get("source") in ("triangulation", "sensor_depth")
                    and measurement.get("point_camera_m") is not None)
    if metric_point:
        median = measurement["point_camera_m"][2]
    valid = median is not None and np.isfinite(median) and median > 0
    if not valid and not gaps:
        gaps.append("missing_depth")
    for key, limit in (("pixels", min_pixels), ("valid_pixels", min_valid_pixels),
                       ("valid_fraction", min_valid_fraction)):
        value = measurement.get(key)
        if limit is not None and (value is None or not np.isfinite(value) or value < limit):
            gaps.append("min_" + key)
    spread = measurement.get("spread_m")
    if max_spread_m is not None and (spread is None or not np.isfinite(spread)
                                     or not 0 <= spread <= max_spread_m):
        gaps.append("max_spread_m")
    result = {"gaps": gaps}
    if metric_point:
        result["depth_metric"] = "point_camera_z"
    if max_error_m is not None:
        if reference_m is None or not np.isfinite(reference_m) or reference_m <= 0:
            gaps.append("missing_reference_m")
        elif valid:
            result["error_m"] = abs(median - reference_m)
            if result["error_m"] > max_error_m:
                gaps.append("max_error_m")
    return dict(result, ok=not gaps)


def triangulate(frame_a=None, pixel_a=None, frame_b=None, pixel_b=None, static_scene=False,
                *, left=None, right=None, uv_left=None, uv_right=None):
    """Midpoint of the shortest segment connecting two observed world-space rays."""
    if left is not None:
        frame_a, pixel_a, frame_b, pixel_b = left, uv_left, right, uv_right
    frames = (frame_a, frame_b)
    gaps = []
    result = {"frame_ids": [f.get("frame_id") for f in frames],
              "point_world_m": None, "ray_gap_m": None, "xyz": None, "error_px": None, "gaps": gaps}
    same_exposure = (frame_a.get("sync_id") is not None
                     and frame_a["sync_id"] == frame_b.get("sync_id"))
    if not static_scene and not same_exposure:
        gaps.append("unknown_temporal_correspondence")
    if any(f.get("T_world_camera") is None for f in frames):
        gaps.append("missing_extrinsics")
    if any(f.get("K") is None for f in frames):
        gaps.append("missing_intrinsics")
    if gaps:
        return result

    def ray(frame, pixel):
        T = np.asarray(frame["T_world_camera"])
        direction = _rays([pixel], frame["K"], frame.get("D"))[0]
        return T[:3, 3], T[:3, :3] @ direction

    a, u = ray(frame_a, pixel_a)
    b, v = ray(frame_b, pixel_b)
    scales, _, rank, _ = np.linalg.lstsq(np.column_stack([u, -v]), b - a, rcond=None)
    if rank < 2:
        gaps.append("parallel_rays")
    elif np.any(scales <= 0):
        gaps.append("no_forward_intersection")
    else:
        p, q = a + scales[0] * u, b + scales[1] * v
        point = (p + q) / 2
        errors = []
        for frame, pixel in zip(frames, (pixel_a, pixel_b)):
            pose = np.asarray(frame["T_world_camera"])
            camera_point = pose[:3, :3].T @ (point - pose[:3, 3])
            predicted = project(camera_point, frame["K"], frame.get("D"))
            errors.append(float(np.linalg.norm(np.subtract(predicted, pixel))))
        result.update(point_world_m=point.tolist(), xyz=point.tolist(), error_px=max(errors),
                      ray_gap_m=float(np.linalg.norm(p - q)))
    return result


def _pair(frame, selectors, reference, T_reference_camera):
    T = T_reference_camera
    if T is None:
        if reference == "camera" or (reference is not None and reference == frame.get("camera")):
            T = np.eye(4)
        elif reference == "world":
            T = frame.get("T_world_camera")
    gaps = []
    result = {**_metadata(frame), "reference": reference, "gaps": gaps}
    if T is None:
        gaps.append("missing_reference_transform")
    if frame.get("K") is None:
        gaps.append("missing_intrinsics")
    for name, selector in selectors.items():
        if T is None and "bounds_m" in selector:
            continue  # A box in an unknown coordinate system has no image projection.
        observation = _region(frame, T_reference_camera=T, **selector)
        result[name] = observation
        gaps.extend(f"{name}.{gap}" for gap in observation["gaps"])
    return result


def measure_end_levels(frame, first, second, reference, T_reference_camera=None):
    """Signed second minus first median height along the named frame's Z axis."""
    result = _pair(frame, {"first": first, "second": second}, reference, T_reference_camera)
    result.update(levels_m=None, delta_m=None)
    if not result["gaps"]:
        levels = [result[key]["point_reference_m"][2] for key in ("first", "second")]
        result.update(levels_m=levels, delta_m=levels[1] - levels[0])
    return result


def measure_assembly(frame, part, target, reference="camera", T_reference_camera=None):
    """Observed target minus part translation. No pose or assembly conclusion."""
    result = _pair(frame, {"part": part, "target": target}, reference, T_reference_camera)
    result.update(delta_px=None, delta_m=None)
    for coordinate, output in [("centroid_px", "delta_px"), ("point_reference_m", "delta_m")]:
        a = result.get("part", {}).get(coordinate)
        b = result.get("target", {}).get(coordinate)
        if a is not None and b is not None:
            result[output] = np.subtract(b, a).tolist()
    return result
