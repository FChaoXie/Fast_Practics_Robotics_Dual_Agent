"""Multiview assembly measurements with single-frame overloads.

Measurements prefer instance masks. Unlabelled tabletop geometry only supplies
candidates; optional dimensional hints never substitute for observed depth.
No procedure here acquires a frame, moves a robot, or infers that insertion succeeded.
"""
from __future__ import annotations

from functools import wraps

import numpy as np

from harness.perception import vision


def _views(views, reference, poses, static_scene):
    # Never mix coordinates described by two different extrinsic conventions.
    if not reference or reference == "camera":
        reference = ("operator_base" if views and all(
            f.get("operator_T_camera") is not None for f in views.values()) else "world")
    pose_key = {"world": "T_world_camera", "operator_base": "operator_T_camera"}.get(reference)
    usable, missing, groups, sources = {}, {}, [], set()
    for name, frame in views.items():
        pose = (poses or {}).get(name, frame.get(pose_key))
        camera = frame.get("camera", name)
        source = frame.get("frame_id") or id(frame)
        if source in sources or camera in usable:
            missing[name] = "duplicate_view"
        elif pose is None:
            missing[name] = "missing_extrinsics"
        elif frame.get("depth") is None or frame.get("K") is None:
            missing[name] = "missing_depth_or_intrinsics"
        else:
            sources.add(source)
            groups.append(frame.get("sync_id", frame.get("group")))
            usable[camera] = (frame, pose)
    synced = bool(groups) and groups[0] is not None and all(g == groups[0] for g in groups)
    gaps = []
    if len(usable) < 2:
        gaps.append("insufficient_views")
    elif not (synced or static_scene):
        gaps.append("unknown_temporal_correspondence")
    return usable, dict(frame=reference, synchronized=synced, excluded=missing,
                        frame_ids={k: f.get("frame_id") for k, (f, _) in usable.items()}, gaps=gaps)


def _peg_masks(frame):
    # Compatibility fallback for older two-colour peg fixtures.
    palette = np.array([[1, 1, 1], [.65, .78, 1], [1, .56, .12],
                        [.32, .63, 1], [.12, 1, .60]], dtype=np.float32)
    palette /= np.linalg.norm(palette, axis=1, keepdims=True)
    labels = np.argmax(np.asarray(frame["rgb"], dtype=np.float32) @ palette.T, axis=2)
    return {"pick": labels == 2, "fixture": labels == 3}


_LEGACY = {"pick_height_m": "ram_height_m", "fixture_height_m": "board_height_m",
           "length_m": "ram_length_m", "width_m": "slot_width_m"}


def _geometry(geometry):
    if geometry is not None and not isinstance(geometry, dict):
        raise ValueError("Expected geometry to be a mapping of optional hints in metres")
    raw = geometry or {}
    hints = {}
    for key, alias in _LEGACY.items():
        for field in (key, alias):
            value = raw.get(field)
            if value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not np.isfinite(value) or (key in ("length_m", "width_m") and value <= 0)):
                raise ValueError(f"Invalid geometry.{field}")
            if key in hints and hints[key] != value:
                raise ValueError(f"Conflicting geometry.{key} and geometry.{alias}")
            hints[key] = float(value)
    return dict(hints=hints, source=raw.get("source", "provided") if hints else None,
                unknown=[k for k in _LEGACY if k not in hints], observed={})


def _legacy_names(result):
    """Preserve the original RAM metadata vocabulary for existing consumers."""
    if "geometry" in result:
        meta = result["geometry"]
        meta["hints"] = {_LEGACY[k]: v for k, v in meta["hints"].items()}
        meta["unknown"] = [_LEGACY[k] for k in meta["unknown"]]
    return result


def _instance_mask(mask, frame):
    return vision.binary_mask(mask, np.shape(frame["depth"]))


def _validate_masks(views, masks):
    if masks is None:
        return
    cameras = {frame.get("camera", name) for name, frame in views.items()}
    if not isinstance(masks, dict) or not cameras.issuperset(masks):
        raise ValueError("Expected masks keyed by camera, select an instance via $seg.selected_mask")


def _foreground(frame, pose, mask=None):
    """Without a mask, assume an unobstructed, dominant horizontal support plane."""
    if mask is not None:
        mask = _instance_mask(mask, frame)
    points = vision.point_cloud(frame, mask, pose)
    if mask is not None or not len(points):
        return points
    z = points[:, 2]
    floor = np.median(z)
    noise = np.median(np.abs(z - floor))
    return points[z > floor + 4 * noise]


def _split_surfaces(clouds, hints):
    """Separate two observed levels across views, even if one view sees only one."""
    pick, fixture = hints.get("pick_height_m"), hints.get("fixture_height_m")
    heights = np.sort(np.concatenate([p[:, 2] for p in clouds.values()]))
    if len(heights) < 2:
        return None, None
    gaps = np.diff(heights)
    split = int(np.argmax(gaps)) + 1
    low, high = heights[:split], heights[split:]
    # A continuous, noisy single surface does not justify inventing a second one.
    if gaps[split - 1] <= max(np.ptp(low), np.ptp(high)):
        return None, None
    upper = True
    if pick is not None and fixture is not None and pick != fixture:
        upper = pick > fixture
    elif (pick is None) != (fixture is None):
        hint = pick if pick is not None else fixture
        closer_to_high = abs(hint - np.median(high)) < abs(hint - np.median(low))
        upper = closer_to_high if pick is not None else not closer_to_high
    return (low[-1] + high[0]) / 2, upper


def _patches(usable, part, masks, result):
    patches, clouds = {}, {}
    for name, (frame, pose) in usable.items():
        if not masks:
            clouds[name] = _foreground(frame, pose)
            continue
        selectors = masks.get(name, {})
        if isinstance(selectors, dict) and set(selectors) == {"board"}:
            if selectors["board"] is not None:
                clouds[name] = _foreground(frame, pose, selectors["board"])
            continue
        if not isinstance(selectors, dict) or set(selectors) - {"pick", "fixture"}:
            raise ValueError("Expected pick/fixture masks per camera, select an instance via $seg.selected_mask")
        patches[name] = {k: vision.point_cloud(frame, _instance_mask(v, frame), pose)
                         for k, v in selectors.items() if v is not None}
    if clouds:
        result["selection"] = "height_candidates"
        cutoff, upper = _split_surfaces(clouds, result["geometry"]["hints"])
        if (cutoff is None and not masks and part in ("peg", "lpeg")
                and all(f.get("rgb") is not None for f, _ in usable.values())):
            # Legacy demos can have coplanar surfaces. Never require their RGB
            # palette for depth-only views, or override supplied instances.
            labels = {n: _peg_masks(f) for n, (f, _) in usable.items()}
            result["selection"] = "legacy_color_candidates"
            return _patches(usable, part, labels, result)
        for name, points in clouds.items():
            if cutoff is None:
                patches[name] = {}
                continue
            pick = (points[:, 2] > cutoff) == upper
            patches[name] = {"pick": points[pick], "fixture": points[~pick]}
    return patches


def _xy(points):
    # Bounding-box centre works for asymmetric cross-sections such as the L peg.
    return ((points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2).tolist()


def measure_assembly(frame=None, part=None, target=None, reference="camera", T_reference_camera=None,
                     *, views=None, static_scene=False, masks=None, geometry=None):
    """Measure displacement in one frame with part and target selectors, or pass views for multiple cameras.
    With views, part is optional. The visible surface centres pick_xyz_m and fixture_xyz_m and their
    difference delta_m do not establish a grasp point or a full pose. Supply T_reference_camera per view
    and prefer masks={camera: {pick: mask, fixture: mask}} with a 2D array per instance, e.g. $seg.selected_mask.
    Optional geometry hints pick_height_m and fixture_height_m use reference-frame heights and accept
    the aliases ram_height_m and board_height_m. Identify their origin in source. Without masks, two
    height layers above a level table provide candidates of unknown identity. Legacy peg and lpeg modes
    can use colour candidates. Fuse unsynchronised images only for a static scene.
    """
    if views is None and isinstance(frame, dict) and ("rgb" in frame or "depth" in frame):
        if not isinstance(part, dict) or not isinstance(target, dict):
            return dict(frame_id=frame.get("frame_id"), gaps=["missing_instance_selectors"],
                        delta_px=None, delta_m=None)
        return vision.measure_assembly(frame, part, target, reference, T_reference_camera)
    views = frame if views is None else views
    _validate_masks(views, masks)
    usable, result = _views(views, reference, T_reference_camera, static_scene)
    result.update(pick_xy=None, fixture_xy=None, pick_xyz_m=None, fixture_xyz_m=None, delta_m=None,
                  per_view_m={}, geometry=_geometry(geometry), selection="instance_masks" if masks else "height_candidates")
    if "unknown_temporal_correspondence" in result["gaps"]:
        return _legacy_names(result) if part == "ram" else result
    samples = {"pick": [], "fixture": []}
    for name, patches in _patches(usable, part, masks, result).items():
        result["per_view_m"][name] = {}
        for role in samples:
            if len(patches.get(role, [])):
                points = patches[role]
                result["per_view_m"][name][role + "_xy"] = _xy(points)
                samples[role].append(points)
    for role, group in samples.items():
        if not group:
            result["gaps"].append("missing_" + role)
    if not result["gaps"] and sum(bool(v) for v in result["per_view_m"].values()) < 2:
        result["gaps"].append("insufficient_views")
    if not result["gaps"]:
        for role, group in samples.items():
            points = np.concatenate(group)
            result[role + "_xy"] = _xy(points)
            z = float(np.median(points[:, 2]))
            result["geometry"]["observed"][role + "_median_z_m"] = z
            result[role + "_xyz_m"] = [*result[role + "_xy"], z]
        result["delta_m"] = np.subtract(result["fixture_xyz_m"], result["pick_xyz_m"]).tolist()
    return _legacy_names(result) if part == "ram" else result


def measure_end_levels(frame=None, first=None, second=None, reference=None, T_reference_camera=None,
                       *, views=None, fixture_xy=None, static_scene=False, masks=None, geometry=None,
                       axis_xy=(1., 0.)):
    """Measure the heights of two regions using frame, first, second and reference. With multiple views,
    measure the two end heights along the reference axis_xy (default X) and their absolute difference_mm.
    Prefer masks={camera: part_mask} with a 2D array for the selected instance, e.g. $seg.selected_mask.
    The fixture_xy argument and geometry fields length_m, width_m and source are optional. By default,
    sample the visible extent. The aliases ram_length_m and slot_width_m are supported.
    Measurements alone cannot confirm full visibility of both ends, insertion or locking.
    """
    if views is None and fixture_xy is None and second is not None:
        return vision.measure_end_levels(frame, first, second, reference, T_reference_camera)
    center = first if fixture_xy is None else fixture_xy
    if center is not None and (np.shape(center) != (2,) or not np.isfinite(center).all()):
        raise ValueError("Expected a finite fixture_xy in metres")
    axis = np.asarray(axis_xy, dtype=float)
    norm = np.linalg.norm(axis)
    if axis.shape != (2,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite nonzero axis_xy")
    x, y = axis / norm
    basis = np.array([[x, -y], [y, x]])
    if center is not None:
        center = center @ basis
    views = frame if views is None else views
    _validate_masks(views, masks)
    usable, result = _views(views, reference, T_reference_camera, static_scene)
    geometry = _geometry(geometry)
    result.update(geometry=geometry, axis_xy=[float(x), float(y)],
                  selection="instance_masks" if masks else "height_candidates",
                  center_source="fixture_xy" if center is not None else "visible_extent",
                  status="insufficient_views", per_view_m={}, left_m=None,
                  right_m=None, difference_mm=None, levels_m=None, delta_m=None)
    if "unknown_temporal_correspondence" in result["gaps"]:
        result["status"] = "unknown_temporal_correspondence"
        return result
    hints = geometry["hints"]
    clouds = {}
    for name, (image, pose) in usable.items():
        mask = (masks or {}).get(name)
        if masks and mask is None:
            continue
        points = _foreground(image, pose, mask)
        if len(points):
            points[:, :2] = points[:, :2] @ basis
            clouds[name] = points
    pairs = {}
    if clouds:
        pairs = _end_samples(clouds, center, hints, geometry["observed"])
        if y == 0 and "visible_span_m" in geometry["observed"]:
            geometry["observed"]["visible_span_x_m"] = geometry["observed"]["visible_span_m"]
    result["per_view_m"] = pairs
    if len(pairs) < 2 and "insufficient_views" not in result["gaps"]:
        result["gaps"].append("insufficient_views")
    if not result["gaps"]:
        left, right = np.median(list(pairs.values()), axis=0).tolist()
        result.update(status="measured_only", left_m=left, right_m=right,
                      levels_m=[left, right], delta_m=right-left,
                      difference_mm=abs(right - left) * 1000)
    return result


@wraps(measure_end_levels, assigned=("__doc__",))
def check_ram_edges(*args, **kwargs):
    return _legacy_names(measure_end_levels(*args, **kwargs))


def _end_samples(clouds, center, hints, observed):
    # Use one common window across cameras. Never reinterpret a single visible
    # end in a partial view as an entire part by fitting a new window per view.
    points = np.concatenate(list(clouds.values()))
    y = center[1] if center is not None else np.median(points[:, 1])
    if "width_m" in hints:
        radius = hints["width_m"] / 2
    else:
        distance = np.abs(points[:, 1] - y)
        median = np.median(distance)
        radius = median + 4 * np.median(np.abs(distance - median))
    along = points[np.abs(points[:, 1] - y) <= radius, 0]
    if not len(along) or not np.ptp(along):
        return {}
    x = center[0] if center is not None else (along.min() + along.max()) / 2
    observed["visible_span_m"] = float(np.ptp(along))
    half = hints["length_m"] / 2 if "length_m" in hints else np.max(np.abs(along - x))
    pairs = {}
    for name, part in clouds.items():
        inside = part[np.abs(part[:, 1] - y) <= radius]
        dx = inside[:, 0] - x
        ends = [inside[(side * dx >= half / 2) & (side * dx <= half), 2]
                for side in (-1, 1)]
        if all(len(end) for end in ends):
            pairs[name] = [float(np.percentile(end, 95)) for end in ends]
    return pairs


def register(catalog):
    catalog.register("measure_assembly")(measure_assembly)
    catalog.register("measure_end_levels")(measure_end_levels)
    catalog.register("check_ram_edges", effect="measure_end_levels")(check_ram_edges)
