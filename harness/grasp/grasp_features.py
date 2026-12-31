"""Local RGB-D landmarks for comparing the same object across grasp observations.

Matching uses object appearance and inter-landmark distances alone. A large
translation relative to the gripper must remain observable as a large error.
Missing or inconclusive landmarks leave the original point comparison in use.
"""
from __future__ import annotations

from base64 import b64decode, b64encode

import numpy as np


# One checkpoint holds at most 48 normalized 9x9 descriptors and their measured
# base coordinates. The little-endian layout is versioned for replay.
_SIDE = 9
_MIN, _MAX = 4, 48
_SAMPLE = np.dtype([("xyz", "<f8", 3), ("uv", "<f4", 2), ("patch", "i1", _SIDE ** 2)])


def _pose(matrix):
    t = np.asarray(matrix, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0., 0., 0., 1.])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(t[:3, :3]) <= 0):
        raise ValueError("Missing rigid pose")
    return t


def extract_features(frame, mask):
    """Return a compact, JSON-safe set of masked 3D corners, or None."""
    try:
        import cv2
        from harness.perception.vision import _rays, _transform, binary_mask
    except (ImportError, OSError):
        return None
    try:
        rgb = np.asarray(frame["rgb"])
        depth = np.asarray(frame["depth"])
        if rgb.dtype != np.uint8 or depth.ndim != 2 or rgb.shape != (*depth.shape, 3):
            return None
        selected = binary_mask(mask, depth.shape)
        K = np.asarray(frame["K"], dtype=float)
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            return None
        transform = _pose(frame["T_base_camera"])
        x, y, w, h = cv2.boundingRect(selected.astype(np.uint8))
        if min(w, h) < _SIDE:
            return None
        # The whole patch must lie in the current instance. A moving finger,
        # mask contour or background edge is not a landmark on the object.
        region = selected[y:y + h, x:x + w].astype(np.uint8)
        interior = cv2.erode(region, np.ones((_SIDE, _SIDE), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)
        gray = cv2.cvtColor(rgb[y:y + h, x:x + w], cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, _MAX, .01, 4., mask=interior)
        if corners is None or len(corners) < _MIN:
            return None
        uv = corners.reshape(-1, 2).astype(int)
        dy, dx = np.indices((_SIDE, _SIDE)) - _SIDE // 2
        patches = gray[uv[:, 1, None] + dy.ravel(), uv[:, 0, None] + dx.ravel()].astype(float)
        patches -= patches.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(patches, axis=1)
        uv += [x, y]
        # Require local depth support at the corner, rejecting mixed surfaces
        # at occlusions. Scale the neighborhood by the physical pixel pitch.
        dy, dx = np.indices((3, 3)) - 1
        depths = depth[uv[:, 1, None] + dy.ravel(), uv[:, 0, None] + dx.ravel()]
        finite = (depths > 0) & np.isfinite(depths)
        usable = finite[:, 4] & (finite.sum(axis=1) >= 7)
        if usable.sum() < _MIN:
            return None
        z = np.zeros(len(uv))
        z[usable] = np.nanmedian(np.where(finite[usable], depths[usable], np.nan), axis=1)
        pitch = z / min(K[0, 0], K[1, 1])
        supported = finite & (np.abs(depths - z[:, None]) <= 4 * pitch[:, None])
        valid = (norms > 0) & supported[:, 4] & (supported.sum(axis=1) >= 7)
        if valid.sum() < _MIN:
            return None
        rays = _rays(uv[valid], K, frame.get("D"))
        points = _transform(rays * z[valid, None], transform)
        if not np.isfinite(points).all():
            return None
        samples = np.empty(len(points), dtype=_SAMPLE)
        samples["xyz"], samples["uv"] = points, uv[valid]
        samples["patch"] = np.rint(127 * patches[valid] / norms[valid, None])
        return dict(version=1, frame_id=frame.get("frame_id"), count=len(samples),
                    span_px=float(np.hypot(w, h)), pitch_m=float(np.median(pitch[valid])),
                    data=b64encode(samples.tobytes()).decode("ascii"))
    except (KeyError, TypeError, ValueError, OverflowError, cv2.error):
        return None


def _decode(observation):
    item = observation["tracking_features"]
    if (not isinstance(item, dict) or item.get("version") != 1
            or item.get("frame_id") != observation.get("frame_id")
            or not isinstance(item["data"], str) or len(item["data"]) > 2 * _MAX * _SAMPLE.itemsize):
        raise ValueError("Missing or unsupported feature record")
    points = np.frombuffer(b64decode(item["data"], validate=True), dtype=_SAMPLE)
    pitch, span = float(item["pitch_m"]), float(item["span_px"])
    if (len(points) != item["count"] or not _MIN <= len(points) <= _MAX
            or not np.isfinite([pitch, span]).all() or min(pitch, span) <= 0
            or not np.isfinite(points["xyz"]).all() or not np.isfinite(points["uv"]).all()):
        raise ValueError("Invalid feature geometry")
    patches = points["patch"].astype(float)
    norm = np.linalg.norm(patches, axis=1, keepdims=True)
    if not norm.all():
        raise ValueError("Empty descriptor")
    return points, patches / norm, pitch, span


def _distinct(distances):
    # Reciprocal matching alone leaves ties on repeated chip/contact patterns.
    # Require normalized correlation >= .70 and a nearest/second ratio < .80.
    first, second = np.partition(distances, 1, axis=1)[:, :2].T
    return (first <= .60) & (first < .8 ** 2 * second)


def _distributed(uv, span):
    # A lone visible edge or a small textured patch on one finger cannot
    # establish object motion. Require support across the selected instance.
    centered = uv - uv.mean(axis=0)
    axes = np.linalg.svd(centered, compute_uv=False)
    return np.linalg.norm(np.ptp(uv, axis=0)) >= .40 * span and axes[1] >= np.sqrt(len(uv))


def _lengths(xyz):
    return np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)


def feature_motion(before, after):
    """Estimate motion of robustly matched landmarks, never using a pass threshold.

    The median signed residual measures common displacement. The 90th
    percentile of individual errors also reports nonuniform motion, e.g.
    rotation about the object's center. All distances are in metres.
    """
    if not before.get("tracking_features") or not after.get("tracking_features"):
        return None
    if before.get("frame_id") and before["frame_id"] == after.get("frame_id"):
        return None
    if any(before.get(k) != after.get(k) for k in ("camera", "arm", "calibration_version")):
        return None
    try:
        a, fa, pitch_a, span_a = _decode(before)
        b, fb, pitch_b, span_b = _decode(after)
        distances = np.maximum(0., 2. - 2. * (fa @ fb.T))
        nearest = distances.argmin(axis=1)
        rows = np.flatnonzero(_distinct(distances) & _distinct(distances.T)[nearest] &
                              (distances.argmin(axis=0)[nearest] == np.arange(len(a))))
        matches = len(rows)
        if matches < _MIN:
            return None
        a, b = a[rows], b[nearest[rows]]
        # Only shape is used to reject mismatches. No gripper position,
        # motion magnitude or direction contributes to selecting inliers.
        delta = np.abs(_lengths(a["xyz"]) - _lengths(b["xyz"]))
        compatible = delta <= 4 * max(pitch_a, pitch_b)
        # Each point must agree with at least two thirds of its other peers.
        keep = 3 * (compatible.sum(axis=1) - 1) >= 2 * (matches - 1)
        a, b = a[keep], b[keep]
        if (len(a) < _MIN or 3 * len(a) < 2 * matches
                or not _distributed(a["uv"], span_a) or not _distributed(b["uv"], span_b)):
            return None
        motion = _pose(after["T_base_tcp"]) @ np.linalg.inv(_pose(before["T_base_tcp"]))
        predicted = a["xyz"] @ motion[:3, :3].T + motion[:3, 3]
        residuals = b["xyz"] - predicted
        residual = np.median(residuals, axis=0)
        errors = np.linalg.norm(residuals, axis=1)
        if not np.isfinite(errors).all():
            return None
        return dict(residual_m=residual.tolist(), error_m=float(np.linalg.norm(residual)),
                    rise_m=float(np.median(b["xyz"][:, 2] - a["xyz"][:, 2])),
                    matches=matches, inliers=len(a), median_error_m=float(np.median(errors)),
                    p90_error_m=float(np.percentile(errors, 90)),
                    spread_m=float(np.median(np.linalg.norm(residuals - residual, axis=1))))
    except (KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        return None
