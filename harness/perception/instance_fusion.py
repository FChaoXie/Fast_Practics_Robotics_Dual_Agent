"""Local association of one projected instance. Never issue grasp or motion evidence."""
from __future__ import annotations

import cv2
import numpy as np

from harness.perception import vision


def _shape(mask):
    """Quantized occupancy of an 8×8 grid in the component's own bounding box."""
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    if min(w, h) < 3 or np.count_nonzero(mask) < 9:
        raise ValueError("insufficient silhouette")
    cells = cv2.resize(mask[y:y+h, x:x+w].astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA)
    return np.rint(255 * cells).astype(np.uint8).ravel()


def describe_instance(frame, mask):
    """Store robust foreground colors and normalized shape, never transferable pixels or depth."""
    rgb = np.asarray(frame["rgb"])
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return
    selected = vision.binary_mask(mask, rgb.shape[:2])
    if np.count_nonzero(selected) < 9:
        return
    shape = _shape(selected)
    low, high = np.percentile(rgb[selected], [20, 80], axis=0)
    return dict(low=low.tolist(), high=high.tolist(), occupancy=shape.tolist())


def _valid_box(box, width, height):
    return (isinstance(box, (list, tuple)) and len(box) == 4 and all(type(x) is int for x in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def _coverage(bounds, box):
    """Intersection as a fraction of the observed component's bounding box."""
    x, y, w, h = bounds
    return (max(0, min(x+w, box[2])-max(x, box[0])) *
            max(0, min(y+h, box[3])-max(y, box[1]))) / (w*h)


def _components(rgb, box, reviewed, appearance):
    # A review on the current exposure may supply an appearance seed for a legacy
    # record. It cannot override conflicting stored colors or create a mask.
    if appearance:
        low, high = np.asarray([appearance["low"], appearance["high"]], dtype=float)
        shape = np.asarray(appearance["occupancy"], dtype=float)
        if (low.shape != (3,) or shape.shape != (64,) or not np.isfinite(shape).all()
                or not np.isfinite([low, high]).all() or (low > high).any()):
            raise ValueError("invalid appearance")
    else:
        x, y, a, b = reviewed
        dx, dy = (a-x)//3, (b-y)//3
        low, high = np.percentile(rgb[y+dy:b-dy, x+dx:a-dx], [20, 80], axis=(0, 1))

    # Search beyond the predicted edges. Never clip the result to either prompt:
    # doing so would hide a slip and make the apparent center follow the TCP.
    left, top, right, bottom = box
    w, h = right-left, bottom-top
    x0, y0 = max(0, left-w), max(0, top-h)
    crop = rgb[y0:bottom+h, x0:right+w]
    colors = vision.color_mask(crop, low-6, high+6)
    clean = cv2.morphologyEx(colors.view(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(clean)
    for i in range(1, n):
        x, y, a, b, count = map(int, stats[i])
        bounds = [x+x0, y+y0, a, b]
        if (count < 9 or not .45*w <= a <= 1.6*w or not .45*h <= b <= 1.6*h
                or _coverage(bounds, box) < .25):
            continue
        if reviewed is not None and (_coverage(bounds, reviewed) < .65
                or a < .55 * (reviewed[2]-reviewed[0]) or b < .55 * (reviewed[3]-reviewed[1])):
            continue
        # Close small gaps within this component only. Never merge neighboring instances.
        part = ids[y:y+b, x:x+a] == i
        padded = np.pad(part.view(np.uint8), 3)
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = cv2.drawContours(closed, contours, -1, 1, -1)[3:-3, 3:-3].astype(bool)
        if count < .65 * filled.sum():
            continue
        if appearance:
            current = _shape(filled)
            overlap = np.minimum(shape, current).sum() / np.maximum(shape, current).sum()
            if overlap < .6:
                continue
        yield bounds, filled


def _support(depth, selected, focal, expected):
    """Check a coherent measured surface without picking pixels by desired motion."""
    valid = selected & (depth > 0) & np.isfinite(depth)
    if valid.sum() < max(9, .75 * selected.sum()):
        return
    z = float(np.median(depth[valid]))
    pitch = z / focal
    # A connected surface may be slanted. Compare adjacent samples instead of
    # cropping to a thin band around the predicted depth or the gripper.
    seed = cv2.minMaxLoc(cv2.distanceTransform(valid.view(np.uint8), cv2.DIST_L2, 3))[3]
    region = np.pad((~valid).view(np.uint8), 1, constant_values=1)
    cv2.floodFill(np.array(depth, dtype=np.float32, copy=True), region, seed, 0,
                  4*pitch, 4*pitch, flags=4 | (2 << 8) | cv2.FLOODFILL_MASK_ONLY)
    supported = int(np.count_nonzero(region == 2))
    if supported < .85 * valid.sum() or abs(z - expected) > .25 * expected:
        return
    return dict(supported_pixels=supported, median_m=z)


def find_instance(frame, reference, box_xyxy, *, reviewed_box=None):
    """Associate one live component after caller checks instance, epoch and fresh projection.

    A model can narrow competing associations, but cannot synthesize the returned
    mask or sensor position. Original task quality and motion checks still apply.
    """
    from harness.perception.active_view import _reference_camera

    info = dict(methods=[], gaps=["instance_relocalization_required"])
    appearance = reference.get("appearance")
    if not appearance and reviewed_box is None:
        info["reason"] = "missing_appearance"
        return None, info
    try:
        rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth"])
        h, w = depth.shape
        if (rgb.dtype != np.uint8 or rgb.shape != (h, w, 3)
                or not _valid_box(box_xyxy, w, h)
                or reviewed_box is not None and not _valid_box(reviewed_box, w, h)):
            return None, info
        camera = _reference_camera(frame, reference["arm"])
        points = np.linalg.solve(camera, np.asarray(reference["points"]).T).T
        focal = min(np.diag(np.asarray(frame["K"], dtype=float))[:2])
        if (points.shape != (4, 4) or not np.isfinite(points).all() or np.any(points[:, 2] <= 0)
                or not np.isfinite(focal) or focal <= 0):
            return None, info
        expected = float(np.median(points[:, 2]))
        found = []
        for bounds, candidate in _components(rgb, box_xyxy, reviewed_box, appearance):
            x, y, a, b = bounds
            support = _support(depth[y:y+b, x:x+a], candidate, focal, expected)
            if support:
                found.append((bounds, candidate, support))
        info["candidates"] = [bounds for bounds, _, _ in found[:6]]
        if len(found) > 1:
            info.update(gaps=["ambiguous_instance"], reason="multiple_supported_surfaces")
            return None, info
        if not found or _coverage(found[0][0], box_xyxy) < .5:
            info["reason"] = "inconclusive_rgbd_support"
            return None, info
        (x, y, a, b), selected, support = found[0]
        mask = np.zeros((h, w), dtype=bool)
        mask[y:y+b, x:x+a] = selected
        methods = ["rgb_component", "depth_support", "projected_footprint"]
        if reviewed_box is not None:
            methods.append("model_review")
        return mask, dict(info, gaps=[], methods=methods, **support)
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, cv2.error, np.linalg.LinAlgError):
        info["reason"] = "invalid_rgbd_reference"
        return None, info
