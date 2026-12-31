"""Image-space evidence for text-guided instance selection on one RGB-D frame."""
import math

import cv2
import numpy as np

from harness.planner.advice import is_memory_module
from harness.perception.vision import depth_stats

_DIRECTIONS = {
    "lower_left": (-1, 1), "lower_right": (1, 1),
    "upper_left": (-1, -1), "upper_right": (1, -1),
    "left": (-1, 0), "right": (1, 0), "above": (0, -1), "below": (0, 1),
}


def search_roi(reference_mask, direction):
    """Half-open (x1, y1, x2, y2) crop around the indicated side of a reference."""
    dx, dy = _DIRECTIONS[direction]
    mask = np.asarray(reference_mask, dtype=bool)
    height, width = mask.shape
    y, x = np.nonzero(mask)
    if not x.size:
        raise ValueError("reference_not_found")
    u, v, w, h = cv2.boundingRect(mask.view(np.uint8))
    # A tilted board need not occupy the corners of its axis-aligned box.
    # The directional extremum belongs to the actual reference silhouette.
    anchor = np.argmax(dx * x / w + dy * y / h)
    rx, ry = max(2, math.ceil(w / 3)), max(2, math.ceil(2 * h / 3))
    x1, x2 = (x[anchor] - rx, x[anchor] + rx + 1) if dx else (u - rx, u + w + rx)
    y1, y2 = (y[anchor] - ry, y[anchor] + ry + 1) if dy else (v - ry, v + h + ry)
    return max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2))


def _describe(mask, score, index, depth, reference, direction, roi):
    points = cv2.findNonZero(mask.view(np.uint8))
    _, (a, b), _ = cv2.minAreaRect(points)
    stats = depth_stats(depth, mask)
    row = dict(index=index, score=float(score), bbox_px=list(cv2.boundingRect(points)),
               aspect_ratio=(max(a, b) + 1) / (min(a, b) + 1),
               depth_m=stats["median_m"], valid_fraction=stats["valid_fraction"], valid_pixels=stats["valid_pixels"],
               depth_spread_m=stats["spread_m"], crop_edges=[], rejected=[])
    if roi is not None:
        x1, y1, x2, y2 = roi
        x, y, w, h = row["bbox_px"]
        edges = (("left", x == x1 > 0), ("top", y == y1 > 0),
                 ("right", x + w == x2 < mask.shape[1]), ("bottom", y + h == y2 < mask.shape[0]))
        row["crop_edges"] = [name for name, touched in edges if touched]
    if reference is not None:
        # Compare like fields of view. A cropped prediction of the whole
        # visible board can occupy only a small part of its full image mask.
        visible, predicted = reference, mask
        if roi is not None:
            x1, y1, x2, y2 = roi
            visible, predicted = reference[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        intersection = np.count_nonzero(predicted & visible)
        row["reference_iou"] = intersection / np.count_nonzero(predicted | visible)
        # A small component inside a larger reference is legitimate. Only the
        # *symmetric* overlap can identify two descriptions of the same mask.
        if row["reference_iou"] >= .8:
            row["rejected"].append("reference_conflict")
        if direction:
            dx, dy = _DIRECTIONS[direction]
            u, v, w, h = cv2.boundingRect(reference.view(np.uint8))
            xs, ys = points.reshape(-1, 2).T  # OpenCV can return Nx2 or Nx1x2.
            # Test the silhouette rather than only its centroid. A tilted part
            # can straddle the image midline of the reference.
            in_direction = ((xs - (u + (w - 1) / 2)) * dx >= 0) & ((ys - (v + (h - 1) / 2)) * dy >= 0)
            row["direction_fraction"] = float(in_direction.mean())
            if not in_direction.any():
                row["rejected"].append("direction_conflict")
    elif direction:
        row["rejected"].append("reference_not_found")
    return row


def _mixed_depth(depth, masks, row, other):
    """Detect a superset including a separate, disjoint band of measured depth."""
    x, y, w, h = row["bbox_px"]
    u, v, a, b = other["bbox_px"]
    # Ignore spatially separate masks before doing any pixel comparisons.
    if not (x <= u and y <= v and u + a <= x + w and v + b <= y + h):
        return False
    # A lone return or sparse missing pixels do not establish a second surface.
    if min(other["valid_pixels"], row["valid_pixels"] - other["valid_pixels"]) < 3:
        return False
    crop = np.s_[y:y+h, x:x+w]
    outer, inner = masks[row["index"]][crop], masks[other["index"]][crop]
    if np.any(inner & ~outer):
        return False
    obj = depth_stats(depth[crop], inner)
    extra = depth_stats(depth[crop], outer & ~inner)
    return obj["p95_m"] < extra["p05_m"] or extra["p95_m"] < obj["p05_m"]


def evaluate_candidates(frame, masks, scores, target, *, reference_mask=None, direction=None, roi=None, box=None):
    """Explain an image association without changing mask order or authorizing a grasp.

    Scores are recorded but never break ties. Depth can disambiguate a union
    mask enclosing a separate surface. Missing depth is neutral.
    """
    masks = [np.asarray(mask, dtype=bool) for mask in masks]
    if not masks:
        return dict(selected_index=None, reason="target_not_found", candidates=[])
    reference = np.asarray(reference_mask, dtype=bool) if reference_mask is not None else None
    if reference is not None and not reference.any():
        reference = None
    depth = frame.get("depth")
    depth = np.asarray(depth) if np.shape(depth) == masks[0].shape else None
    rows = [_describe(mask, scores[i], i, depth, reference, direction, roi) for i, mask in enumerate(masks)]
    if box is not None:
        x1, y1, x2, y2 = box
        for row, mask in zip(rows, masks):
            hits = np.count_nonzero(mask[y1:y2, x1:x2])
            row["prompt_box_fraction"] = hits / np.count_nonzero(mask)
            # The positive box describes a whole instance. A board that merely
            # clips one corner of the prompt is not the prompted component.
            if row["prompt_box_fraction"] < .5:
                row["rejected"].append("outside_prompt_box")
    eligible = [r for r in rows if not r["rejected"]]
    reason = "box_prompt" if box is not None else "single_instance"
    if not eligible:
        reason = rows[0]["rejected"][0]
    elif len(rows) > 1 and box is None:
        by_direction = any("direction_conflict" in r["rejected"] for r in rows)
        reason = "direction_match" if by_direction else "distinct_from_reference"
    if len(eligible) > 1 and depth is not None:
        for row in eligible:
            if any(_mixed_depth(depth, masks, row, other) for other in eligible if other is not row):
                row["rejected"].append("mixed_depth")
        eligible = [r for r in eligible if not r["rejected"]]
        reason = "depth_separation"
    if len(eligible) > 1 and is_memory_module(target):
        # A comparative cue only. Do not discard a unique foreshortened view.
        elongated = [r for r in eligible if r["aspect_ratio"] >= 2]
        if elongated:
            for row in eligible:
                if row not in elongated:
                    row["rejected"].append("shape_mismatch")
            eligible = elongated
            reason = "shape_match"
    if len(eligible) > 1:
        reason = "ambiguous_instance"
    return dict(selected_index=eligible[0]["index"] if len(eligible) == 1 else None,
                reason=reason, candidates=rows)
