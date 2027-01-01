"""Read-only, class-independent search regions from one registered RGB-D exposure."""
import cv2
import numpy as np


def _depth_relief(depth, *, keep_support=False):
    """Estimate local background behind protrusions, without filling missing samples."""
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return
    z = np.where(valid, depth, 0).astype(np.float32)
    smooth = cv2.medianBlur(z, 5)
    valid &= smooth > 0
    if not valid.any():
        return
    # A fine neighbourhood preserves thin objects. If nothing stands out,
    # a coarser one can span broader surfaces. No assumed depth or part size.
    short = min(z.shape)
    for radius in (max(1, short // 32), max(1, short // 4)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2*radius+1, 2*radius+1))
        relief = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel) - smooth
        q1, q3 = np.percentile(relief[valid], [25, 75])
        fence = float(q3 + 1.5 * (q3 - q1))  # Tukey upper fence, in metres for this view.
        raised = valid & (relief > fence)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(raised.astype(np.uint8))
        found = False
        for i in sorted(range(1, n), key=lambda j: -int(stats[j, cv2.CC_STAT_AREA])):
            x, y, w, h, area = map(int, stats[i])
            if min(w, h) < 2:
                continue
            region = np.s_[y:y+h, x:x+w]
            support = labels[region] == i
            evidence = dict(support_pixels=area, median_depth_m=float(np.median(z[region][support])),
                            median_relief_m=float(np.median(relief[region][support])), fence_m=fence)
            if keep_support:
                yield (x, y, w, h), evidence, support
            else:
                yield (x, y, w, h), evidence
            found = True
        if found:
            return


def _rgb_contours(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    peak = float(grad.max())
    if not peak:
        return
    level, _ = cv2.threshold(cv2.convertScaleAbs(grad, alpha=255 / peak), 0, 255, cv2.THRESH_OTSU)
    high = level * peak / 255
    edges = cv2.Canny(gray, high/2, high, L2gradient=True)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area <= 0:
            break
        x, y, w, h = cv2.boundingRect(contour)
        support = np.count_nonzero(edges[y:y+h, x:x+w])
        yield (x, y, w, h), dict(contour_area_px=area, edge_pixels=int(support))


def discover_regions(frame, roi_xyxy=None):
    """Propose unclassified boxes from local depth relief and RGB contours without SAM.

    Input and output boxes use original image [x1,y1,x2,y2] pixels, end exclusive.
    Inspect the evidence before using a box prompt. No identity or grasp is verified.
    """
    rgb = np.asarray(frame["rgb"])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected an RGB uint8 image")
    height, width = rgb.shape[:2]
    roi = [0, 0, width, height] if roi_xyxy is None else roi_xyxy
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(type(v) is not int for v in roi)
            or not (0 <= roi[0] < roi[2] <= width and 0 <= roi[1] < roi[3] <= height)):
        raise ValueError("Expected roi_xyxy within the original image")
    left, top, right, bottom = roi
    crop = np.s_[top:bottom, left:right]
    sources = {}
    if frame.get("depth") is not None:
        depth = np.asarray(frame["depth"])
        if depth.shape != (height, width):
            raise ValueError("Expected depth aligned to the RGB image")
        sources["depth_relief"] = _depth_relief(depth[crop])
    sources["rgb_contour"] = _rgb_contours(rgb[crop])
    boxes = []
    seen = set()
    for method, regions in sources.items():
        count = 0
        for (x, y, w, h), evidence in regions:
            box = (left+x, top+y, left+x+w, top+y+h)
            if box in seen:
                continue
            seen.add(box)
            boxes.append(dict(box_xyxy=list(box), method=method, evidence=evidence))
            count += 1
            if count == 3:  # Keep the planner payload small and both sources represented.
                break
    # NPZ replay stores string metadata as zero-dimensional arrays.
    metadata = {key: np.asarray(frame.get(key)).tolist() for key in ("camera", "frame_id")}
    return dict(**metadata, roi_xyxy=list(roi), identity_confirmed=False,
                candidates=boxes, gaps=[] if boxes else ["no_region_candidates"])


def register(catalog):
    catalog.register("discover_regions", "region_proposals")(discover_regions)
