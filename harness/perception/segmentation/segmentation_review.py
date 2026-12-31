"""Local review files for SAM3. Never attach images or paths to planner observations."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

from harness.runtime.journal import compact
from harness.perception.segmentation.segmentation_gallery import gallery


def _png(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Cannot write {path.name}")


def _write(folder, rgb, enhanced, result, metadata):
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    _png(folder / "original.png", bgr)
    if enhanced is not None:
        _png(folder / "contrast.png", cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
    overlay = bgr.copy()
    if result.get("box_xyxy"):
        x1, y1, x2, y2 = result["box_xyxy"]
        cv2.rectangle(overlay, (x1, y1), (x2-1, y2-1), (255, 205, 40), 1)
    if result.get("roi_xyxy"):
        x1, y1, x2, y2 = result["roi_xyxy"]
        _png(folder / "crop.png", bgr[y1:y2, x1:x2])
        cv2.rectangle(overlay, (x1, y1), (x2-1, y2-1), (255, 205, 40), 1)
    chosen = result["selection"]["selected_index"]
    for obj, mask in zip(result["objects"], result["masks"]):
        i = obj["index"]
        x, y, w, h = obj["bbox_px"]
        alpha = mask.astype(np.uint8) * 255
        _png(folder / f"mask_{i:03d}.png", alpha)
        crop = np.s_[y:y+h, x:x+w]
        cutout = np.dstack((bgr[crop], alpha[crop]))
        cutout[~mask[crop]] = 0
        _png(folder / f"cutout_{i:03d}.png", cutout)
        color = ((60, 220, 60), (0, 160, 255), (245, 80, 215), (230, 210, 0))[i % 4]
        overlay[mask] = (bgr[mask] + np.asarray(color, dtype=np.uint16)) // 2
        cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), color, 2 if i == chosen else 1)
        label = f"#{i} {obj['score']:.3f}"
        point = (max(0, min(x, bgr.shape[1]-95)), max(14, y-4))
        for ink, thickness in (((0, 0, 0), 3), (color, 1)):
            cv2.putText(overlay, label, point, cv2.FONT_HERSHEY_SIMPLEX, .48, ink, thickness, cv2.LINE_AA)
    if result["masks"] or result.get("roi_xyxy") or result.get("box_xyxy"):
        _png(folder / "overlay.png", overlay)
    (folder / "metadata.json").write_text(
        json.dumps(compact(metadata), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def record_segmentation(ctx, frame, result, threshold, enhanced, cached):
    """Publish one complete directory per tool call, including empty detections."""
    if os.getenv("HARNESS_SAVE_SAM3", "1") == "0":
        return
    fields = dict(path=ctx.path, camera=result["camera"], frame_id=result["frame_id"],
                  prompt=result["prompt"], roi_xyxy=result["roi_xyxy"], purpose=result["purpose"],
                  selected_index=result["selection"]["selected_index"], advice_id=result.get("advice_id"),
                  instances=len(result["objects"]), cached=cached)
    try:
        now = datetime.now(timezone.utc)
        root = Path(ctx.session.library).parent / "sam3" / ctx.job["id"]
        root.mkdir(parents=True, exist_ok=True)
        final = root / (now.strftime("%Y%m%dT%H%M%S.%fZ_") + uuid4().hex[:12])
        metadata = {k: v for k, v in result.items() if k != "masks"}
        metadata.update(fields, job_id=ctx.job["id"],
                        round=ctx.job.get("main_rounds", ctx.job.get("requests", 0)),
                        request_kind=ctx.job.get("request_kind"), model_requests=ctx.job.get("requests", 0),
                        saved_at=now.isoformat(), threshold=threshold,
                        shape_hw=np.shape(frame["rgb"])[:2], time_s=frame.get("time_s"),
                        calibration_version=frame.get("calibration_version"))
        with TemporaryDirectory(dir=root, prefix=".saving-") as temp:
            folder = Path(temp) / "review"
            folder.mkdir(mode=0o700)
            _write(folder, frame["rgb"], enhanced, result, metadata)
            folder.rename(final)
            try:
                index = Path(temp) / "index.html"
                index.write_text(gallery(root, sorted(root.glob("*/metadata.json"))), encoding="utf-8")
                index.replace(root / "index.html")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                ctx.event("sam3_review_error", **fields, error=f"index.html: {exc}")
    except Exception as exc:
        # Diagnostics must not change a valid observation into a failed robot step.
        ctx.event("sam3_review_error", **fields, error=f"{type(exc).__name__}: {exc}")
    else:
        ctx.event("sam3_review", **fields, directory=str(final))
