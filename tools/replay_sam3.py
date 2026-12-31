"""Compare prompts and thresholds on exactly one RGB exposure. No robot backend or planner."""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np

from harness.advice import remember_advice, search_hint
from harness.cell import ROOT
from harness.journal import compact
from harness.learned_vision import Sam3, _segment
from harness.segmentation_candidates import search_roi
from harness.segmentation_search import search, segment_once


def read_frame(image, camera=None):
    """Keep original camera coordinates, exposure ID and sensor depth when available."""
    frame = {}
    if Path(image).suffix.lower() == ".npz":
        with np.load(image, allow_pickle=False) as data:
            for name in ("rgb", "depth", "camera", "frame_id", "time_s", "calibration_version"):
                if name in data:
                    a = data[name]
                    frame[name] = a.item() if a.ndim == 0 else a
    else:
        raw = cv2.imread(str(image))
        if raw is None:
            raise ValueError(f"Cannot read {image}")
        frame["rgb"] = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    frame["camera"] = camera or frame.get("camera") or Path(image).stem
    if not frame.get("frame_id"):
        frame["frame_id"] = sha256(frame["rgb"].tobytes()).hexdigest()
    return frame


def compare(image, output, prompts=None, thresholds=None, *, roi=None, reference=None, direction=None,
            predictor=None, advice=None, target="RAM stick", camera=None, box=None):
    frame = read_frame(image, camera)
    rgb = frame["rgb"]
    if roi is not None:
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= rgb.shape[1] and 0 <= y1 < y2 <= rgb.shape[0] and min(x2-x1, y2-y1) >= 2):
            raise ValueError("ROI must lie inside the image and contain at least two rows and columns")
    if direction and not reference:
        raise ValueError("A direction requires a reference")
    if os.environ.get("HARNESS_SAVE_SAM3") == "0":
        raise ValueError("Unset HARNESS_SAVE_SAM3=0 for this offline export")
    output = Path(output)
    uid = uuid4().hex
    root = output / "sam3" / uid
    model = Sam3() if predictor is None else predictor

    def predict(view, prompt, threshold, _roi):
        return _segment(model, view, prompt, threshold), False

    def event(kind, **fields):
        if kind == "sam3_review_error":
            raise OSError(fields["error"])

    ctx = SimpleNamespace(job={"id": uid}, path="reference", session=SimpleNamespace(library=output/"library"),
                          event=event)
    if box is not None:
        if prompts or thresholds or roi or reference or direction or advice:
            raise ValueError("Use --box with --target separately from --advice or crop comparisons")
        ctx.path = "box"
        result = search(ctx, frame, target, .5, predict, box_xyxy=box)
    elif advice is not None:
        if prompts or thresholds or roi or reference or direction:
            raise ValueError("Use --advice separately from fixed prompt, threshold or ROI comparisons")
        ctx.path = "guided"
        ctx.job["task"] = {"goal": target}
        ctx.job["failure"] = {"step": {"args": {"target": target}}}
        remember_advice(ctx.job, dict(text=advice, question="offline-advice", version=0))
        if not search_hint(ctx.job, target, frame["camera"]):
            raise ValueError("No matching search hint. Check --target, --camera and --advice")
        result = search(ctx, frame, target, .5, predict)
    if advice is not None or box is not None:
        report = dict(image=str(image), frame_id=frame["frame_id"], advice=ctx.job.get("human_advice", []),
                      result=compact({k: v for k, v in result.items() if k != "masks"}))
        (root/"result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return root, report
    prompts = prompts or ["RAM stick", "RAM module"]
    thresholds = thresholds or [.5, .1]
    anchor = None
    if reference:
        found = segment_once(ctx, frame, reference, reference, .5, predict, purpose="reference")
        if found["gaps"]:
            raise ValueError(f'{found["gaps"]} in {root}')
        anchor = found["masks"][0]
        if roi is None and direction:
            roi = search_roi(anchor, direction)
    rows = []
    for i, (prompt, threshold) in enumerate(product(prompts, thresholds)):
        ctx.path = f"comparison/{i}"
        result = segment_once(ctx, frame, prompt, prompt, threshold, predict, purpose="diagnostic",
                              roi=roi, reference=anchor, direction=direction)
        rows.append(dict(prompt=prompt, threshold=threshold, method=result["segment_method"],
                         scores=result["scores"], selected_index=result["selection"]["selected_index"],
                         reason=result["selection"]["reason"]))
    report = dict(image=str(image), frame_id=frame["frame_id"], roi_xyxy=roi, rows=rows)
    (root/"comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return root, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare offline SAM3 predictions on the same image and region using local weights and no device connections.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--box", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Give SAM3 a positive prompt box on the full frame in original pixel coordinates")
    parser.add_argument("--reference")
    parser.add_argument("--direction", choices=["lower_left", "lower_right", "upper_left", "upper_right",
                                               "left", "right", "above", "below"])
    parser.add_argument("--prompts", nargs="+")
    parser.add_argument("--thresholds", type=float, nargs="+")
    parser.add_argument("--camera", help="Source camera name, defaults to the image filename without its extension")
    parser.add_argument("--advice", help="Replay automatic search using a human hint, separate from the manual crop comparison")
    parser.add_argument("--target", default="RAM stick", help="Object to find during automatic search")
    args = parser.parse_args()
    root, report = compare(**vars(args))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(root/"index.html")
