"""One camera exposure and local SAM3. No arm connection, planner, or motion commands."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.advice import remember_advice, search_hint
from harness.cell import ROOT
from harness.execution import Invocation
from harness.journal import compact
from harness.learned_vision import _predict, _segment
from harness.segmentation_search import segment_once
from tools.replay_sam3 import read_frame


def capture(camera="left_wrist", target="RAM stick", advice=None, output=ROOT/"outputs", replay_frame=None):
    if replay_frame is not None:
        frame = read_frame(replay_frame)
        cell = Workcell(*read_cell("replay"))
    else:
        with Workcell(*read_cell("piper")) as cell:
            print(f"Capturing a frame from {camera} with no arm connection", flush=True)
            frame = cell.capture(camera, discard_buffer=True)
    # Release the camera before model loading. Keep the original even if inference fails.
    with closing(Journal(":memory:")) as db:
        session = ToolSession(cell, journal=db, library=Path(output)/"library", planner_mode="local")
        job = session._create(dict(goal=f"Find {target} in the motherboard scene"))
        root = Path(output)/"sam3"/job["id"]
        root.mkdir(parents=True, exist_ok=False)
        photo = root/(f"{camera}.png" if replay_frame is None else "original.png")
        if not cv2.imwrite(str(photo), cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {photo}")
        print(photo, flush=True)
        if replay_frame is None:
            np.savez_compressed(root/"frame.npz", **{k: v for k, v in frame.items() if v is not None})
        if advice:
            job["failure"] = {"step": {"args": {"target": target}}}
            remember_advice(job, dict(text=advice, question="camera-test", version=0))
            if not search_hint(job, target, frame["camera"]):
                print("The hint did not match this camera and target. Searching the full image.", flush=True)
        result = Invocation(session, job, "direct").invoke("segment", dict(frame=frame, target=target))
        report = compact({k: v for k, v in result.items() if k != "masks"})
        regions = result.get("search_recovery", {}).get("regions", {}).get("candidates", [])
        if regions and result["gaps"]:
            # Preview one proposal locally. Do not turn a box-conditioned mask
            # into evidence of identity or replace the initial failed search.
            def predict(view, prompt, threshold, _roi):
                def infer(data, text, cutoff):
                    return _predict("segment", data, text, cutoff)
                return _segment(infer, view, prompt, threshold), False

            preview = segment_once(Invocation(session, job, "direct.preview"), frame, target, target, .5,
                                   predict, purpose="region_preview", box=regions[0]["box_xyxy"])
            report["region_preview"] = dict(method=regions[0]["method"], box_xyxy=preview["box_xyxy"],
                                            selection=preview["selection"], identity_confirmed=False)
        if replay_frame is not None:
            report["replay_frame"] = str(replay_frame)
        (root/"result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return root, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture one frame and run SAM3 locally without connecting to the arms or calling R.")
    parser.add_argument("--camera", default="left_wrist", choices=("left_wrist", "rear_wrist", "fixed"))
    parser.add_argument("--target", default="RAM stick")
    parser.add_argument("--replay-frame", type=Path, help="Replay an image or frame.npz without opening the camera")
    parser.add_argument("--advice", help="Give a view-specific hint, e.g. In the left wrist camera, the RAM module is at the lower right of the motherboard")
    root, result = capture(**vars(parser.parse_args()))
    print(json.dumps(result["selection"], ensure_ascii=False, indent=2))
    if result.get("region_preview"):
        print("An alternative tool proposed this region for review. Object identity remains unconfirmed.")
        print(json.dumps(result["region_preview"], ensure_ascii=False, indent=2))
    print(root/"index.html" if (root/"index.html").exists() else root/"result.json")
