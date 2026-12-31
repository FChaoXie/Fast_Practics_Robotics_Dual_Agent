"""Offline end-to-end test of both learned vision tools, using MDM's example 0."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    import numpy as np
    from PIL import Image
    from harness import Journal, ToolSession, Workcell, read_cell

    sample = Path(__file__).resolve().parents[1] / ".vendor/lingbot-depth/examples/0"
    frame = dict(frame_id="example0", camera="sample",
                 rgb=np.array(Image.open(sample / "rgb.png").convert("RGB")),
                 depth=np.array(Image.open(sample / "raw_depth.png"), dtype=np.float32) / 1000,
                 K=np.loadtxt(sample / "intrinsics.txt"))
    with Workcell(*read_cell("replay")) as cell, closing(Journal(":memory:")) as db:
        session = ToolSession(cell, journal=db)
        start = perf_counter()
        print("SAM3, target=floor", flush=True)
        seg = session.call_tool("segment", frame=frame, target="floor")
        if not seg["objects"] or seg["gaps"]:
            raise RuntimeError(f'SAM3 did not detect the floor: {seg["gaps"]}')
        print("LingBot-Depth + locate", flush=True)
        result = session.call_tool("locate", frame=frame, target="floor")
        z = result["depth"]
        obj = max(result["objects"], key=lambda item: item["score"])
        point = obj["point_camera_m"]
        valid = int(np.count_nonzero(np.isfinite(z) & (z > 0)))
        print(json.dumps(dict(python=sys.executable, segment=result["segment_method"],
                              score=obj["score"], mask_pixels=obj["pixels"],
                              depth=result["depth_method"], sensor_pixels=result["sensor_pixels"],
                              filled_pixels=result["filled_pixels"], valid_pixels=valid,
                              point_camera_m=point, gaps=result["gaps"],
                              seconds=round(perf_counter()-start, 1)), indent=2))
        if (result["gaps"] or result["depth_method"] != "lingbot_depth"
                or z.shape != frame["depth"].shape or not result["filled_pixels"]
                or point is None or not np.isfinite(point).all()):
            raise RuntimeError("Combined inference failed. Check the models, dependencies and sample data.")


if __name__ == "__main__":
    main()
