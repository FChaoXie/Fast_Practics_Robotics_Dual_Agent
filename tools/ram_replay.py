"""Render a silent, external-camera replay after the simulator has shut down."""
from io import BytesIO
import json
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from assembly.backend import Engine


def camera(phase, u, pick, slot):
    # Four continuous shots. Camera coordinates here never enter the controller.
    mid = (pick + slot) / 2
    shots = [
        ([.40, 0, .215, 1.13, 108, -24], [*mid, .08, .425, 118, -30]),
        ([*pick, .037, .224, 116, -22], [*pick, .055, .246, 126, -25]),
        ([*mid, .052, .28, 52, -29], [*slot, .036, .176, 69, -17]),
        ([*slot, .026, .150, 114, -13], [*slot, .024, .142, 96, -14]),
    ]
    a, b = np.array(shots[phase])
    pose = a + (b - a) * u * u * (3 - 2 * u)
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    c.lookat[:] = pose[:3]
    c.distance, c.azimuth, c.elevation = pose[3:]
    return c


def render(root):
    root = Path(root)
    summary = json.loads((root / "result.json").read_text())
    log = root / summary["episode"] / "events.jsonl"
    moves = [e["stamp"] for e in map(json.loads, log.read_text().splitlines())
             if e["kind"] == "motion" and "stamp" in e]
    if not moves or not summary["guarded"]:
        raise ValueError("Missing guarded motion receipts")
    with np.load(root / "trajectory.npz", allow_pickle=False) as trajectory:
        times, q = trajectory["time"], trajectory["qpos"]
        pick, slot = q[0, -7:-5], trajectory["fixture"][:2]
    if summary["planner"] in ("interactive", "mcp"):
        # Editorial markers refer to completed motion receipts, never to future commands.
        timeline = json.loads((root / "replay.json").read_text())
        if len(timeline["labels"]) != len(moves):
            raise ValueError("Expected one label per recorded motion")
        cuts = [times[0], *(moves[i] for i in timeline["cut_after"]), times[-1]]
        if len(cuts) != 5 or min(np.diff(cuts)) <= 0:
            raise ValueError("Expected three ordered cuts within the trajectory")
        labels, ends = timeline["labels"], moves[:-1]
    else:
        if len(moves) != 27:
            raise ValueError("Incomplete OfflineRAM cycle")
        cuts = [times[0], moves[1], moves[4], moves[6], times[-1]]
        labels = ["Observe", "Approach", "Grasp", "Lift", "Transfer", "Align", "Insert", "Release", "Retract"]
        ends = [moves[i] for i in (0, 1, 3, 4, 5, 6, 24, 25)]
    fonts = Path("/usr/share/fonts/dejavu")
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 24)
    value = ImageFont.truetype(str(fonts / "DejaVuSansMono.ttf"), 20)
    small = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 13)
    fps, speed = 24, 1.5
    stamps = np.linspace(times[0], times[-1], round((times[-1] - times[0]) * fps / speed) + 1)
    buf = BytesIO()  # MP4 muxing needs seeks, so only write the final bytes to STORE.
    engine = Engine("ram", seed=summary["seed"])
    try:
        with av.open(buf, "w", format="mp4") as container, mj.Renderer(
                engine.m, height=648, width=1280) as renderer:
            stream = container.add_stream("libx264", rate=fps)
            stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
            stream.options = {"crf": "17", "preset": "fast", "threads": "4"}
            for i, t in enumerate(stamps):
                pose = q[np.abs(times - t).argmin()]
                engine.d.qpos[:] = pose
                mj.mj_forward(engine.m, engine.d)
                shot = np.searchsorted(cuts[1:-1], t, side="right")
                u = (t - cuts[shot]) / (cuts[shot + 1] - cuts[shot])
                renderer.update_scene(engine.d, camera=camera(shot, u, pick, slot))
                view = Image.fromarray(renderer.render())
                stage = np.searchsorted(ends, t, side="right")
                frame = Image.new("RGB", (1280, 720), "#101c2a")
                frame.paste(view)
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 648, 1279, 651), fill="#334252")
                draw.rectangle((0, 648, round(1279 * i / (len(stamps) - 1)), 651), fill="#60dfc1")
                header = "PiPER   /   RAM INSERTION"
                if summary["planner"] in ("interactive", "mcp"):
                    header += "   /   " + summary["planner"].upper()
                draw.text((30, 661), header, font=small, fill="#60dfc1")
                draw.text((28, 679), f"{stage + 1:02}   {labels[stage]}", font=title, fill="white")
                fields = [(493, "GRIPPER OPENING", f"{1000 * (pose[6] - pose[7]):.2f} mm"),
                          (751, "SIMULATED RAM CENTER Z", f"{1000 * pose[-5]:.2f} mm"),
                          (1055, "REPLAY   /   1.5x", f"{t - times[0]:05.2f} s")]
                for x, name, measurement in fields:
                    draw.text((x, 662), name, fill="#a4b8ca", font=small)
                    draw.text((x, 683), measurement, fill="white", font=value)
                if i in (0, len(stamps) - 1):
                    view.save(root / ("start.png" if not i else "final.png"))
                for _ in range(fps + 1 if i == len(stamps) - 1 else 1):
                    for packet in stream.encode(av.VideoFrame.from_image(frame)):
                        container.mux(packet)
                if i % 75 == 0:
                    print(f"Replay frame {i+1}/{len(stamps)}", flush=True)
            for packet in stream.encode():
                container.mux(packet)
    finally:
        engine.close()
    output = root / "ram.mp4"
    output.write_bytes(buf.getvalue())
    print(output, flush=True)
