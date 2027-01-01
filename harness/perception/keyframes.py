"""Local RGB-D snapshots bracketed by stationary arm observations."""
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from harness.motion.action_feedback import policy_for
from harness.runtime.journal import encode


def _save(ctx, frame):
    """Keep arrays local. Only the reference and compact metadata enter the journal."""
    folder = Path(ctx.session.library).parent / "keyframes" / ctx.job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / (uuid4().hex + ".npz")
    fields = ("rgb", "depth", "K", "D", "T_world_camera", "T_base_camera", "T_base_tcp")
    arrays = {name: np.asarray(frame[name]) for name in fields if frame.get(name) is not None}
    if any(v.dtype.hasobject for v in arrays.values()):
        raise ValueError("Keyframe must contain numeric arrays")
    meta = {k: v for k, v in frame.items() if k not in ("rgb", "depth")}
    with NamedTemporaryFile(dir=folder, delete=False) as file:
        tmp = Path(file.name)
        try:
            np.savez_compressed(file, **arrays, metadata_json=encode(meta))
            file.flush()
            tmp.replace(final)
        finally:
            tmp.unlink(missing_ok=True)
    return str(final)


def save_keyframe(ctx, frame):
    """Persist an already accepted exposure without acquiring a replacement."""
    if not frame.get("keyframe_path"):
        frame["keyframe_path"] = _save(ctx, frame)
        ctx.event("keyframe", path=frame["keyframe_path"], camera=frame["camera"], arm=frame.get("arm"),
                  frame_id=frame["frame_id"], last_action_id=frame["last_action_id"])


def _poses(ctx, arms, settings, phase):
    poses = {}
    for key in arms:
        if ctx.cell.inventory.platform == "piper":
            from harness.motion.feedback_monitor import wait_still
            sample = wait_still(ctx.cell, key, policy=settings)
            ctx.event("stationary_feedback", path=ctx.path, phase=phase, arm=key, report=sample)
            if not sample.get("stable") or sample.get("gaps"):
                return {}, sample.get("gaps") or ["arm_not_still"]
            poses[key] = sample["pose"]
        else:
            poses[key] = ctx.call("get_end_pose", arm=key)
    return poses, []


def _pose_delta(before, after, settings):
    """Compare two settled samples using only the station's configured tolerances."""
    changes, gaps = {}, []
    for key in before:
        a, b = before[key], after[key]
        if a.get("sdk_timestamp") is not None and (
                b.get("sdk_timestamp") is None or b["sdk_timestamp"] <= a["sdk_timestamp"]):
            gaps.append("stale_pose_feedback")
        t0, t1 = np.asarray(a["T_base_tcp"]), np.asarray(b["T_base_tcp"])
        displacement = float(np.linalg.norm(t1[:3, 3] - t0[:3, 3]))
        angle = float(Rotation.from_matrix(t1[:3, :3] @ t0[:3, :3].T).magnitude())
        changes[key] = dict(position_m=displacement, rotation_rad=angle)
        if "position_tol_m" in settings and displacement > settings["position_tol_m"]:
            gaps.append(f"keyframe_position_changed:{key}")
        if "rotation_tol_rad" in settings and angle > settings["rotation_tol_rad"]:
            gaps.append(f"keyframe_rotation_changed:{key}")
    return changes, gaps


def capture_keyframe(ctx, camera=None, arm=None, save=True):
    """Capture one stationary RGB-D frame and arm pose. save=True writes one local NPZ, no upload.
    arm selects the base frame. For another arm's wrist both arms are observed.
    """
    cell, inv = ctx.cell, ctx.cell.inventory
    camera = inv.choose("camera", camera)
    if camera not in inv.candidates("camera"):
        raise LookupError(f"Not a configured camera: {camera}")
    mount = inv.devices[camera].get("mounted_on")
    # Calibration metadata may describe a fixed support with free text.
    if mount not in inv.candidates("arm"):
        mount = None
    if arm is None:
        arm = mount or inv.aliases.get("operator") or next(iter(inv.candidates("arm")), None)
    if arm is not None:
        arm = inv.choose("arm", arm)
        if arm not in inv.candidates("arm"):
            raise LookupError(f"Not a configured arm: {arm}")
    arms = list(dict.fromkeys(k for k in (arm, mount) if k is not None))
    if arms and ctx.session.log.outstanding(cell.id):
        return dict(camera=camera, gaps=["motion_not_completed"])
    epoch = ctx.session.log.latest_action(cell.id)
    settings = policy_for(cell, ctx.job["task"])
    before, gaps = _poses(ctx, arms, settings, "before")
    if gaps:
        return dict(camera=camera, gaps=gaps)
    hardware = inv.platform == "piper"
    if hardware:
        # Buffer handling belongs to the driver. Do not expose a planner option
        # for skipping the stationary bracket through a recursive capture.
        from harness.planner.progress import charge
        charge(ctx.job, "captures")
        frame = cell.capture(camera, discard_buffer=True)
    else:
        frame = ctx.call("capture", camera=camera)
    if frame.get("gaps"):
        return frame
    after, gaps = _poses(ctx, arms, settings, "after") if hardware else (before, [])
    if gaps or ctx.session.log.latest_action(cell.id) != epoch or arms and ctx.session.log.outstanding(cell.id):
        return dict(camera=camera, gaps=gaps or ["motion_not_completed"])
    changes, gaps = _pose_delta(before, after, settings) if hardware else ({}, [])
    if gaps:
        return dict(camera=camera, pose_delta=changes, gaps=gaps)
    frame = dict(frame, arm=arm, poses=before, poses_after=after, pose_delta=changes, gaps=[],
                 pose_source="stationary_bracket" if hardware else "simulator_snapshot",
                 last_action_id=epoch or "")
    if arm is not None:
        frame["T_base_tcp"] = before[arm]["T_base_tcp"]
    if mount and (hardware or frame.get("T_world_camera") is None):
        try:
            frame["T_world_camera"] = cell.frames.lookup("world", camera, poses=before).tolist()
        except LookupError:
            pass
    if arm is not None:
        try:
            frame["T_base_camera"] = cell.frames.lookup(f"{arm}_base", camera, poses=before,
                                                      frame=frame).tolist()
        except LookupError:
            # Missing extrinsics do not invalidate a camera-frame measurement.
            pass
    if save:
        save_keyframe(ctx, frame)
    # Only the actual stationary capture can be passed back to find_object.
    # A copied dictionary with a substituted pose and the same UUID is not a frame.
    ctx.session.__dict__.setdefault("_live_keyframes", {})[camera] = frame
    return frame
