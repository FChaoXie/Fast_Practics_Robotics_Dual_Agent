"""Deterministic fixtures and an in-memory command model for orchestration tests."""
from pathlib import Path
import time
from uuid import uuid4

import numpy as np


def sample(name):
    rgb = np.zeros((12, 24, 3), dtype=np.uint8)
    depth = np.zeros(rgb.shape[:2], dtype=np.float32)
    rgb[2:8, 2:10] = [218, 24, 15]
    rgb[2:8, 14:22] = [14, 30, 227]
    depth[2:8, 2:10] = .4
    depth[2:8, 14:22] = .52
    if name == "missing_depth":
        depth.fill(0)
    return dict(rgb=rgb, depth=depth, K=[[20, 0, 12], [0, 20, 6], [0, 0, 1]],
                D=[], T_world_camera=np.eye(4), time_s=time.time(), clock="host",
                sync="synthetic", frame_id=uuid4().hex)


class Replay:
    """Camera samples may be npz files or named synthetic examples."""
    def __init__(self, config, calibration):
        self.root = Path(config.get("directory", "."))
        self.devices = {d["id"]: d for d in config["devices"]}
        self.counts = dict.fromkeys(self.devices, 0)

    def call(self, device_id, operation, **args):
        if operation != "capture":
            raise NotImplementedError(operation)
        entries = self.devices[device_id].get("samples", ["normal"])
        entry = entries[self.counts[device_id] % len(entries)]
        self.counts[device_id] += 1
        if entry in ("normal", "missing_depth"):
            return dict(sample(entry), camera=device_id, source="synthetic")
        with np.load(self.root / entry) as data:
            frame = {k: v.item() if v.ndim == 0 else v for k, v in data.items()}
        return dict(frame, camera=device_id, source="recording")

    def snapshot(self):
        return {"counts": dict(self.counts)}

    def restore(self, state):
        self.counts.update(state["counts"])

    def close(self):
        pass


class Sim(Replay):
    """Logical simulation. Joint and Cartesian channels are independent here."""
    def __init__(self, config, calibration):
        super().__init__(config, calibration)
        self.arms = {k: dict(q_rad=[0.0]*d["dof"], T_base_tcp=np.eye(4).tolist(),
                             width_m=0.04) for k, d in self.devices.items() if d["kind"] == "arm"}
        self.writes = []

    def camera_mount(self, camera):
        # The logical fixture models a coincident wrist optical frame and TCP.
        return np.eye(4).tolist()

    def snapshot(self):
        return {**super().snapshot(), "arms": self.arms}

    def restore(self, state):
        super().restore(state)
        self.arms.update(state["arms"])

    def call(self, device_id, operation, **args):
        if operation == "capture":
            return super().call(device_id, operation, **args)
        arm = self.arms[device_id]
        if operation == "get_joints":
            return dict(q_rad=arm["q_rad"])
        if operation == "get_joint_velocities":
            return dict(qd_rad_s=[0.0]*len(arm["q_rad"]))
        if operation == "get_end_pose":
            return dict(T_base_tcp=arm["T_base_tcp"], T_base_link6=arm["T_base_tcp"])
        if operation == "get_gripper_feedback":
            return dict(width_m=arm["width_m"])
        fields = {"move_j": "q_rad", "move_l": "T_base_tcp", "set_gripper_width": "width_m"}
        if operation in fields:
            key = fields[operation]
            arm[key] = args[key]
        elif operation not in ("enable_arm", "stop_motion"):
            raise NotImplementedError(operation)
        self.writes.append((device_id, operation, args))
        return dict(state="COMPLETED", source="logical_sim")
