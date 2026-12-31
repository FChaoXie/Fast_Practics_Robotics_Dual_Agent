"""Deterministic orchestration demo. No robot, camera, dynamics or network access."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import Journal, ToolSession, Workcell, read_cell


RED = {"lower": [200, 0, 0], "upper": [255, 50, 50]}


class Bench:
    def __init__(self):
        self.tcp = np.eye(4)
        self.tcp[2, 3] = .45
        self.point = np.array([0., 0., .4])
        self.width, self.effort = .06, 0.
        self.sdk_range_m = [0., .07]
        self.attached = False
        self.relative = np.zeros(3)
        self.writes = []
        self.frames = 0
        self.fault = ""

    def close(self):
        pass

    def camera_mount(self, camera):
        return np.eye(4)

    def call(self, device, operation, **args):
        if operation == "capture":
            self.frames += 1
            image = np.zeros((70, 192, 3), dtype=np.uint8)
            depth = np.zeros(image.shape[:2])
            p = self.point
            u, v = np.rint(p[:2] * 1000 / p[2] + [96, 35]).astype(int)
            if self.fault != "occluded" or len(self.writes) >= 2:
                image[v, u] = [255, 0, 0]
                depth[v, u] = p[2]
            return dict(rgb=image, depth=depth, K=[[1000,0,96],[0,1000,35],[0,0,1]],
                        D=[], frame_id=uuid4().hex, color_device_frame_id=self.frames,
                        T_world_camera=np.eye(4), time_s=self.frames, clock="fixture")
        if operation == "get_end_pose":
            return dict(T_base_tcp=self.tcp.tolist())
        if operation == "get_gripper_feedback":
            return dict(width_m=self.width, effort_nm=self.effort, enabled=True, faults=[],
                        sdk_range_m=self.sdk_range_m,
                        sdk_timestamp=1 if self.fault == "stale" else self.frames)
        self.writes.append((operation, args))
        if operation == "move_l":
            self.tcp = np.array(args["T_base_tcp"])
            if self.attached and self.fault != "stuck":
                self.point = self.tcp[:3, 3] + self.relative
            elif len(self.writes) == 2:
                self.point[0] += .004
        elif operation == "set_gripper_width":
            if args["width_m"] == 0 and self.fault not in ("empty", "empty_once", "uncertain"):
                self.attached = True
                self.relative = self.point - self.tcp[:3, 3]
                self.width = .02
                self.effort = .01 if self.fault == "weak" else .3
                if self.fault == "unchanged":
                    self.effort = .04
            else:
                self.attached = self.fault == "retained" and self.attached
                self.width = args["width_m"]
                self.effort = .3 if self.fault == "uncertain" and not self.width else .04
                if self.width == 0 and self.fault == "empty_once":
                    self.fault = ""
        else:
            raise AssertionError(operation)
        pending = self.fault == "pending" or (self.fault == "pending_close" and self.width == .02)
        return {"state": "IN_FLIGHT" if pending else "COMPLETED"}



def example_task(retry=False, adaptive=True):
    args = dict(target=RED, camera="fixed", arm="left",
                approach_m=.04, lift_m=.02, tolerance_m=.001,
                speed_percent=30, effort_nm=1., destination=[.015, .006, .4])
    if not adaptive:
        args.update(width_m=0., open_width_m=.06, contact_effort_nm=.2)
    if retry:
        args["retry_candidates"] = [{"grasp_offset_m": [.002, 0., 0.]}]
    return dict(goal="Offline pick and place on a test fixture", budget={"calls": 120},
                steps=[{"tool": "pick_and_place", "args": args}],
                verification={"id": "placed", "arm": "left", "target": RED})


def demonstrate(fault="", retry=False):
    """Return only the measurements needed to distinguish the outcomes."""
    fixture = Bench()
    fixture.fault = fault
    with TemporaryDirectory() as root, closing(Journal(":memory:")) as log, \
            Workcell(*read_cell("sim"), backend=fixture) as cell:
        session = ToolSession(cell, journal=log, library=Path(root) / "library")
        result = session.run_task(example_task(retry))
        job = log.load(result.job_id)
        return dict(fixture="synthetic", scenario=fault or "success", status=result.status,
                    reason=result.reason, actions=len(result.actions), captures=job["captures"],
                    model_requests=job.get("requests", 0),
                    lift_attempts=sum(".lift." in a["path"] for a in result.actions),
                    placed=result.facts.get("pick_and_place", {}).get("placed", False))


if __name__ == "__main__":
    print("This example demonstrates skill scheduling and verification on a synthetic fixture. It uses no physical hardware, physics simulator or online model.")
    for fault, retry in (("", False), ("empty", False), ("empty_once", True)):
        result = demonstrate(fault, retry)
        print(json.dumps(result, ensure_ascii=False))
        if fault == "empty":
            assert result["lift_attempts"] == 0 and not result["placed"]
        else:
            assert result["status"] == "SUCCEEDED" and result["placed"]
        assert result["model_requests"] == 0
