"""End-to-end PiPER station regression. Only the sensor and actuator backend is synthetic."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest

import numpy as np

from examples.pick_place_offline import Bench, example_task
from harness import Journal, ToolSession, Workcell, read_cell
from harness.motion.kinematics import robot_fk, robot_ik


class PiperBench(Bench):
    def attach(self, cell):
        self.cell = cell
        self.q = [0., 1.8, -1.4, .1, .9, 0.]
        self.tcp = np.array(robot_fk(cell, "left", self.q)["T_base_tcp"])
        self.point = self.tcp[:3, 3] - [0., 0., .025]
        self.K = np.asarray(cell.calibration["cameras"]["fixed"]["K"])
        self.camera_from_base = cell.frames.lookup("fixed", "left_base")

    def _frame(self):
        # Project a red point with the actual fixed-camera extrinsic and pinhole intrinsics.
        self.frames += 1
        xyz = (self.camera_from_base @ np.r_[self.point, 1.])[:3]
        u, v = np.rint((self.K @ xyz)[:2] / xyz[2]).astype(int)
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.zeros((480, 640))
        rgb[v, u, 0], depth[v, u] = 255, xyz[2]
        return dict(rgb=rgb, depth=depth, K=self.K.tolist(), D=[], frame_id=str(self.frames),
                    color_device_frame_id=self.frames, time_s=time(), clock="fixture")

    def call(self, device, operation, **args):
        if operation == "capture":
            assert device == "fixed" and args["discard_buffer"]
            return self._frame()
        if device == "rear":
            # The observer is parked. No writes or tool feedback are expected on this arm.
            assert operation in {"get_feedback", "get_arm_status", "get_arm_drives",
                                 "get_joints", "get_joint_velocities"}
        else:
            assert device == "left"
        if operation == "get_feedback":
            return {name: self.call(device, name) for name in args["streams"]}
        if operation.startswith("get_"):
            now = time()
            rows = {
                "get_arm_status": dict(ctrl_mode=1, arm_status=0, motion_status=0, faults=[]),
                "get_arm_drives": dict(enabled=[True]*6, faults=[], packet_timestamps=[now]*6),
                "get_joint_velocities": dict(qd_rad_s=[0.]*6, packet_timestamps=[now]*6),
                "get_joints": dict(q_rad=self.q if device == "left" else [0.]*6,
                                   packet_timestamps=[now]*3),
                "get_end_pose": dict(T_base_tcp=self.tcp.tolist(), packet_timestamps=[now]*3),
                "get_gripper_feedback": dict(width_m=self.width, effort_nm=self.effort, enabled=True,
                                             faults=[], sdk_range_m=self.sdk_range_m),
            }
            return dict(rows[operation], sdk_timestamp=now, source="piper_sdk")
        evidence = {}
        if operation == "set_gripper_width":
            evidence["gripper_before"] = self.call(device, "get_gripper_feedback")
        elif operation == "move_l":
            fit = robot_ik(self.cell, device, args["T_base_tcp"], self.q)
            assert not fit["gaps"], fit
            self.q = fit["q_rad"]
            # Report FK of the new joints, never echo the requested pose as feedback.
            args["T_base_tcp"] = robot_fk(self.cell, device, self.q)["T_base_tcp"]
        super().call(device, operation, **args)
        return dict(state="IN_FLIGHT", delivery_confirmed=False, sent_at_s=time(), **evidence)


class PiperClosedLoop(unittest.TestCase):
    def test_legacy_multi_view_uses_piper_feedback_too(self):
        class WristBench(PiperBench):
            def call(self, device, operation, **args):
                if operation == "capture":
                    assert device == "left_wrist" and args["discard_buffer"]
                    return self._frame()
                return super().call(device, operation, **args)
        bench = WristBench()
        with closing(Journal(":memory:")) as log, Workcell(*read_cell("piper"), backend=bench) as cell:
            bench.attach(cell)
            goals = []
            for z in (.005, .01):
                t = bench.tcp.copy()
                t[2, 3] += z
                goals.append(t.tolist())
            result = ToolSession(cell, journal=log).call_tool(
                "reframe_sim", camera="left_wrist", T_base_camera=goals[0],
                candidate_poses=goals[1:], selector={"lower": [200, 0, 0]},
                target_px=[0, 0], max_center_error_px=1)
            self.assertEqual(len(bench.writes), 2)
            self.assertEqual(result["receipt"]["state"], "COMPLETED")
            self.assertIn("max_center_error_px", result["gaps"])

    def test_pick_and_place_with_measured_gripper_load(self):
        bench = PiperBench()
        with TemporaryDirectory() as root, closing(Journal(":memory:")) as log, \
                Workcell(*read_cell("piper"), backend=bench) as cell:
            bench.attach(cell)
            session = ToolSession(cell, journal=log, library=Path(root) / "library")
            task = example_task()
            args = task["steps"][0]["args"]
            args.update(destination=(bench.point + [.015, .006, 0.]).tolist(),
                        approach_m=.02, lift_m=.01, tolerance_m=.003)
            for name in ("speed_percent", "effort_nm"):
                args.pop(name)
            result = session.run_task(task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertTrue(result.facts["pick_and_place"]["placed"])
            self.assertFalse(bench.attached)
            self.assertLess(np.linalg.norm(bench.point - args["destination"]), args["tolerance_m"])
            self.assertEqual(log.load(result.job_id).get("requests", 0), 0)
            events = log.events(result.job_id)
            status = [e["report"] for e in events if e["kind"] == "arm_status"]
            self.assertEqual(len(status), 9)
            self.assertTrue(all(s["online"] and not s["faults"] for s in status))
            checks = [e["report"] for e in events if e["kind"] == "motion_check"]
            self.assertEqual(len(checks), 6)
            self.assertTrue(all(c["reachable"] and not c["trajectory"]["gaps"] for c in checks))
            for check in checks:
                self.assertIs(check["collision_checked"], True)
                self.assertGreater(check["inter_arm"]["min_distance_m"], 0.)
            submitted = [e["receipt"] for e in events if e["kind"] == "action"]
            self.assertEqual(len(submitted), 9)
            self.assertTrue(all(a["state"] == "IN_FLIGHT" for a in submitted))
            actions = log.actions(result.job_id)
            self.assertEqual(len(actions), 9)
            self.assertEqual(len(bench.writes), len(actions))
            self.assertIsNone(log.outstanding(cell.id))
            for a in actions:
                self.assertEqual(a["state"], "COMPLETED")
                field, expected = ("speed_percent", 30) if a["intent"]["operation"] == "move_l" else ("effort_nm", 1.)
                self.assertEqual(a["intent"]["args"][field], expected)
                details = a["details"]
                self.assertGreaterEqual(details["feedback"]["stable_samples"], 3)
                self.assertGreater(details["feedback"]["first_packet_s"], details["sent_at_s"])
            close = actions[3]
            self.assertEqual(close["intent"]["args"]["width_m"], 0.)
            self.assertNotIn("contact_effort_nm", close["intent"]["args"])
            self.assertEqual(close["details"]["gripper_before"]["width_m"], .07)
            self.assertEqual(close["details"]["feedback"]["load_source"], "change_from_baseline")
            self.assertEqual(close["details"]["feedback"]["closure"], "load_detected")
