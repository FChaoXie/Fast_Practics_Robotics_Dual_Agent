"""No hardware. Mock controller packets, simulated time, and pure kinematic paths."""
from copy import deepcopy
from importlib.util import find_spec
import struct
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from tests.piper_fixture import read_test_cell
from harness import Journal, ToolSession, Workcell, read_cell
from harness.adapters.hardware import Hardware, NotSent, Piper, _FeedbackFrames
from harness.runtime.cell import ROOT
from harness.motion.feedback_monitor import _PACKETS, check_arm_status, confirm_action, wait_still
from harness.motion.kinematics import robot_fk
from harness.motion.motion_planner import check_joint_limits, check_motion, check_trajectory, plan_nearby


class OfflineSDKFrames(unittest.TestCase):
    def test_monitor_uses_driver_packet_layout(self):
        self.assertEqual(_PACKETS, {stream: len(ids) for stream, (ids, _) in _FeedbackFrames.streams.items()})
        self.assertNotIn("get_arm_status", _PACKETS)
        self.assertEqual(_PACKETS["get_end_pose"], 3)

    @unittest.skipUnless((ROOT / ".vendor/piper/piper_sdk").is_dir() or find_spec("piper_sdk"),
                         "Optional PiPER SDK")
    def test_actual_v2_parser_with_generated_packets_no_port(self):
        with patch.dict(sys.modules), patch.object(sys, "path", [str(ROOT / ".vendor/piper"), *sys.path]):
            from piper_sdk.interface import piper_interface_v2 as interface
            from can import Message

            # Instantiate only the offline parser. Creating a CAN port is a test failure.
            with patch.object(interface, "C_STD_CAN", side_effect=AssertionError("No CAN")):
                bus = interface.C_PiperInterface_V2("offline-test", can_auto_init=False, judge_flag=False)
                port = NS(callback_function=bus.ParseCANFrame)
                with patch.object(bus, "GetCanBus", return_value=port):
                    cfg, cal = read_cell("piper")
                    driver = Piper.__new__(Piper)
                    driver.bus, driver._frames, driver.offset = bus, None, 0.
                    driver.device, driver._calibration = cfg["devices"][0], cal
                    driver.call("get_feedback", streams=[])
                    self.addCleanup(driver._frames.close)

                    def inject(i, data):
                        port.callback_function(Message(arbitration_id=i, is_extended_id=False,
                                                       timestamp=100 + i/1000, data=data))
                    inject(0x2A1, bytes([1, 0, 1, 0, 0, 0, 0, 0]))
                    for i in range(6):
                        inject(0x251+i, struct.pack(">hhI", -10*(i+1), 5, 0))
                        inject(0x261+i, bytes([0, 240, 0, 30, 20, 64, 0, 0]))
                        inject(0x2A2+i, struct.pack(">ii", i*1000, i*1000+100))
                    inject(0x2A8, struct.pack(">ihBB", 20000, 800, 64, 0))
                    result = driver.call("get_feedback", streams=["get_arm_status", "get_arm_drives",
                        "get_joint_velocities", "get_end_pose", "get_joints", "get_gripper_feedback"])
                    self.assertEqual(result["get_arm_status"]["faults"], [])
                    self.assertEqual(result["get_arm_status"]["motion_status"], 0)
                    inject(0x2A1, bytes([1, 0, 1, 2, 1, 7, 0, 0]))
                    status = driver.call("get_arm_status")
                    self.assertEqual((status["arm_status"], status["motion_status"]), (0, 1))
                    self.assertEqual((status["teach_status"], status["trajectory_num"]), (2, 7))
                    self.assertEqual(status["faults"], [])
                    self.assertEqual(result["get_arm_drives"]["enabled"], [True]*6)
                    self.assertEqual(result["get_gripper_feedback"]["width_m"], .02)
                    self.assertEqual(result["get_gripper_feedback"]["effort_nm"], .8)
                    self.assertEqual(result["get_gripper_feedback"]["sdk_range_m"], [0., .07])
                    self.assertEqual(result["get_joint_velocities"]["qd_rad_s"], [-.01,-.02,-.03,-.04,-.05,-.06])
                    self.assertEqual(result["get_end_pose"]["packet_timestamps"], [100.674,100.675,100.676])
                    self.assertEqual(result["get_joints"]["packet_timestamps"], [100.677,100.678,100.679])
                    inject(0x2A2, struct.pack(">ii", -2000, 3000))
                    inject(0x2A3, struct.pack(">ii", 1000, -1000))
                    inject(0x2A4, struct.pack(">ii", 0, 0))
                    flange = np.array(driver.call("get_end_pose")["T_base_link6"])
                    np.testing.assert_allclose(flange[:3, 3], [-.002, .003, .001])
                    np.testing.assert_allclose(flange[:3, :3], Rotation.from_euler("x", -1., degrees=True).as_matrix())


class MotionDiagnostics(unittest.TestCase):
    def setUp(self):
        self.cell = Workcell(*read_cell("piper"))
        self.addCleanup(self.cell.backend.close)
        self.q = np.array([.1, 1., -1.2, .3, .5, .25])

    def tearDown(self):
        self.assertFalse(self.cell.backend._open)

    def test_limits_apply_to_device_coordinates(self):
        for arm in ("left", "rear"):
            offsets = np.deg2rad(self.cell.calibration["joint_offset_deg"][arm])
            self.assertEqual(check_joint_limits(self.cell, arm, offsets)["gaps"], [])
            invalid = offsets + [0, -.001, .001, 0, 0, 0]
            result = check_joint_limits(self.cell, arm, invalid)
            self.assertEqual(result["violated_joints"], [2, 3])
            self.assertEqual(result["gaps"], ["joint_limits_exceeded"])

    def test_check_every_joint_segment(self):
        mid = self.q.copy()
        mid[3] = 2.
        review = check_trajectory(self.cell, "operator", [self.q, mid, self.q], .4)
        self.assertFalse(review["continuous"])
        self.assertEqual(review["violations"], [[1, 4]])
        self.assertEqual(review["jumps"], [[1, 4], [2, 4]])
        review = check_motion(self.cell, "left", "move_j", {"q_rad": self.q + .02},
                              seed_rad=self.q, max_joint_step_rad=.01, samples=5)
        self.assertTrue(review["trajectory"]["continuous"])
        self.assertFalse(review["collision_checked"])
        with self.assertRaises(ValueError):
            check_trajectory(self.cell, "left", [self.q, self.q], float("nan"))

    def test_exact_goal_needs_no_offset(self):
        goal = robot_fk(self.cell, "left", self.q+.01)["T_base_tcp"]
        plan = check_motion(self.cell, "left", "move_l", {"T_base_tcp": goal},
                            seed_rad=self.q, translation_tolerance_m=.01)
        self.assertEqual(plan["selected"], 0)
        self.assertEqual(len(plan["candidates"]), 1)
        self.assertIsNone(plan["trajectory"]["continuous"])
        self.assertEqual(plan["T_base_tcp"], goal)
        np.testing.assert_allclose(plan["q_rad"], self.q+.01, atol=1e-7)

    def test_optional_timed_trajectory_uses_signed_velocities(self):
        path = np.tile(self.q, (3, 1))
        path[:, 0] = [0., .25, -.25]
        times = [0., .25, .75]
        free = check_trajectory(self.cell, "left", path, times_s=times)
        self.assertEqual(free["gaps"], [])
        self.assertEqual(free["peak_speed_rad_s"], [1., 0, 0, 0, 0, 0])
        self.assertAlmostEqual(free["peak_acceleration_rad_s2"][0], 2/.375)
        report = check_trajectory(self.cell, "left", path, times_s=times, max_speed_rad_s=.6,
                                  max_acceleration_rad_s2=[4., 7., 7., 7., 7., 7.])
        self.assertEqual(report["gaps"], ["joint_speed_exceeded", "joint_acceleration_exceeded"])
        self.assertIn("missing_trajectory_times", check_trajectory(
            self.cell, "left", path, max_speed_rad_s=.6)["gaps"])
        self.assertIn("insufficient_acceleration_samples", check_trajectory(
            self.cell, "left", path[:2], times_s=times[:2], max_acceleration_rad_s2=5.)["gaps"])
        with self.assertRaises(ValueError):
            check_trajectory(self.cell, "left", path, times_s=[0., .2, .2])

    def test_timing_is_checked_for_both_joint_and_cartesian_commands(self):
        target = self.q + .01
        goal = robot_fk(self.cell, "left", target)["T_base_tcp"]
        for op, args in [("move_j", {"q_rad": target}), ("move_l", {"T_base_tcp": goal})]:
            def check(**timing):
                return check_motion(self.cell, "left", op, args, seed_rad=self.q, samples=3, **timing)
            missing = check(max_speed_rad_s=.1)
            self.assertIn("missing_trajectory_times", missing["gaps"])
            timed = check(times_s=[0, 1, 3])
            self.assertTrue(timed["reachable"])
            self.assertTrue(max(timed["trajectory"]["peak_speed_rad_s"]) > 0)
            failed = check(times_s=[0, 1, 3], max_speed_rad_s=.001, max_acceleration_rad_s2=.00001)
            self.assertFalse(failed["reachable"])
            report = failed if op == "move_j" else failed["candidates"][0]
            self.assertIn("joint_speed_exceeded", report["gaps"])
            self.assertIn("joint_acceleration_exceeded", report["gaps"])

    def test_local_search_near_extension_boundary(self):
        # Unreachable original target, finite successful branch with x-only permission.
        q = [0., 3., -2.8, 0., .5, 0.]
        goal = np.array(robot_fk(self.cell, "left", q)["T_base_tcp"])
        goal[0, 3] += .005
        fixed = plan_nearby(self.cell, "left", goal, q, samples=3)
        self.assertTrue(fixed["gaps"])
        self.assertIsNone(fixed["T_base_tcp"])
        self.assertEqual(len(fixed["candidates"]), 1)
        plan = plan_nearby(self.cell, "left", goal, q, samples=3, translation_tolerance_m=[.014, 0, 0])
        self.assertTrue(plan["reachable"])
        self.assertGreater(plan["selected"], 0)
        self.assertIn("ik_solution_not_found", plan["candidates"][0]["gaps"])
        new = np.asarray(plan["T_base_tcp"])
        self.assertLess(abs(new[0, 3]-goal[0, 3]), .014)
        np.testing.assert_allclose(new[1:], goal[1:])
        np.testing.assert_allclose(new[:3, :3], goal[:3, :3])
        np.testing.assert_allclose(robot_fk(self.cell, "left", plan["q_rad"])["T_base_tcp"], new, atol=1e-8)

    def test_locked_translation_and_rotation_budget(self):
        goal = np.array(robot_fk(self.cell, "left", self.q)["T_base_tcp"])
        goal[:3, :3] = Rotation.from_rotvec([.01, 0., 0.]).as_matrix() @ goal[:3, :3]
        plan = plan_nearby(self.cell, "left", goal, self.q, samples=3, max_joint_step_rad=.0001,
                           rotation_tolerance_rad=[.02, 0, 0])
        self.assertGreater(plan["selected"], 0)
        self.assertEqual(plan["candidates"][0]["gaps"], ["joint_step_exceeded"])
        self.assertEqual(plan["candidates"][plan["selected"]]["delta_m"], [0, 0, 0])
        with self.assertRaises(ValueError):
            plan_nearby(self.cell, "left", goal, self.q, translation_tolerance_m=-.1)


class FeedbackEvidence(unittest.TestCase):
    def setUp(self):
        # These values only exercise simulated samples. No workcell uses test settings.
        self.policy = dict(enabled=True, timeout_s=.3, poll_s=.01, max_age_s=.02,
                           stable_samples=3, max_speed_rad_s=.01, joint_tol_rad=.01,
                           position_tol_m=.001, rotation_tol_rad=.001, width_tol_m=.0002)
        self.now = 100.
        self.clock = patch("harness.feedback_monitor.time", NS(time=lambda: self.now,
                           monotonic=lambda: self.now, sleep=self.advance))
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.receipt = dict(state="IN_FLIGHT", sent_at_s=self.now-.005, delivery_confirmed=False)
        self.rows = {
            "get_arm_status": dict(faults=[], ctrl_mode=1, motion_status=0, arm_status=0),
            "get_arm_drives": dict(enabled=[True]*6, faults=[]),
            "get_joint_velocities": dict(qd_rad_s=[0.]*6),
            "get_end_pose": dict(T_base_tcp=np.eye(4).tolist(), T_base_link6=np.eye(4).tolist()),
            "get_joints": dict(q_rad=[0.]*6),
            "get_gripper_feedback": dict(width_m=.02, effort_nm=.8, enabled=True, faults=[]),
        }
        self.cell = Workcell(*read_test_cell("piper"), backend=Mock())
        self.cell.config["feedback_monitor"] = self.policy
        self.cell.backend.call.side_effect = self.sample

    def sample(self, arm, operation, streams):
        self.assertEqual(arm, "left")
        self.assertEqual(operation, "get_feedback")
        return {name: {"sdk_timestamp": self.now, **deepcopy(self.rows[name])} for name in streams}

    def advance(self, delta):
        self.now += delta

    def confirm(self, op="move_j", **args):
        return confirm_action(self.cell, "left", op, args or {"q_rad": [0.]*6}, self.receipt)

    def test_new_samples_and_stationary_pose(self):
        settled = wait_still(self.cell, "operator")
        self.assertTrue(settled["stable"])
        self.assertEqual(settled["pose"]["T_base_tcp"], np.eye(4).tolist())
        for op, args in [("move_j", {"q_rad": [0.]*6}), ("move_l", {"T_base_tcp": np.eye(4)}),
                         ("enable_arm", {}), ("set_gripper_width", {"width_m": .02})]:
            check = self.confirm(op, **args)
            self.assertEqual(check["state"], "COMPLETED", check)
            self.assertFalse(check["delivery_confirmed"])
            self.assertEqual(check["feedback"]["stable_samples"], 3)

    def test_motion_and_target_evidence(self):
        self.rows["get_joint_velocities"]["qd_rad_s"][1] = .2
        self.assertEqual(self.confirm()["state"], "IN_FLIGHT")
        self.rows["get_joint_velocities"]["qd_rad_s"][1] = 0.
        self.assertIn("joint_target_not_reached", self.confirm(q_rad=[1.]*6)["gaps"])
        target = np.eye(4)
        target[:3, :3] = Rotation.from_rotvec([0., 0., .1]).as_matrix()
        self.assertIn("tcp_target_not_reached", self.confirm("move_l", T_base_tcp=target)["gaps"])
        self.rows["get_arm_status"]["motion_status"] = 1
        for operation, args in (("move_j", dict(q_rad=[0.]*6)), ("move_l", dict(T_base_tcp=np.eye(4)))):
            pending = self.confirm(operation, **args)
            self.assertEqual(pending["state"], "IN_FLIGHT")
            self.assertIn("controller_not_reached", pending["gaps"])
            self.assertNotIn("moving", pending["gaps"])

    def test_stationary_without_arrival_uses_fresh_status_velocity_and_joint_window(self):
        self.rows["get_arm_status"]["motion_status"] = 1
        report = wait_still(self.cell, "left")
        self.assertTrue(report["stable"], report)
        self.assertFalse(report["controller_reached"])
        self.assertEqual(report["stable_samples"], 3)
        self.assertEqual(report["delta_rad"], [0.]*6)
        self.assertEqual(report["qd_rad_s"], [0.]*6)
        self.assertLess(report["window_start_s"], report["last_packet_s"])
        self.assertEqual(set(report["packet_times_s"]),
                         {"get_arm_status", "get_joints", "get_joint_velocities", "get_end_pose"})
        self.assertFalse(check_arm_status(self.cell, "left")["controller_reached"])
        self.assertEqual(self.confirm()["state"], "IN_FLIGHT")

    def test_wait_for_reached_requires_consecutive_fresh_arrivals(self):
        self.rows["get_arm_status"].update(motion_status=1, mode_feed=1, teach_status=0)
        now = self.now
        snapshot = check_arm_status(self.cell, "left")
        self.assertEqual(self.now, now)
        self.assertEqual(snapshot["gaps"], [])
        self.assertIsNone(snapshot["stationary"])
        self.assertFalse(snapshot["dispatch_ready"])
        self.assertIn("controller_not_reached", snapshot["dispatch_blockers"])
        # The first packet predates the wait. One transient 0 must not complete this window.
        sequence = iter([1, 1, 1, 0, 1, 0, 0, 0])
        def changing(*args, **kwargs):
            self.rows["get_arm_status"]["motion_status"] = next(sequence)
            return self.sample(*args, **kwargs)
        self.cell.backend.call.side_effect = changing
        db = Journal(":memory:")
        self.addCleanup(db.close)
        self.cell.backend.snapshot.return_value = {}
        session = ToolSession(self.cell, journal=db)
        report = session.call_tool("check_arm_status", arm="left", wait_for_reached=True)
        self.assertTrue(report["dispatch_ready"], report)
        self.assertEqual(report["initial_motion_status"], 1)
        self.assertEqual(report["reached_samples"], 3)
        self.assertAlmostEqual(report["waited_s"], .07)
        self.assertTrue(report["stationary"])
        self.assertTrue(report["online"])
        self.assertEqual(report["teach_status"], 0)
        self.assertEqual(db.actions(session.active_job_id), [])
        self.assertEqual(db.load(session.active_job_id)["last_controller_wait"], report)

    def test_controller_wait_can_be_stationary_and_not_reached(self):
        self.rows["get_arm_status"]["motion_status"] = 1
        report = check_arm_status(self.cell, "left", wait_for_reached=True)
        self.assertFalse(report["controller_reached"])
        self.assertTrue(report["stationary"])
        self.assertFalse(report["dispatch_ready"])
        self.assertEqual(report["gaps"], ["feedback_timeout", "controller_not_reached"])
        self.assertAlmostEqual(report["waited_s"], self.policy["timeout_s"])
        self.assertNotIn("completion_confirmed", report)
        self.assertEqual(self.confirm("controller")["state"], "IN_FLIGHT")

    def test_controller_wait_checks_motion_drives_mode_and_interrupt(self):
        self.rows["get_joint_velocities"]["qd_rad_s"][0] = .05
        wait = lambda: check_arm_status(self.cell, "left", wait_for_reached=True)
        report = wait()
        self.assertTrue(report["controller_reached"])
        self.assertFalse(report["stationary"])
        self.assertFalse(report["dispatch_ready"])
        self.assertIn("moving", report["gaps"])
        self.rows["get_joint_velocities"]["qd_rad_s"][0] = 0.
        self.rows["get_arm_drives"]["enabled"][0] = False
        disabled = wait()
        self.assertIn("drives_not_enabled", disabled["gaps"])
        self.assertTrue(disabled["stationary"])
        self.assertFalse(disabled["dispatch_ready"])
        self.rows["get_arm_drives"]["enabled"][0] = True
        self.rows["get_arm_status"]["ctrl_mode"] = 0
        self.assertIn("not_in_can_control", wait()["gaps"])
        self.cell.backend.call.reset_mock()
        interrupted = check_arm_status(self.cell, "left", wait_for_reached=True, interrupted=lambda: True)
        self.assertFalse(interrupted["dispatch_ready"])
        self.assertEqual(interrupted["gaps"], ["interrupted"])
        self.cell.backend.call.assert_not_called()

    def test_stale_arrival_cannot_survive_new_unknown_status(self):
        def changing(*args, **kwargs):
            rows = self.sample(*args, **kwargs)
            if self.now == 100.:
                rows["get_arm_status"]["sdk_timestamp"] = 1.
            else:
                rows["get_arm_status"]["motion_status"] = 255
            return rows
        self.cell.backend.call.side_effect = changing
        report = check_arm_status(self.cell, "left")
        self.assertTrue(report["online"])
        self.assertIsNone(report["controller_reached"])
        self.assertFalse(report["dispatch_ready"])
        self.assertIn("incomplete_feedback:motion_status", report["dispatch_blockers"])

    def test_stationary_blocks_actual_motion_and_retries_incomplete_feedback(self):
        self.rows["get_joint_velocities"]["qd_rad_s"][4] = -.2
        report = wait_still(self.cell, "left")
        self.assertFalse(report["stable"])
        self.assertEqual(report["moving_joints"], [5])
        self.assertIn("moving", report["gaps"])
        self.rows["get_joint_velocities"]["qd_rad_s"][4] = 0.
        self.rows["get_joints"]["packet_timestamps"] = [self.now, self.now]
        report = wait_still(self.cell, "left")
        self.assertFalse(report["stable"])
        self.assertIn("incomplete_feedback:get_joints", report["gaps"])
        del self.rows["get_joints"]["packet_timestamps"]

        def drifting(*args, **kwargs):
            self.rows["get_joints"]["q_rad"][1] += .009
            return self.sample(*args, **kwargs)

        self.cell.backend.call.side_effect = drifting
        report = wait_still(self.cell, "left")
        self.assertFalse(report["stable"])
        self.assertIn("joint_position_changed", report["gaps"])
        self.assertEqual(report.get("last_motion", report)["changed_joints"], [2])

    def test_wrist_capture_logs_pre_and_post_non_arrived_stationary_windows(self):
        self.rows["get_arm_status"]["motion_status"] = 1
        db = Journal(":memory:")
        self.addCleanup(db.close)
        self.cell.backend.snapshot.return_value = {}
        session = ToolSession(self.cell, journal=db)
        frame = dict(frame_id="test-frame", camera="left_wrist")
        with patch.object(self.cell, "capture", return_value=frame) as capture:
            observed = session.call_tool("capture_keyframe", camera="left_wrist", save=False)
        capture.assert_called_once_with("left_wrist", discard_buffer=True)
        self.assertEqual(observed["gaps"], [])
        entries = [event for event in db.events(session.active_job_id) if event["kind"] == "stationary_feedback"]
        self.assertEqual([event["phase"] for event in entries], ["before", "after"])
        for event in entries:
            self.assertTrue(event["report"]["stable"])
            self.assertFalse(event["report"]["controller_reached"])
        self.assertFalse(db.actions(session.active_job_id))

    def test_piper_feedback_resolution_and_station_tolerance(self):
        self.policy.update(read_cell("piper")[0]["feedback_monitor"])
        self.rows["get_joint_velocities"]["qd_rad_s"][1] = -.020
        self.assertEqual(self.confirm(q_rad=[np.deg2rad(.5)]*6)["state"], "COMPLETED")
        self.rows["get_joint_velocities"]["qd_rad_s"][1] = -.021
        self.assertIn("moving", self.confirm()["gaps"])
        self.rows["get_joint_velocities"]["qd_rad_s"][1] = .020
        self.assertIn("joint_target_not_reached", self.confirm(q_rad=[np.deg2rad(.501)]*6)["gaps"])
        target = np.eye(4)
        target[0, 3] = .002
        target[:3, :3] = Rotation.from_euler("x", 1., degrees=True).as_matrix()
        self.assertEqual(self.confirm("move_l", T_base_tcp=target)["state"], "COMPLETED")
        target[0, 3] = .002001
        self.assertIn("tcp_target_not_reached", self.confirm("move_l", T_base_tcp=target)["gaps"])
        target[0, 3] = 0.
        target[:3, :3] = Rotation.from_euler("x", 1.001, degrees=True).as_matrix()
        self.assertIn("tcp_target_not_reached", self.confirm("move_l", T_base_tcp=target)["gaps"])

    def test_no_cached_or_partial_group_can_confirm(self):
        self.rows["get_joints"]["packet_timestamps"] = [100., 100., self.receipt["sent_at_s"]]
        self.assertEqual(self.confirm()["state"], "IN_FLIGHT")
        self.rows["get_joints"]["packet_timestamps"] = [self.now, self.now, None]
        self.assertIn("incomplete_feedback:get_joints", self.confirm()["gaps"])
        del self.rows["get_joints"]["packet_timestamps"]
        self.rows["get_arm_status"]["sdk_timestamp"] = self.now
        self.policy["max_age_s"] = 1.
        self.assertIn("repeated_feedback", self.confirm()["gaps"])

    def test_faults_disabled_drives_and_missing_feedback(self):
        self.rows["get_arm_drives"]["enabled"][0] = False
        self.assertIn("drives_not_enabled", self.confirm("enable_arm")["gaps"])
        self.rows["get_arm_status"]["faults"] = ["arm_status_5"]
        self.assertIn("arm_status_5", self.confirm()["gaps"])
        status = check_arm_status(self.cell, "left")
        self.assertTrue(status["online"])
        self.assertIn("arm_status_5", status["gaps"])
        self.cell.backend.call.side_effect = OSError("offline")
        self.assertFalse(check_arm_status(self.cell, "left")["online"])
        self.assertEqual(self.confirm()["state"], "IN_FLIGHT")

    def test_closure_and_holding_are_distinct(self):
        self.assertEqual(self.confirm("set_gripper_width", width_m=0.)["state"], "IN_FLIGHT")
        trial = self.confirm("set_gripper_width", width_m=0., contact_effort_nm=.6)
        self.assertEqual(trial["feedback"]["closure"], "load_detected")
        self.assertNotIn("contact_effort_nm", self.policy)
        self.policy["contact_effort_nm"] = .5
        result = self.confirm("set_gripper_width", width_m=0.)
        self.assertEqual(result["feedback"]["closure"], "load_detected")
        self.assertNotIn("held", result["feedback"])
        self.assertEqual(self.confirm("set_gripper_width", width_m=.05)["state"], "IN_FLIGHT")
        self.rows["get_gripper_feedback"]["faults"] = ["driver_overcurrent"]
        self.assertIn("driver_overcurrent", self.confirm("set_gripper_width", width_m=0.)["gaps"])

    def test_change_from_measured_baseline_and_explicit_override(self):
        self.receipt["gripper_before"] = dict(width_m=.06, effort_nm=-.15, enabled=True,
                                             faults=[], sdk_timestamp=self.now-.01)
        for target in (0., .01):
            trial = self.confirm("set_gripper_width", width_m=target)
            self.assertEqual(trial["state"], "COMPLETED")
            info = trial["feedback"]
            self.assertEqual(info["stable_samples"], self.policy["stable_samples"])
            self.assertEqual(info["closure"], "load_detected")
            self.assertEqual(info["load_source"], "change_from_baseline")
            self.assertAlmostEqual(info["closed_by_m"], .04)
            self.assertAlmostEqual(info["load_increase_nm"], .65)
            self.assertNotIn("held", info)
        explicit = self.confirm("set_gripper_width", width_m=0., contact_effort_nm=.9)
        self.assertEqual(explicit["state"], "IN_FLIGHT")
        self.policy["contact_effort_nm"] = .9
        self.assertEqual(self.confirm("set_gripper_width", width_m=0.)["state"], "IN_FLIGHT")
        self.assertEqual(self.confirm("set_gripper_width", width_m=.02)["feedback"]["closure"],
                         "target_reached")

    def test_measured_load_floor_is_independent_of_task_tolerances(self):
        from harness.motion.action_feedback import policy_for
        self.policy["contact_effort_nm"] = .9
        task = dict(feedback_monitor=dict(contact_effort_nm=.1, stable_samples=2, joint_tol_rad=.02))
        policy = policy_for(self.cell, task)
        self.assertEqual((policy["stable_samples"], policy["joint_tol_rad"]), (2, .02))
        self.assertEqual(policy["contact_effort_nm"], .9)
        evidence = confirm_action(self.cell, "left", "set_gripper_width", {"width_m": 0.},
                                  self.receipt, policy=policy)
        self.assertEqual(evidence["state"], "IN_FLIGHT")
        task["feedback_monitor"]["contact_effort_nm"] = 1.1
        self.assertEqual(policy_for(self.cell, task)["contact_effort_nm"], 1.1)
        self.assertEqual(self.policy["contact_effort_nm"], .9)

    def test_adaptive_load_rejects_no_change_faults_stale_baselines_and_opening(self):
        initial = dict(width_m=.06, effort_nm=.1, enabled=True, faults=[], sdk_timestamp=self.now-.01)
        for replacement in (dict(width_m=.02), dict(width_m=.01), dict(effort_nm=-.8),
                            dict(enabled=False), dict(faults=["driver_error_status"]),
                            dict(sdk_timestamp=self.now-1.), dict(sdk_timestamp=self.now+1.)):
            self.receipt["gripper_before"] = {**initial, **replacement}
            self.assertEqual(self.confirm("set_gripper_width", width_m=0.)["state"], "IN_FLIGHT")
        self.receipt["gripper_before"] = initial
        self.assertEqual(self.confirm("set_gripper_width", width_m=.07)["state"], "IN_FLIGHT")
        self.rows["get_gripper_feedback"]["enabled"] = False
        self.assertEqual(self.confirm("set_gripper_width", width_m=0.)["state"], "IN_FLIGHT")

    def test_adaptive_load_needs_distinct_consecutive_settled_packets(self):
        self.receipt["gripper_before"] = dict(width_m=.06, effort_nm=.1, enabled=True,
                                             faults=[], sdk_timestamp=self.now-.01)
        self.rows["get_gripper_feedback"]["sdk_timestamp"] = self.now
        self.policy["stable_samples"] = 1
        self.assertEqual(self.confirm("set_gripper_width", width_m=0.)["state"], "IN_FLIGHT")
        del self.rows["get_gripper_feedback"]["sdk_timestamp"]
        self.policy["stable_samples"] = 3
        def varying(*args, **kwargs):
            self.rows["get_gripper_feedback"]["width_m"] = .02 + .001*(self.cell.backend.call.call_count % 2)
            return self.sample(*args, **kwargs)
        self.cell.backend.call.side_effect = varying
        self.assertEqual(self.confirm("set_gripper_width", width_m=0.)["state"], "IN_FLIGHT")

    def test_no_confirmation_on_stop_disabled_or_interrupted(self):
        self.assertEqual(self.confirm("stop_motion"), self.receipt)
        interrupted = confirm_action(self.cell, "left", "move_j", {}, self.receipt, interrupted=lambda: True)
        self.assertEqual(interrupted["state"], "IN_FLIGHT")
        self.policy["enabled"] = False
        self.assertEqual(self.confirm(), self.receipt)
        self.cell.backend.call.assert_not_called()


class AdapterMonitoring(unittest.TestCase):
    def setUp(self):
        config, cal = read_cell("piper")
        self.arm = next(d for d in config["devices"] if d["id"] == "left")
        self.arm.update(can_name="mock", speed_percent=30, effort_nm=1.)
        self.sdk = Mock()
        modules = patch.dict(sys.modules, piper_sdk=self.sdk, pyrealsense2=Mock())
        modules.start()
        self.addCleanup(modules.stop)
        self.bus = self.sdk.C_PiperInterface_V2.return_value
        self.hw = Hardware(config, cal)
        self.addCleanup(self.hw.close)

    def test_per_packet_timestamps_and_cleanup(self):
        joints = NS(time_stamp=100., joint_state=NS(**{f"joint_{i}": 0 for i in range(1, 7)}))
        self.bus.GetArmJointMsgs.return_value = joints
        parser = Mock(side_effect=lambda frame: setattr(joints, "time_stamp", frame.timestamp))
        port = self.bus.GetCanBus.return_value
        port.callback_function = parser
        def read():
            return self.hw.call("left", "get_feedback", streams=["get_joints"])["get_joints"]
        self.assertEqual(read()["packet_timestamps"], [None, None, None])
        for i in range(3):
            port.callback_function(NS(arbitration_id=0x2A5+i, timestamp=101.+i))
        self.assertEqual(read()["packet_timestamps"], [101., 102., 103.])
        self.assertEqual(parser.call_count, 3)
        self.bus.GetArmJointMsgs.side_effect = LookupError("packet unavailable")
        port.callback_function(NS(arbitration_id=0x2A5, timestamp=104.))
        self.bus.GetArmJointMsgs.side_effect = None
        self.assertEqual(read()["packet_timestamps"], [None, 102., 103.])
        port.callback_function(NS(arbitration_id=0x2A5, timestamp=105.))
        self.assertEqual(read()["packet_timestamps"], [105., 102., 103.])
        self.hw.close()
        self.assertIs(port.callback_function, parser)

    def test_status_and_gripper_flags(self):
        self.bus.GetArmStatus.return_value = NS(time_stamp=1., arm_status=NS(
            arm_status=5, ctrl_mode=1, motion_status=0, mode_feed=1, err_code=0x401))
        status = self.hw.call("left", "get_arm_status")
        self.assertEqual(status["faults"], ["arm_status_5", "error_code_1025",
                                            "joint_1_communication", "joint_3_limit"])
        flags = NS(driver_enable_status=True, sensor_status=True)
        self.bus.GetArmGripperMsgs.return_value = NS(time_stamp=1.,
            gripper_state=NS(grippers_angle=14000, grippers_effort=800, foc_status=flags))
        grip = self.hw.call("left", "get_gripper_feedback")
        self.assertEqual(grip["faults"], ["sensor_status"])
        self.assertTrue(grip["enabled"])

    def test_capture_gripper_reference_before_write(self):
        packet = NS(time_stamp=100., gripper_state=NS(grippers_angle=60000, grippers_effort=100,
                    foc_status=NS(driver_enable_status=True)))
        self.bus.GetArmGripperMsgs.return_value = packet
        self.bus.GetSDKGripperRangeParam.return_value = (0., .07)
        self.bus.GripperCtrl.side_effect = lambda *args: setattr(packet.gripper_state, "grippers_angle", 20000)
        result = self.hw.call("left", "set_gripper_width", width_m=.01)
        before = result["gripper_before"]
        self.assertEqual(before["width_m"], .06)
        self.assertEqual(before["effort_nm"], .1)
        self.assertEqual(before["sdk_range_m"], [0., .07])
        self.assertEqual(self.hw.call("left", "get_gripper_feedback")["width_m"], .02)
        self.bus.GetSDKGripperRangeParam.side_effect = RuntimeError("unsupported")
        self.assertIsNone(self.hw.call("left", "get_gripper_feedback")["sdk_range_m"])
        packet.time_stamp = 0.
        missing = self.hw.call("left", "set_gripper_width", width_m=.01)
        self.assertNotIn("gripper_before", missing)
        self.assertEqual(missing["state"], "IN_FLIGHT")

    def test_defaults_overrides_and_named_units(self):
        receipt = self.hw.call("left", "move_j", q_rad=[0.]*6)
        self.assertGreater(receipt["sent_at_s"], 0.)
        self.bus.MotionCtrl_2.assert_called_once_with(1, 1, 30, 0)
        self.hw.call("left", "set_gripper_width", width_m=.01)
        self.bus.GripperCtrl.assert_called_once_with(10000, 1000, 1, 0)
        self.hw.call("left", "set_gripper_width", width_m=.02, grip_effort_mNm=800)
        self.bus.GripperCtrl.assert_called_with(20000, 800, 1, 0)
        with self.assertRaises(NotSent):
            self.hw.call("left", "set_gripper_width", width_m=.01, grip_effort_mNm=600, effort_nm=1.)

    def test_discard_and_device_timestamps(self):
        rs = sys.modules["pyrealsense2"]
        frames = rs.align.return_value.process.return_value
        color = frames.get_color_frame.return_value
        color.get_data.return_value = np.zeros((1, 1, 3), dtype=np.uint8)
        color.get_frame_number.return_value = 77
        color.get_timestamp.return_value = 1300.
        depth = frames.get_depth_frame.return_value
        depth.get_data.return_value = np.array([[10]], dtype=np.uint16)
        depth.get_units.return_value = .001
        image = self.hw.call("fixed", "capture", discard_buffer=True)
        self.assertEqual(image["discarded_frames"], 1)
        self.assertEqual(image["color_device_frame_id"], 77)
        self.assertAlmostEqual(image["color_device_time_s"], 1.3)
        self.assertEqual(rs.pipeline.return_value.wait_for_frames.call_count, 2)
