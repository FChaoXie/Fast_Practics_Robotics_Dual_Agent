"""Offline calibrated geometry, dispatch and fault injection. Never open a CAN port."""
import time
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from harness import Journal, ToolSession, Workcell, read_cell
from harness.action_feedback import MotionCheckGap
from harness.geometry import solve_fk
from harness.kinematics import piper_mdh, robot_fk
from harness.motion_planner import check_motion


# A virtual flange intersection. Neither arm pose is an operating recommendation.
LEFT = np.array([-.62041735, 1.44943906, -1.05129116, .15189339, .17374943, 0.])
REAR = np.array([.283405, 1.40292821, -.86010834, -.31231609, -.3502131, 0.])
AXIS = np.eye(6)[0]


class Geometry(unittest.TestCase):
    def setUp(self):
        self.cell = Workcell(*read_cell("piper"))
        self.addCleanup(self.cell.backend.close)

    def tearDown(self):
        self.assertFalse(self.cell.backend._open)

    def test_batched_endpoints_match_mdh_and_calibration(self):
        q = np.stack([LEFT, REAR, np.zeros(6)])
        for arm in ("left", "rear"):
            model = self.cell.inter_arm.arms[arm]
            base = self.cell.frames.lookup("world", arm + "_base")
            caps = model.world(q)
            spec = self.cell.config["motion_checks"]["inter_arm"]["model"]
            self.assertEqual(caps.shape, (3, 11, 7))
            for i, entry in enumerate(spec["capsules"]):
                frame = entry["frame"]
                n = {"base": 0, "wrist": 6}.get(frame)
                if n is None:
                    n = int(frame[-1])
                for j, angles in enumerate(q):
                    T = base.copy()
                    if n:
                        T = T @ solve_fk(piper_mdh(1)[:n], angles[:n], convention="modified")
                    if frame == "wrist":
                        T = T @ self.cell.calibration["transforms_m"][f"T_{arm}_link6_{arm}_wrist"]
                    for col, key in ((0, "a_m"), (3, "b_m")):
                        expected = T @ np.r_[entry[key], 1.]
                        assert_allclose(caps[j, i, col:col+3], expected[:3], rtol=0, atol=1e-12)

    def test_crossing_clear_endpoints_and_symmetric_stationary_result(self):
        m = self.cell.inter_arm
        path = [LEFT-.95*AXIS, LEFT+.95*AXIS]
        for q in path:
            self.assertFalse(m.check("left", [q], REAR)["gaps"])
        result = m.check("left", path, REAR)
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["path_fraction"], .5)
        self.assertEqual(result["gaps"], ["inter_arm_collision"])
        reverse = m.check("rear", [REAR], LEFT)
        self.assertAlmostEqual(reverse["min_distance_m"], result["min_distance_m"])
        self.assertEqual(reverse["pair"], result["pair"][::-1])
        review = check_motion(self.cell, "operator", "move_j", {"q_rad": path[1]},
                              seed_rad=path[0], samples=2, peer_q_rad=REAR)
        self.assertTrue(review["collision_checked"])
        self.assertFalse(review["reachable"])
        self.assertIsNone(review["q_rad"])

    def test_budget_and_bad_geometry_fail_closed(self):
        config, cal = read_cell("piper")
        spec = config["motion_checks"]["inter_arm"]
        spec["max_samples"] = 2
        with Workcell(config, cal) as cell:
            self.assertNotEqual(cell.revision, self.cell.revision)
            path = [LEFT-.95*AXIS, LEFT+.95*AXIS]
            self.assertIn("inter_arm_sample_budget", cell.inter_arm.check("left", path, REAR)["gaps"])
        spec["model"]["capsules"].pop(-2)
        with Workcell(config, cal) as cell, self.assertRaises(ValueError):
            _ = cell.inter_arm

    def test_offline_tool_and_single_profile(self):
        db = Journal(":memory:")
        self.addCleanup(db.close)
        session = ToolSession(self.cell, journal=db)
        out = session.call_tool("check_inter_arm_collision", arm="observer",
                                path_rad=[REAR.tolist()], peer_q_rad=LEFT.tolist())
        self.assertEqual(out["gaps"], ["inter_arm_collision"])
        with Workcell(*read_cell("piper_left")) as cell:
            self.assertFalse(ToolSession(cell, journal=db).resolve("check_inter_arm_collision")["bound"])

    def test_sparse_cartesian_path_preserves_timing_and_densifies_ik(self):
        seed = LEFT-.65*AXIS
        goal = robot_fk(self.cell, "left", LEFT-.53*AXIS)["T_base_tcp"]
        review = check_motion(self.cell, "left", "move_l", {"T_base_tcp": goal}, seed_rad=seed,
                              peer_q_rad=REAR, samples=2, times_s=[0., 1.])
        self.assertIn("inter_arm_clearance", review["gaps"])
        self.assertIsNone(review["T_base_tcp"])
        trace = review["candidates"][0]["trajectory"]
        self.assertEqual(trace["samples"], 2)
        self.assertGreaterEqual(trace["ik_samples"], 7)


class Bench:
    def __init__(self):
        self.poses = {"left": np.zeros(6), "rear": np.zeros(6)}
        self.writes, self.reads = [], []
        self.alter = None

    def call(self, device, operation, **args):
        if operation == "get_feedback":
            self.reads.append(device)
            now = time.time()
            rows = dict(get_arm_status=dict(faults=[], motion_status=0),
                        get_arm_drives=dict(enabled=[True]*6, faults=[]),
                        get_joints=dict(q_rad=self.poses[device].tolist(), packet_timestamps=[now]*3),
                        get_joint_velocities=dict(qd_rad_s=[0.]*6, packet_timestamps=[now]*6))
            if self.alter:
                self.alter(device, rows)
            return {s: dict(rows[s], sdk_timestamp=now) for s in args["streams"]}
        self.writes.append((device, operation, args))
        return dict(state="COMPLETED")

    def close(self):
        pass


class Dispatch(unittest.TestCase):
    def setUp(self):
        config, cal = read_cell("piper")
        config["feedback_monitor"].update(poll_s=.001, timeout_s=.01)
        self.bench = Bench()
        self.cell = Workcell(config, cal, backend=self.bench)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.session = ToolSession(self.cell, journal=self.db)
        self.call = self.session.call_tool

    def test_no_startup_reads_safe_motions_and_no_caller_override(self):
        self.assertFalse(self.bench.reads)
        for arm in ("operator", "observer"):
            self.bench.reads.clear()
            self.call("move_j", arm=arm, q_rad=[0.]*6)
            self.assertEqual(set(self.bench.reads), {"left", "rear"})
        self.assertEqual([w[0] for w in self.bench.writes], ["left", "rear"])
        with self.assertRaisesRegex(MotionCheckGap, "override_forbidden"):
            self.call("move_l", arm="left", T_base_tcp=np.eye(4).tolist(), nearby={"peer_q_rad": [0.]*6})
        self.assertEqual(len(self.bench.writes), 2)

    def test_both_directions_and_grip_blocked_stop_exempt(self):
        self.bench.poses.update(left=LEFT, rear=REAR)
        for arm in ("left", "rear"):
            for op, args in (("move_j", dict(q_rad=self.bench.poses[arm].tolist())),
                             ("set_gripper_width", dict(width_m=.03))):
                with self.assertRaisesRegex(MotionCheckGap, "inter_arm_collision"):
                    self.call(op, arm=arm, **args)
        self.assertFalse(self.bench.writes)
        self.bench.reads.clear()
        self.call("stop_motion")
        self.assertFalse(self.bench.reads)
        self.assertEqual({w[0] for w in self.bench.writes}, {"left", "rear"})

    def test_cartesian_reject_then_select_only_with_permission(self):
        self.bench.poses.update(left=LEFT-.65*AXIS, rear=REAR)
        goal = robot_fk(self.cell, "left", LEFT-.53*AXIS)["T_base_tcp"]
        with self.assertRaisesRegex(MotionCheckGap, "inter_arm_clearance"):
            self.call("move_l", arm="operator", T_base_tcp=goal)
        self.assertFalse(self.bench.writes)
        self.call("move_l", arm="operator", T_base_tcp=goal, nearby={"translation_tolerance_m": .03})
        self.assertEqual(len(self.bench.writes), 1)
        selected = np.asarray(self.bench.writes[0][2]["T_base_tcp"])
        self.assertAlmostEqual(np.linalg.norm(selected[:3, 3]-np.asarray(goal)[:3, 3]), .015)

    def test_observer_moving_stale_fault_or_incomplete_blocks(self):
        for reason in ("moving", "fault", "stale_feedback", "incomplete_feedback", "incomplete_feedback:get_joint_velocities"):
            def change(key, rows):
                if key != "rear":
                    return
                if reason == "moving":
                    rows["get_joint_velocities"]["qd_rad_s"][0] = .1
                elif reason.endswith("get_joint_velocities"):
                    rows["get_joint_velocities"]["packet_timestamps"].pop()
                elif reason == "fault":
                    rows["get_arm_drives"]["faults"].append("joint_1_collision_status")
                else:
                    rows["get_joints"]["packet_timestamps"][1] = 1. if reason == "stale_feedback" else None
            self.bench.alter = change
            with self.assertRaisesRegex(MotionCheckGap, reason):
                self.call("move_j", arm="left", q_rad=[0.]*6)
        self.assertFalse(self.bench.writes)

    def test_snapshot_change_after_reservation_never_sends_or_leaves_unknown(self):
        for arm in ("left", "rear"):
            def drift(key, rows):
                if key == arm and self.db.outstanding(self.cell.id):
                    rows["get_joints"]["q_rad"][0] += .1
            self.bench.alter = drift
            with self.assertRaisesRegex(MotionCheckGap, "inter_arm_state_changed"):
                self.call("move_j", arm="left", q_rad=[0.]*6)
            self.assertIsNone(self.db.outstanding(self.cell.id))
        self.assertFalse(self.bench.writes)
        self.bench.alter = None
        self.call("move_j", arm="left", q_rad=[0.]*6)
        self.assertEqual(len(self.bench.writes), 1)

    def test_no_new_write_without_guard_if_replay_changes(self):
        with patch.object(self.db, "has_receipt", return_value=True):
            with self.assertRaisesRegex(MotionCheckGap, "inter_arm_unchecked"):
                self.call("move_j", arm="left", q_rad=[0.]*6)
        self.assertFalse(self.bench.writes)

    def test_missing_model_rejects_motion_without_disabling_stop(self):
        del self.cell.config["motion_checks"]["inter_arm"]["model"]
        with self.assertRaisesRegex(MotionCheckGap, "inter_arm_configuration"):
            self.call("move_j", arm="left", q_rad=[0.]*6)
        self.assertFalse(self.bench.writes)
        self.call("stop_motion", arm="left")
        self.assertEqual(self.bench.writes[0][1], "stop_motion")
