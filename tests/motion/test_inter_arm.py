"""Offline calibrated geometry, dispatch and fault injection. Never open a CAN port."""
import time
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from tests.piper_fixture import read_test_cell
from harness import Journal, ToolSession, Workcell, read_cell
from harness.motion.action_feedback import MotionCheckGap
from harness.perception.geometry import solve_fk
from harness.motion.kinematics import piper_mdh, robot_fk
from harness.motion.motion_planner import check_motion


# A virtual flange intersection. Neither arm pose is an operating recommendation.
LEFT = np.array([-.62041735, 1.44943906, -1.05129116, .15189339, .17374943, 0.])
REAR = np.array([.283405, 1.40292821, -.86010834, -.31231609, -.3502131, 0.])
AXIS = np.eye(6)[0]


class Geometry(unittest.TestCase):
    def setUp(self):
        self.cell = Workcell(*read_test_cell("piper"))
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
        config, cal = read_test_cell("piper")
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
            rows = dict(get_arm_status=dict(faults=[], motion_status=0, arm_status=0, ctrl_mode=1),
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
        config, cal = read_test_cell("piper")
        config["feedback_monitor"].update(poll_s=.001, timeout_s=.01)
        self.bench = Bench()
        self.cell = Workcell(config, cal, backend=self.bench)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.session = ToolSession(self.cell, journal=self.db)
        self.call = self.session.call_tool

    def test_active_readiness_is_consistent_for_both_station_profiles(self):
        for profile in ("piper_left", "piper"):
            cell = Workcell(*read_cell(profile), backend=self.bench)
            call = ToolSession(cell, journal=self.db).call_tool
            for reason in ("drives_not_enabled", "controller_not_reached",
                           "not_in_can_control", "incomplete_feedback:motion_status"):
                def alter(key, rows):
                    if key == "left":
                        if reason == "drives_not_enabled":
                            rows["get_arm_drives"]["enabled"][3] = False
                        elif reason == "not_in_can_control":
                            rows["get_arm_status"]["ctrl_mode"] = 0
                        else:
                            rows["get_arm_status"]["motion_status"] = 1 if reason == "controller_not_reached" else 255

                self.bench.alter = alter
                status = call("check_arm_status", arm="left")
                self.assertIs(status["dispatch_ready"], False)
                self.assertIn(reason, status["dispatch_blockers"])
                for op, args in (("move_j", dict(q_rad=[0.]*6)),
                                 ("set_gripper_width", dict(width_m=.03))):
                    with self.subTest(profile=profile, op=op, reason=reason), self.assertRaisesRegex(MotionCheckGap, reason):
                        call(op, arm="left", **args)
                self.assertFalse(self.bench.writes)
                self.assertIsNone(self.db.outstanding(cell.id))

    def test_disabled_drive_does_not_disable_enable_or_stop(self):
        def alter(key, rows):
            rows["get_arm_drives"]["enabled"] = [False] * 6
        self.bench.alter = alter
        self.call("enable_arm", arm="left")
        self.call("stop_motion", arm="left")
        self.assertEqual([op for _, op, _ in self.bench.writes], ["enable_arm", "stop_motion"])

    def test_unsupported_arm_counts_or_missing_guard_fail_before_feedback_except_stop(self):
        for count, configured in ((1, False), (2, False), (3, True), (3, False)):
            config, cal = read_cell("piper_left" if count == 1 else "piper")
            if count == 3:
                config["devices"].append(dict(config["devices"][0], id="third"))
            if not configured:
                config.pop("motion_checks")
            bench = Bench()
            cell = Workcell(config, cal, backend=bench)
            session = ToolSession(cell, journal=self.db)
            self.assertFalse(session.resolve("check_inter_arm_collision")["bound"])
            self.assertEqual(cell.inventory.dispatch_configuration_gap(),
                             "active_arm_configuration" if count == 1 else "inter_arm_configuration")
            for name in ("move_j", "move_l", "grip", "adjust_view"):
                self.assertIn(cell.inventory.dispatch_configuration_gap(), session.resolve(name)["missing"])
            for name in ("stop_motion", "enable_arm", "get_joints"):
                self.assertTrue(session.resolve(name)["bound"])
            for op, args in (("move_j", dict(q_rad=[0.]*6)), ("move_l", dict(T_base_tcp=np.eye(4))),
                             ("set_gripper_width", dict(width_m=.03))):
                with self.subTest(count=count, configured=configured, op=op), self.assertRaisesRegex(
                        MotionCheckGap, "active_arm_configuration" if count == 1 else "inter_arm_configuration"):
                    session.call_tool(op, arm="left", **args)
            self.assertFalse(bench.writes)
            self.assertFalse(bench.reads)
            stop = session.call_tool("stop_motion")
            self.assertEqual({arm for arm, op, _ in bench.writes if op == "stop_motion"},
                             set(cell.inventory.candidates("arm")))
            self.db.unlock_motion(cell.id, stop["lock_id"], "tester", "simulated dispatch complete")

    def test_profile_drift_during_final_snapshot_prevents_write(self):
        from harness.runtime.execution import NotDispatched
        def switch(key, rows):
            if self.db.outstanding(self.cell.id):
                self.cell.inventory.devices["left"]["speed_percent"] = 15
        self.bench.alter = switch
        with self.assertRaisesRegex(NotDispatched, "execution_profile_changed"):
            self.call("move_j", arm="left", q_rad=[0.]*6)
        self.assertFalse(self.bench.writes)
        self.assertEqual(self.db.actions(self.session.active_job_id)[0]["state"], "NOT_SENT")

    def test_active_readiness_rechecked_after_reservation(self):
        for profile in ("piper_left", "piper"):
            cell = Workcell(*read_cell(profile), backend=self.bench)
            session = ToolSession(cell, journal=self.db)
            def alter(key, rows):
                if key == "left" and self.db.outstanding(cell.id):
                    rows["get_arm_drives"]["enabled"][1] = False
            self.bench.alter = alter
            with self.subTest(profile=profile), self.assertRaisesRegex(MotionCheckGap, "drives_not_enabled"):
                session.call_tool("move_j", arm="left", q_rad=[0.]*6)
            self.assertFalse(self.bench.writes)
            self.assertEqual(self.db.actions(session.active_job_id)[0]["state"], "NOT_SENT")

    def test_unsupported_piper_parameters_rejected_before_sensor_access(self):
        for tool, extra in (("move_j", dict(q_rad=[0.]*6, speed=1)),
                            ("move_j", dict(q_rad=[0.]*6, speed_percent=True)),
                            ("set_gripper_width", dict(width_m=.03, effort=1)),
                            ("set_gripper_width", dict(width_m=.03, contact_effort_nm=-1)),
                            ("enable_arm", dict(disable=True))):
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                self.call(tool, arm="left", **extra)
        self.assertFalse(self.bench.reads)
        self.assertFalse(self.bench.writes)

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

    def test_stationary_non_arrived_peer_can_be_checked_but_not_assumed_clear(self):
        def unarrived(key, rows):
            if key == "left":
                rows["get_arm_status"]["motion_status"] = 1
        self.bench.alter = unarrived
        self.call("move_j", arm="rear", q_rad=[0.]*6)
        self.assertEqual(len(self.bench.writes), 1)
        check, = [e["report"] for e in self.db.events(self.session.active_job_id) if e["kind"] == "motion_check"]
        peer = check["peer_feedback"]
        self.assertTrue(check["collision_checked"])
        self.assertEqual(peer["arm"], "left")
        self.assertEqual(peer["stable_samples"], self.cell.config["feedback_monitor"]["stable_samples"])
        self.assertTrue(peer["stable"])
        self.assertFalse(peer["controller_reached"])
        self.assertEqual(peer["moving_joints"], [])
        self.assertEqual(peer["changed_joints"], [])
        self.bench.poses.update(left=LEFT, rear=REAR)
        with self.assertRaisesRegex(MotionCheckGap, "inter_arm_collision"):
            self.call("move_j", arm="rear", q_rad=REAR.tolist())
        self.assertEqual(len(self.bench.writes), 1)

    def test_unarrived_active_arm_remains_blocked_without_moving_label(self):
        def unarrived(key, rows):
            if key == "left":
                rows["get_arm_status"]["motion_status"] = 1
        self.bench.alter = unarrived
        with self.assertRaisesRegex(MotionCheckGap, "controller_not_reached"):
            self.call("move_j", arm="left", q_rad=[0.]*6)
        self.assertFalse(self.bench.writes)
        rejected, = [e for e in self.db.events(self.session.active_job_id) if e["kind"] == "inter_arm_recheck"]
        self.assertEqual(rejected["feedback"]["left"]["motion_status"], 1)
        self.assertEqual(rejected["feedback"]["left"]["qd_rad_s"], [0.]*6)
        job = self.db.load(self.session.active_job_id)
        self.assertFalse(job["last_motion_check"]["dispatch_ready"])
        self.assertTrue(job["last_motion_check"]["reachable"])
        self.assertEqual(job["last_dispatch"]["state"], "NOT_SENT")
        self.assertFalse(job["last_dispatch"]["completion_confirmed"])

    def test_offline_preview_does_not_claim_controller_readiness(self):
        q = [0.] * 6
        result = self.call("check_motion", arm="left", operation="move_j",
                           args={"q_rad": q}, seed_rad=q, peer_q_rad=q)
        self.assertTrue(result["reachable"])
        self.assertIsNone(result["dispatch_ready"])
        self.assertIsNone(result["completion_confirmed"])
        job = self.db.load(self.session.active_job_id)
        self.assertEqual(job["last_motion_preview"]["phase"], "preview")
        self.assertNotIn("last_dispatch", job)
        self.assertFalse(self.bench.reads)
        self.assertFalse(self.bench.writes)

    def test_controller_recovery_observes_real_monitor_before_guarded_retry(self):
        self.cell.config["feedback_monitor"].update(timeout_s=.08)
        recover = False
        def status(key, rows):
            if key == "left":
                prior = self.db.actions(self.session.active_job_id)
                arrived = recover and any(row["state"] == "NOT_SENT" for row in prior)
                rows["get_arm_status"].update(arm_status=0, ctrl_mode=1, motion_status=0 if arrived else 1)
        self.bench.alter = status
        task = dict(goal="Move", steps=[dict(tool="move_j", args=dict(arm="left", q_rad=[0.]*6))],
                    verification=dict(id="equals", value="$move_j.state", target="COMPLETED"))
        held = self.session.run(task, wait=False, advisor=None)
        self.assertEqual(held.status, "WAITING_INPUT", held.reason)
        self.assertEqual([a["state"] for a in held.actions], ["NOT_SENT"])
        self.assertFalse(self.bench.writes)
        report = self.db.load(held.job_id)["last_controller_wait"]
        self.assertTrue(report["stationary"])
        self.assertFalse(report["dispatch_ready"])
        recover = True
        done = self.session.run(task, wait=False, advisor=None)
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertEqual([a["state"] for a in done.actions], ["NOT_SENT", "COMPLETED"])
        self.assertEqual(len(self.bench.writes), 1)
        job = self.db.load(done.job_id)
        self.assertTrue(job["last_controller_wait"]["dispatch_ready"])
        self.assertTrue(job["last_motion_check"]["dispatch_ready"])
        self.assertTrue(job["last_dispatch"]["completion_confirmed"])

    def test_non_arrived_peer_requires_new_packets_and_stationary_position(self):
        for reason in ("repeated_feedback", "joint_position_changed", "moving"):
            stamp = time.time()
            self.bench.reads.clear()
            def change(key, rows):
                if key != "left":
                    return
                rows["get_arm_status"]["motion_status"] = 1
                if reason == "repeated_feedback":
                    rows["get_joints"]["packet_timestamps"] = [stamp]*3
                elif reason == "joint_position_changed":
                    rows["get_joints"]["q_rad"][2] += self.bench.reads.count(key)*.01
                else:
                    rows["get_joint_velocities"]["qd_rad_s"][4] = -.2
            self.bench.alter = change
            with self.assertRaisesRegex(MotionCheckGap, reason):
                self.call("move_j", arm="rear", q_rad=[0.]*6)
            self.assertFalse(self.bench.writes)
            check, = [e["report"] for e in self.db.events(self.session.active_job_id) if e["kind"] == "motion_check"]
            peer = check["peer_feedback"]
            if reason == "joint_position_changed":
                self.assertEqual(peer["changed_joints"], [3])
            if reason == "moving":
                self.assertEqual(peer["moving_joints"], [5])

    def test_observer_resamples_stale_feedback_before_check(self):
        def warming_up(key, rows):
            if key == "left" and self.bench.reads.count(key) == 1:
                rows["get_joints"]["packet_timestamps"][0] = 1.
        self.bench.alter = warming_up
        self.call("move_j", arm="rear", q_rad=[0.]*6)
        self.assertEqual(len(self.bench.writes), 1)
        self.assertEqual(self.bench.reads.count("left"), 3)

    def test_recheck_rejects_reversed_though_not_expired_packets(self):
        def older(key, rows):
            if key == "left" and self.db.outstanding(self.cell.id):
                rows["get_joints"]["packet_timestamps"][2] -= .1
        self.bench.alter = older
        with self.assertRaisesRegex(MotionCheckGap, "feedback_time_reversed"):
            self.call("move_j", arm="rear", q_rad=[0.]*6)
        self.assertFalse(self.bench.writes)
        self.assertIsNone(self.db.outstanding(self.cell.id))

    def test_recheck_rejects_active_joint_packet_older_than_planning_sample(self):
        for profile in ("piper_left", "piper"):
            cell = Workcell(*read_cell(profile), backend=self.bench)
            session = ToolSession(cell, journal=self.db)
            def older(key, rows):
                if key == "left" and self.db.outstanding(cell.id):
                    rows["get_joints"]["packet_timestamps"][1] -= .2
            self.bench.alter = older
            with self.subTest(profile=profile), self.assertRaisesRegex(MotionCheckGap, "feedback_time_reversed"):
                session.call_tool("move_j", arm="left", q_rad=[0.]*6)
            self.assertFalse(self.bench.writes)
            self.assertEqual(self.db.actions(session.active_job_id)[0]["state"], "NOT_SENT")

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
