"""All contacts, arm feedback and pixels are generated locally. No physical drivers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from unittest.mock import patch
import json

import numpy as np

from harness import Journal, ToolSession, Workcell, build_catalog, read_cell
from harness import manipulation
from harness.motion.action_feedback import MotionCheckGap

from examples.pick_place_offline import Bench, RED, example_task


class StreamingBench(Bench):
    """Exercise the actual stationary and receipt monitors with synthetic timestamps."""
    def call(self, device, operation, **args):
        if operation == "get_feedback":
            return {name: self.call(device, name) for name in args["streams"]}
        if operation == "get_arm_status":
            return dict(arm_status=0, ctrl_mode=1, motion_status=0, faults=[], sdk_timestamp=time())
        if operation == "get_arm_drives":
            return dict(enabled=[True]*6, faults=[], sdk_timestamp=time())
        if operation == "get_joints":
            return dict(q_rad=[0.]*6, sdk_timestamp=time())
        if operation == "get_joint_velocities":
            return dict(qd_rad_s=[0.]*6, sdk_timestamp=time())
        if operation == "capture":
            assert args["discard_buffer"] is True
        if operation in ("move_l", "set_gripper_width"):
            before = self.call(device, "get_gripper_feedback") if operation == "set_gripper_width" else None
            super().call(device, operation, **args)
            return dict(state="IN_FLIGHT", sent_at_s=time(), gripper_before=before)
        result = super().call(device, operation, **args)
        return dict(result, source="piper_sdk", sdk_timestamp=time())


class ManipulationTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.device = Bench()
        self.cell = Workcell(*read_cell("sim"), backend=self.device)
        self.session = ToolSession(self.cell, journal=self.db, library=self.root / "library")
        self.args = example_task(adaptive=False)["steps"][0]["args"]
        self.dest = self.args.pop("destination")

    def test_catalog_binds_same_skills_without_device_io(self):
        catalog = build_catalog()
        for platform in ("sim", "piper", "piper_left"):
            inv = Workcell(*read_cell(platform), backend=self.device).inventory
            for name in ("capture_keyframe", "find_object", "activate_observe", "align_objects",
                         "probe_view", "probe_grasp", "probe_lift", "probe_alignment",
                         "pick_object", "place_object", "pick_and_place", "check_holding"):
                spec = catalog.resolve(name, inv)
                self.assertTrue(spec["bound"], spec)
                self.assertEqual(spec["writes"], name not in ("capture_keyframe", "find_object", "check_holding"))
        self.assertFalse(self.device.writes)
        self.assertEqual(self.device.frames, 0)

    def transfer(self, **extra):
        args = dict(self.args, destination=self.dest, **extra)
        return self.session.run_task(dict(goal="transfer", steps=[dict(tool="pick_and_place", args=args)],
                                     verification=dict(id="placed", arm="left", target=RED)))

    def test_transfer_correction_and_selective_storage(self):
        out = self.transfer(save_keyframes=["localize", "test_lift", "after_place"])
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        result = out.facts["pick_and_place"]
        self.assertTrue(result["placed"])
        self.assertFalse(result["held"])
        np.testing.assert_allclose(result["correction_m"], [.004, 0., 0.])
        self.assertEqual(len(list(self.root.rglob("*.npz"))), 3)
        self.assertEqual(len(out.actions), 9)
        self.assertFalse(self.session.pending_images)
        self.assertEqual(self.device.writes[3][1]["contact_effort_nm"], .2)
        self.assertEqual(self.device.writes[4][1]["speed_percent"], 30)
        job = self.db.load(out.job_id)
        # Automatic discovery adds one charged local tool per searched exposure.
        # Keep the original bound for all other operations and the actual task cap.
        proposals = [e for e in self.db.events(out.job_id) if e["kind"] == "tool"
                     and e["name"] == "discover_regions"]
        self.assertTrue(proposals)
        self.assertEqual(len(proposals), len({e["output"]["frame_id"] for e in proposals}))
        self.assertLessEqual(job["calls"] - len(proposals), 64)
        self.assertLessEqual(job["calls"], job["limits"]["calls"])

    def test_adaptive_transfer_without_contact_or_width_priors(self):
        for sdk, expected in (([0., .07], .07), (None, .06)):
            with self.subTest(sdk=sdk):
                self.device.__init__()
                self.device.sdk_range_m = sdk
                task = example_task()
                args = task["steps"][0]["args"]
                self.assertTrue({"width_m", "open_width_m", "contact_effort_nm"}.isdisjoint(args))
                out = self.session.run_task(task)
                self.assertEqual(out.status, "SUCCEEDED", out.reason)
                ticks = [p for op, p in self.device.writes if op == "set_gripper_width"]
                self.assertEqual([p["width_m"] for p in ticks], [expected, 0., expected])
                self.assertNotIn("contact_effort_nm", ticks[1])
                self.assertEqual(out.facts["pick_and_place"]["placed"], True)

    def test_piper_feedback_path_fits_default_call_budget(self):
        config, calibration = read_cell("sim")
        policy = dict(read_cell("piper")[0]["feedback_monitor"], poll_s=.0001, timeout_s=.5)
        config.update(platform="piper", feedback_monitor=policy)
        for target in (RED, "red"):
            with self.subTest(target=target):
                self.session.cell = Workcell(config, calibration, backend=StreamingBench())
                task = example_task()
                task.pop("budget")
                task["steps"][0]["args"]["target"] = task["verification"]["target"] = target
                def local_mask(ctx, frame, target):
                    return dict(masks=[frame["depth"] > 0], gaps=[])
                with patch.dict(self.session.catalog.handlers, segment=local_mask):
                    out = self.session.run_task(task)
                self.assertEqual(out.status, "SUCCEEDED", out.reason)
                self.assertEqual(len(out.actions), 9)
                self.assertEqual(out.actions[3]["details"]["feedback"]["load_source"], "change_from_baseline")
                self.assertLessEqual(self.db.load(out.job_id)["calls"], 64)

    def test_adaptive_grip_force_without_residual_or_residual_without_force(self):
        for fault, gap in (("unchanged", "no_measured_closing_load"), ("uncertain", "ambiguous_grasp"),
                           ("stale", "stale_gripper_feedback")):
            with self.subTest(fault=fault):
                self.device.__init__()
                self.device.fault = fault
                out = self.session.run_task(example_task(retry=True))
                self.assertIn(gap, out.reason)
                self.assertEqual(len(out.actions), 4)
                self.assertFalse(any(".lift." in a["path"] for a in out.actions))

    def test_pending_adaptive_close_reuses_reference_and_never_replays(self):
        self.device.fault = "pending_close"
        out = self.session.run_task(example_task())
        self.assertEqual(out.status, "RECONCILE")
        self.assertEqual(len(out.actions), 4)
        self.device.fault = ""
        self.db.reconcile(out.actions[-1]["id"], "COMPLETED", "test", "fixture only")
        result = self.session.resume(out.job_id)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(self.device.writes), 9)
        self.assertEqual(sum(p.get("width_m") == 0. for _, p in self.device.writes), 1)

    def test_adaptive_trial_lift_and_read_only_recheck(self):
        self.device.tcp[2, 3] = .4
        call = self.session.call_tool
        trial = call("probe_grasp", target=RED, tolerance_m=.001)
        self.assertTrue(trial["candidate"], trial)
        self.assertAlmostEqual(trial["measurement"]["effort_change_nm"], .3)
        self.assertAlmostEqual(trial["measurement"]["width_residual_m"], .02)
        self.assertIsNone(call("check_holding")["held"])
        self.assertTrue(call("probe_lift", target=RED, tolerance_m=.001, lift_m=.02)["held"])
        self.assertTrue(call("check_holding")["held"])
        self.device.effort = 0.
        self.assertIsNone(call("check_holding")["held"])
        self.device.effort = .3
        self.assertIsNone(call("check_holding")["held"])
        self.assertEqual(len(self.device.writes), 2)
        call("set_gripper_width", width_m=.06, arm="left")
        self.assertIn("missing_grasp_context", call("check_holding")["gaps"])

    def test_holding_evidence_before_and_after_lift(self):
        for lift in (False, True):
            with self.subTest(lift=lift):
                self.device.__init__()
                self.device.tcp[2, 3] = .4
                args = dict(target=RED, tolerance_m=.001)
                steps = [dict(tool="probe_grasp", args=args)]
                if lift:
                    steps.append(dict(tool="probe_lift", args=dict(args, lift_m=.02)))
                steps.append(dict(tool="check_holding"))
                out = self.session.run_task(dict(goal="held", steps=steps,
                       verification=dict(id="grasp", target=RED, arm="left")))
                self.assertEqual(out.status == "SUCCEEDED", lift, out.reason)
                self.assertEqual(len(out.actions), 1 + int(lift))

    def test_stale_release_feedback_cannot_trigger_retreat(self):
        original = self.device.call
        def stale_after_release(device, op, **args):
            value = original(device, op, **args)
            if len(self.device.writes) == 8 and op == "get_gripper_feedback":
                value.update(source="piper_sdk", sdk_timestamp=1.)
            return value
        with patch.object(self.device, "call", side_effect=stale_after_release):
            task = example_task()
            task["feedback_monitor"] = {"max_age_s": .3}
            out = self.session.run_task(task)
        self.assertIn("stale_gripper_feedback", out.reason)
        self.assertEqual(len(out.actions), 8)

    def test_piper_raw_baseline_must_be_fresh_and_confirmed(self):
        from types import SimpleNamespace
        ctx = SimpleNamespace(cell=Workcell(*read_cell("piper"), backend=self.device), job={"task": {}})
        before = dict(width_m=.07, effort_nm=.03, sdk_timestamp=5.)
        monitor = dict(stable=True, closure="load_detected", load_source="change_from_baseline")
        receipt = dict(details=dict(gripper_before=before, sent_at_s=6., feedback=monitor))
        self.assertEqual(manipulation._close_baseline(ctx, receipt, {}), ({}, None))
        before["sdk_timestamp"] = 5.99
        self.assertEqual(manipulation._close_baseline(ctx, receipt, {}), (before, "load_detected"))
        monitor["closure"] = "target_reached"
        self.assertEqual(manipulation._close_baseline(ctx, receipt, {}), (before, "target_reached"))
        monitor["stable"] = False
        self.assertEqual(manipulation._close_baseline(ctx, receipt, {}), ({}, None))

    def test_no_lift_on_empty_or_weak_grasp(self):
        for fault, expected in (("empty", "empty_closure"), ("weak", "insufficient_gripper_effort")):
            with self.subTest(fault=fault):
                self.device.__init__()
                self.device.fault = fault
                out = self.transfer()
                self.assertIn(expected, out.reason)
                self.assertEqual(len(out.actions), 4)
                before = list(self.device.writes)
                self.session.resume(out.job_id)
                self.assertEqual(before, self.device.writes)

    def test_explicit_candidate_after_confirmed_empty_grip(self):
        self.device.fault = "empty_once"
        out = self.session.run_task(example_task(retry=True))
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(out.facts["pick_and_place"]["candidate_index"], 1)
        self.assertEqual(len(out.actions), 13)
        self.assertEqual(sum(".lift." in action["path"] for action in out.actions), 1)
        self.assertEqual(self.db.load(out.job_id).get("requests", 0), 0)
        self.assertAlmostEqual(self.device.writes[6][1]["T_base_tcp"][0][3], .006)
        np.testing.assert_allclose(self.device.point, self.dest)

    def test_uncertain_grip_or_failed_lift_does_not_reopen(self):
        for fault, writes in (("weak", 4), ("uncertain", 4), ("stuck", 5)):
            with self.subTest(fault=fault):
                self.device.__init__()
                self.device.fault = fault
                out = self.session.run_task(example_task(retry=True, adaptive=False))
                self.assertNotEqual(out.status, "SUCCEEDED")
                self.assertEqual(len(out.actions), writes)
                self.assertFalse(any(".retry" in a["path"] for a in out.actions))

    def test_no_replay_after_exhausted_empty_grips(self):
        self.device.fault = "empty"
        out = self.session.run_task(example_task(retry=True))
        self.assertEqual(len(out.actions), 8)
        self.assertIn("empty_closure", out.reason)
        again = self.session.resume(out.job_id)
        self.assertEqual(out.actions, again.actions)
        self.assertEqual(len(self.device.writes), 8)
        self.assertFalse(any(".lift." in action["path"] for action in again.actions))

    def test_failed_lift_cannot_trigger_transport(self):
        for fault in ("stuck", "stale"):
            with self.subTest(fault=fault):
                self.device.__init__()
                self.device.fault = fault
                out = self.transfer()
                self.assertNotEqual(out.status, "SUCCEEDED")
                self.assertEqual(len(out.actions), 5)
                before = list(self.device.writes)
                self.session.resume(out.job_id)
                self.assertEqual(before, self.device.writes)

    def test_object_still_attached_on_retreat_fails_placement(self):
        self.device.fault = "retained"
        out = self.transfer()
        self.assertIn("object_outside_destination", out.reason)
        self.assertEqual(len(out.actions), 9)

    def test_in_flight_stays_at_first_write(self):
        self.device.fault = "pending"
        out = self.transfer()
        self.assertEqual(out.status, "RECONCILE")
        self.assertEqual(len(out.actions), 1)
        self.assertEqual(self.device.frames, 1)
        self.device.fault = ""
        self.db.reconcile(out.actions[0]["id"], "COMPLETED", "test", "fixture only")
        result = self.session.resume(out.job_id)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(self.device.writes), 9)

    def test_view_repeats_only_on_evidence_gap(self):
        self.device.fault = "occluded"
        p = np.eye(4)
        q = p.copy()
        q[0, 3] = .04
        args = dict(target=RED, camera="left_wrist", candidate_poses=[p.tolist(), q.tolist()])
        result = self.session.call_tool("activate_observe", **args)
        self.assertFalse(result["gaps"], result)
        self.assertTrue(result["moved"])
        self.assertEqual(len(self.device.writes), 2)
        self.assertFalse(self.session.call_tool("activate_observe", **args)["moved"])
        self.assertEqual(len(self.device.writes), 2)

    def test_view_skips_only_a_rejected_pose_and_not_arm_faults(self):
        self.device.fault = "occluded"
        args = dict(target=RED, camera="left_wrist", offsets_m=[[.01, 0, 0], [.04, 0, 0]])
        with patch("harness.execution.prepare", side_effect=MotionCheckGap("stale_joint_feedback")):
            with self.assertRaisesRegex(MotionCheckGap, "stale_joint_feedback"):
                self.session.call_tool("activate_observe", **args)
        with patch("harness.execution.prepare", side_effect=MotionCheckGap("no_feasible_candidate")):
            result = self.session.call_tool("activate_observe", **args)
        self.assertFalse(result["moved"])
        self.assertEqual(result["rejected"], [1, 0])
        self.assertIn("no_feasible_candidate", result["gaps"])
        self.assertFalse(self.device.writes)
        def skip_first(ctx, arm, operation, params):
            if params["T_base_tcp"][0][3] == .04:
                raise MotionCheckGap("no_feasible_candidate")
            self.device.fault = ""
        with patch("harness.execution.prepare", side_effect=skip_first):
            observed = self.session.call_tool("activate_observe", **args)
        self.assertEqual(observed["rejected"], [1])
        self.assertFalse(observed["gaps"], observed)
        self.assertEqual(len(self.device.writes), 1)
        self.assertAlmostEqual(self.device.tcp[0, 3], .01)

    def test_interrupted_view_never_retries_earlier_rejected_pose(self):
        self.device.fault = "occluded"
        args = dict(target=RED, camera="left_wrist", offsets_m=[[.01, 0, 0], [.04, 0, 0]])
        def pending_second(ctx, arm, operation, params):
            if params["T_base_tcp"][0][3] == .04:
                raise MotionCheckGap("no_feasible_candidate")
            self.device.fault = "pending"
        with patch("harness.execution.prepare", side_effect=pending_second):
            first = self.session.run_task(dict(goal="observe", steps=[dict(tool="activate_observe", args=args)],
                                               verification={"id":"measured"}))
        self.assertEqual(first.status, "RECONCILE", first.reason)
        self.device.fault = ""
        self.db.reconcile(first.actions[0]["id"], "COMPLETED", "test", "fixture only")
        second = self.session.resume(first.job_id)
        self.assertEqual(second.status, "SUCCEEDED", second.reason)
        self.assertEqual(second.facts["activate_observe"]["rejected"], [1])
        self.assertEqual(len(self.device.writes), 1)

    def test_alignment_remeasures(self):
        self.device.attached = True
        self.device.tcp[2, 3] = .4
        # A pre-attached fixture must be declared by the workcell.
        self.cell.inventory.devices["left"]["rigid_markers"] = [RED]
        out = self.session.run_task(dict(goal="align", steps=[dict(tool="align_objects",
            args=dict(target=RED, destination=self.dest, tolerance_m=.001))],
            verification=dict(id="aligned")))
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(len(out.actions), 1)
        self.assertEqual(self.device.frames, 2)

    def test_still_keyframe_pre_post_and_no_upload(self):
        cell = Workcell(*read_cell("piper"), backend=self.device)
        self.session.cell = cell
        def sample(t):
            return dict(stable=True, gaps=[], pose=dict(T_base_tcp=np.eye(4).tolist(), sdk_timestamp=t))
        with patch("harness.feedback_monitor.wait_still", side_effect=[
                dict(stable=False, gaps=["moving"]), sample(1), sample(1), sample(2), sample(3)]):
            call = self.session.call_tool
            first = call("capture_keyframe", camera="left_wrist")
            self.assertEqual(first["gaps"], ["moving"])
            self.assertEqual(self.device.frames, 0)
            second = call("capture_keyframe", camera="left_wrist")
            self.assertEqual(second["gaps"], ["stale_pose_feedback"])
            third = call("capture_keyframe", camera="left_wrist")
            with np.load(third["keyframe_path"], allow_pickle=False) as data:
                meta = json.loads(data["metadata_json"].item())
                self.assertEqual(meta["poses"]["left"]["sdk_timestamp"], 2)
                np.testing.assert_allclose(data["T_base_camera"],
                    cell.calibration["transforms_m"]["T_left_tcp_left_wrist"])
                self.assertIn("depth", data)
            self.assertEqual(len(list(self.root.rglob("*.npz"))), 1)
            self.assertFalse(self.session.pending_images)

    def test_other_wrist_observes_both_arms_in_operator_base(self):
        cell = self.session.cell = Workcell(*read_cell("piper"), backend=self.device)
        left, rear = np.eye(4), np.eye(4)
        left[:3, 3], rear[:3, 3] = [.3, .02, .25], [.12, .08, .3]
        samples = [dict(stable=True, gaps=[], pose=dict(T_base_tcp=t.tolist(), sdk_timestamp=i))
                   for i, t in enumerate((left, rear, left, rear), 1)]
        with patch("harness.feedback_monitor.wait_still", side_effect=samples) as wait:
            frame = self.session.call_tool("capture_keyframe", camera="rear_wrist", arm="left", save=False)
        self.assertEqual([c.args[1] for c in wait.call_args_list], ["left", "rear"] * 2)
        matrices = cell.calibration["transforms_m"]
        expected = np.array(matrices["T_left_base_rear_base"]) @ rear @ matrices["T_rear_tcp_rear_wrist"]
        np.testing.assert_allclose(frame["T_base_camera"], expected, atol=1e-12)
        np.testing.assert_allclose(frame["T_base_tcp"], left)
        self.assertEqual(frame["poses_after"]["rear"]["sdk_timestamp"], 4)

    def test_repeated_depth_device_stamp_prevents_grasp_without_counter(self):
        original = self.device.call
        def repeated_depth(device, operation, **args):
            value = original(device, operation, **args)
            if operation == "capture":
                value.update(depth_device_time_s=123.75, color_device_time_s=self.device.frames)
            return value
        with patch.object(self.device, "call", side_effect=repeated_depth):
            out = self.session.run_task(example_task())
        self.assertIn("missing_new_frame", out.reason)
        self.assertEqual(len(out.actions), 2)

    def test_still_pose_drift_compared_only_to_configured_tolerance(self):
        self.session.cell = Workcell(*read_cell("piper"), backend=self.device)
        self.session.cell.config.pop("feedback_monitor", None)
        a, b = np.eye(4), np.eye(4)
        b[0, 3] += .02
        b[:2, :2] = [[0, -1], [1, 0]]
        samples = [dict(stable=True, gaps=[], pose=dict(T_base_tcp=t.tolist(), sdk_timestamp=i))
                   for i, t in enumerate((a, b), 1)]
        with patch("harness.feedback_monitor.wait_still", side_effect=samples * 2):
            first = self.session.call_tool("capture_keyframe", camera="fixed", arm="left", save=False)
            self.assertEqual(first["gaps"], [])
            self.assertAlmostEqual(first["pose_delta"]["left"]["position_m"], .02)
            self.assertAlmostEqual(first["pose_delta"]["left"]["rotation_rad"], np.pi / 2)
            self.session.cell.config["feedback_monitor"] = dict(position_tol_m=.001)
            task = dict(goal="still", steps=[dict(tool="capture_keyframe",
                        args=dict(camera="fixed", arm="left"))], feedback_monitor={"rotation_tol_rad": .01})
            second = self.session.run_task(task)
            self.assertIn("keyframe_position_changed", second.reason)
            self.assertIn("keyframe_rotation_changed", second.reason)
            self.assertFalse(list(self.root.rglob("*.npz")))

    def test_interruption_before_lift_requires_fresh_contact(self):
        self.device.tcp[2, 3] = .4
        self.device.attached = True
        self.device.effort = .3
        args = dict(target=RED, lift_m=.01, tolerance_m=.001, width_m=0, contact_effort_nm=.2)
        task = dict(goal="lift", steps=[dict(tool="probe_lift", args=args)], verification={"id": "grasp"})
        with patch.object(manipulation.Stages, "write", side_effect=LookupError("before dispatch")):
            first = self.session.run_task(task)
        self.assertFalse(first.actions)
        self.device.width = 0.
        self.device.effort = 0.
        second = self.session.resume(first.job_id)
        self.assertIn("empty_closure", second.reason)
        self.assertFalse(second.actions)
        self.assertEqual(self.device.frames, 2)
