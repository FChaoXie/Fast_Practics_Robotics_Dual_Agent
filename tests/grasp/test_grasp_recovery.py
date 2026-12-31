"""Offline grasp recovery through public tools, synthetic pixels and actuator writes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from examples.pick_place_offline import Bench, RED
from harness import Journal, ToolSession, Workcell, read_cell


class GraspRecoveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = Journal(":memory:")
        self.addCleanup(log.close)
        self.bench = Bench()
        self.bench.tcp[2, 3] = .4
        cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.call = ToolSession(cell, journal=log, library=Path(tmp.name) / "library").call_tool
        self.args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.001)

    def lift(self):
        return self.call("probe_lift", lift_m=.02, **self.args)

    def rejected_lift(self):
        trial = self.call("probe_grasp", **self.args)
        self.assertTrue(trial["candidate"], trial)
        self.bench.point[0] = .004
        rejected = self.lift()
        self.assertIn("object_not_at_gripper", rejected["gaps"])
        self.assertIsNone(rejected["held"])
        self.bench.point[0] = 0.
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width"])

    def assert_no_recovery(self):
        writes = list(self.bench.writes)
        for _ in range(2):
            check = self.call("check_holding", **self.args)
            self.assertIs(check["candidate"], False)
            self.assertIn(check["holding_state"], ("unknown", "empty"))
            self.assertIsNot(check["held"], True, check)
        denied = self.lift()
        self.assertTrue(denied["gaps"], denied)
        self.assertIsNot(denied["held"], True, denied)
        self.assertEqual(self.bench.writes, writes)

    def test_fresh_recheck_restores_candidate_then_lifts_without_reclosing(self):
        self.rejected_lift()
        frames = self.bench.frames
        check = self.call("check_holding", **self.args)
        self.assertGreaterEqual(self.bench.frames - frames, 2)
        self.assertFalse(check["gaps"])
        self.assertTrue(check["candidate"], check)
        self.assertIsNone(check["held"])
        self.assertEqual(len(self.bench.writes), 1)
        lifted = self.lift()
        self.assertTrue(lifted["held"], lifted)
        self.assertAlmostEqual(lifted["lift_m"], .02)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])

    def test_repeated_camera_counter_is_only_one_observation(self):
        self.rejected_lift()
        original = self.bench.call
        counter = self.bench.frames + 1

        def repeat_frame(device, operation, **args):
            reply = original(device, operation, **args)
            if operation == "capture":
                # Host UUIDs and grip timestamps advance while the camera repeats a frame.
                reply["color_device_frame_id"] = counter
            return reply

        with patch.object(self.bench, "call", side_effect=repeat_frame):
            self.assert_no_recovery()

    def test_looser_recheck_cannot_override_original_distance_limit(self):
        self.rejected_lift()
        self.bench.point[0] = .004
        loose = dict(self.args, tolerance_m=.01)
        check = self.call("check_holding", **loose)
        self.assertIs(check["candidate"], False)
        denied = self.call("probe_lift", lift_m=.02, **loose)
        self.assertTrue(denied["gaps"], denied)
        self.assertEqual(len(self.bench.writes), 1)

    def test_empty_close_cannot_acquire_a_candidate_from_later_feedback(self):
        self.bench.fault = "empty"
        trial = self.call("probe_grasp", contact_effort_nm=.2, **self.args)
        self.assertIn("empty_closure", trial["gaps"])
        self.bench.fault = ""
        self.bench.width, self.bench.effort = .02, .3
        self.assert_no_recovery()

    def test_reopening_and_reclosing_breaks_the_original_grasp(self):
        self.rejected_lift()
        for width in (.06, 0.):
            self.call("set_gripper_width", arm="left", width_m=width)
        self.assertTrue(self.bench.attached)
        self.args["contact_effort_nm"] = .2
        self.assert_no_recovery()

    def test_rejected_initial_close_was_never_a_candidate(self):
        original = self.bench.call

        def shift_on_close(device, operation, **args):
            reply = original(device, operation, **args)
            if operation == "set_gripper_width":
                self.bench.point[0] = .004
            return reply

        with patch.object(self.bench, "call", side_effect=shift_on_close):
            trial = self.call("probe_grasp", **self.args)
        self.assertFalse(trial["candidate"])
        self.assertIn("object_not_at_gripper", trial["gaps"])
        self.bench.point[0] = 0.
        self.assert_no_recovery()

    def test_drop_after_confirmed_lift_cannot_recover_from_appearance(self):
        self.assertTrue(self.call("probe_grasp", **self.args)["candidate"])
        self.assertTrue(self.lift()["held"])
        self.bench.attached = False
        self.bench.point[2] = .4
        self.bench.width, self.bench.effort = 0., 0.
        dropped = self.call("check_holding", **self.args)
        self.assertIn("object_not_at_gripper", dropped["gaps"])
        self.assertIn("empty_closure", dropped["gaps"])
        self.bench.point[:] = self.bench.tcp[:3, 3]
        self.bench.width, self.bench.effort = .02, .3
        self.assert_no_recovery()

    def test_explicit_lift_rechecks_before_dispatch_and_tracks_after(self):
        self.rejected_lift()
        frames = self.bench.frames
        lifted = self.lift()
        self.assertTrue(lifted["held"], lifted)
        self.assertEqual(self.bench.frames - frames, 3)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])

    def test_offset_or_threshold_cannot_override_trial(self):
        self.rejected_lift()
        self.bench.point[0] = .004
        changed = self.call("probe_lift", **self.args, lift_m=.02, grasp_offset_m=[-.004, 0., 0.])
        self.assertIn("object_not_at_gripper", changed["gaps"])
        self.bench.point[0] = 0.
        self.bench.width = .06  # original opening, even though effort is high
        changed = self.call("probe_lift", **self.args, lift_m=.02, contact_effort_nm=.1)
        self.assertIn("no_measured_closing_load", changed["gaps"])
        self.assertEqual(len(self.bench.writes), 1)

    def test_repeated_gripper_packet_cannot_restore_trial(self):
        self.rejected_lift()
        original = self.bench.call
        stamp = self.bench.frames + 1

        def repeat_packet(device, operation, **args):
            reply = original(device, operation, **args)
            if operation == "get_gripper_feedback":
                reply["sdk_timestamp"] = stamp
            return reply

        with patch.object(self.bench, "call", side_effect=repeat_packet):
            self.assertIn("stale_gripper_feedback", self.lift()["gaps"])
        self.assertEqual(len(self.bench.writes), 1)

    def test_intervening_arm_motion_blocks_recovery(self):
        self.rejected_lift()
        self.call("move_l", arm="left", T_base_tcp=self.bench.tcp.tolist())
        self.assert_no_recovery()

    def test_negative_read_between_checks_cannot_be_erased_by_later_load(self):
        self.rejected_lift()
        self.bench.effort = 0.
        self.call("get_gripper_feedback", arm="left")
        self.bench.effort = .3
        self.assert_no_recovery()

    def test_changed_selector_cannot_inherit_a_trial_on_the_same_pixels(self):
        self.rejected_lift()
        self.args.update(target=dict(RED, lower=[199, 0, 0]), contact_effort_nm=.2)
        self.assert_no_recovery()

    def test_read_only_recovery_does_not_authorize_transport(self):
        self.rejected_lift()
        self.assertTrue(self.call("check_holding", arm="left")["candidate"])
        place = self.call("place_object", **self.args, destination=[0., 0., .45], approach_m=.02)
        self.assertIn("missing_confirmed_holding", place["gaps"])
        self.assertEqual(len(self.bench.writes), 1)

    def test_unverified_lift_never_resumed_as_a_new_trial(self):
        self.rejected_lift()
        self.bench.fault = "stuck"
        failed = self.lift()
        self.assertTrue(failed["gaps"])
        self.assertEqual(len(self.bench.writes), 2)
        self.bench.fault = ""
        self.bench.point[:] = self.bench.tcp[:3, 3]
        self.assert_no_recovery()


class GraspCheckpointTests(TestCase):
    """A durable task, including a legacy checkpoint without an invalidation reason."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.bench = Bench()
        self.bench.tcp[2, 3] = .4
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.library)

    def legacy_task(self):
        args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.001)
        task = dict(goal="Test grasp", budget=dict(calls=120), steps=[
            dict(tool="probe_grasp", args=args),
            dict(tool="probe_lift", args=dict(args, lift_m=.02))],
            verification=dict(id="grasp", arm="left", target=RED))
        original = self.bench.call

        def missed_frame(device, operation, **kwargs):
            if operation == "capture" and self.bench.frames == 2:
                self.bench.point[0] = .0052
            return original(device, operation, **kwargs)

        with patch.object(self.bench, "call", side_effect=missed_frame):
            result = self.session().run_task(task)
        self.assertIn("object_not_at_gripper", result.reason)
        job = self.log.load(result.job_id)
        trial = job["grasp_baselines"]["left"]
        self.assertNotIn("candidate", trial)
        self.assertEqual(trial.pop("recheck"), "pending")
        self.log.save(job)
        self.bench.point[0] = 0.
        return result.job_id

    def test_restore_rechecks_legacy_trial_from_same_journal(self):
        jid = self.legacy_task()
        resumed = self.session().resume(jid)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        events = [e for e in self.log.events(jid) if e["kind"] == "grasp_revalidated"]
        self.assertEqual(len(events), 1)
        self.assertNotEqual(events[0]["previous_frame_id"], events[0]["frame_id"])

    def test_legacy_trial_without_documented_visual_loss_stays_invalid(self):
        jid = self.legacy_task()
        with self.log.db as db:
            db.execute("DELETE FROM events WHERE job=? AND json_extract(event,'$.name')='probe_lift'", (jid,))
        resumed = self.session().resume(jid)
        self.assertIn("missing_grasp_baseline", resumed.reason)
        self.assertEqual(len(self.bench.writes), 1)

    def test_legacy_trial_with_intervening_load_loss_stays_invalid(self):
        jid = self.legacy_task()
        self.log.event(jid, "tool", name="get_gripper_feedback",
                       output=dict(arm="left", enabled=True, faults=[], width_m=.02, effort_nm=0.))
        resumed = self.session().resume(jid)
        self.assertIn("missing_grasp_baseline", resumed.reason)
        self.assertEqual(len(self.bench.writes), 1)

    def test_reentering_a_failed_close_cannot_recreate_candidate(self):
        self.bench.fault = "empty"
        task = dict(goal="Trial", steps=[dict(tool="probe_grasp", args=dict(
            target=RED, tolerance_m=.001, contact_effort_nm=.2))],
            verification=dict(id="grasp_candidate"))
        declined = self.session().run_task(task)
        self.assertIn("empty_closure", declined.reason)
        self.bench.width, self.bench.effort = .02, .3
        resumed = self.session().resume(declined.job_id)
        self.assertIn("grasp_trial_invalidated", resumed.reason)
        self.assertEqual(len(self.bench.writes), 1)

    def test_reentering_original_stage_preserves_double_review(self):
        from harness.runtime.execution import Invocation
        jid = self.legacy_task()
        job = self.log.load(jid)
        path = self.log.actions(jid)[0]["path"].rpartition(".close.")[0]
        n = self.bench.frames
        out = Invocation(self.session(), job, path).invoke("probe_grasp", job["steps"][0]["args"])
        self.assertTrue(out.get("candidate"), out.get("gaps"))
        self.assertIsNone(out["held"])
        self.assertEqual(self.bench.frames - n, 2)
        self.assertEqual(len(self.bench.writes), 1)

    def test_piper_recheck_uses_live_feedback_and_guarded_lift(self):
        from tests.adapters.test_piper_closed_loop import PiperBench

        class RGBDBench(PiperBench):
            depth_counter = False

            def _frame(self):
                frame = super()._frame()
                if self.depth_counter:
                    frame["depth_device_frame_id"] = self.frames
                return frame

        bench = RGBDBench()
        cell = Workcell(*read_cell("piper"), backend=bench)
        bench.attach(cell)
        session = ToolSession(cell, journal=self.log, library=self.library)
        args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.003,
                    grasp_offset_m=[0., 0., .025])
        trial = session.call_tool("probe_grasp", **args)
        self.assertIs(trial.get("candidate"), True, trial.get("gaps"))
        point = bench.point.copy()
        bench.point[0] += .008
        miss = session.call_tool("probe_lift", lift_m=.012, **args)
        self.assertIn("object_not_at_gripper", miss["gaps"])
        bench.point[:] = point
        incomplete = session.call_tool("check_holding", arm="left")
        self.assertIn("missing_new_frame", incomplete["gaps"])
        self.assertFalse(incomplete["candidate"])
        bench.depth_counter = True
        observed = session.call_tool("check_holding", arm="left")
        self.assertIs(observed.get("candidate"), True, observed.get("gaps"))
        self.assertIsNone(observed["held"])
        self.assertEqual(len(bench.writes), 1)
        lifted = session.call_tool("probe_lift", lift_m=.012, **args)
        self.assertTrue(lifted["held"], lifted.get("gaps"))
        self.assertEqual([op for op, _ in bench.writes], ["set_gripper_width", "move_l"])
        checks = [e["report"] for e in self.log.events(session.active_job_id) if e["kind"] == "motion_check"]
        self.assertTrue(checks[-1]["collision_checked"])
