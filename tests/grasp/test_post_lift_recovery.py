"""Read-only recovery tests. All pixels and device feedback come from the offline bench."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from examples.pick_place_offline import Bench, RED, example_task
from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.execution import Invocation


class PostLiftTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.bench = Bench()
        self.bench.tcp[2, 3] = .4
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.grasp = dict(arm="left", camera="fixed", target=RED, tolerance_m=.010)
        self.lift = dict(self.grasp, lift_m=.012, save=True, co_motion_tolerance_m=.003,
                         rise_tolerance_m=.003)

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.library)

    def failed(self, *, shift=(.0042, 0., 0.), feedback=None, reason="object_did_not_follow"):
        task = dict(goal="Trial", budget=dict(calls=180), steps=[
            dict(tool="probe_grasp", args=self.grasp), dict(tool="probe_lift", args=self.lift)],
            verification=dict(id="grasp", arm="left", target=RED), feedback_monitor=feedback or {})
        original = self.bench.call

        def bad_image(device, operation, **kwargs):
            if operation == "capture" and len(self.bench.writes) == 2:
                self.bench.point += shift
                try:
                    return original(device, operation, **kwargs)
                finally:
                    self.bench.point -= shift
            return original(device, operation, **kwargs)

        with patch.object(self.bench, "call", side_effect=bad_image):
            result = self.session().run_task(task)
        self.assertIn(reason, result.reason)
        self.job = self.log.load(result.job_id)
        self.state = self.job["grasp_baselines"]["left"]
        self.path, self.stage = next((p, s) for p, s in self.job["manipulation"].items() if "lift" in s)
        self.assertNotIn("candidate", self.state)
        self.assertNotIn("lift", self.state)
        self.assertEqual(self.state["recheck"], "lift_pending")
        self.assert_writes()
        return next(e["output"] for e in self.log.events(result.job_id) if e.get("name") == "probe_lift")

    def invoke(self, path=None, **changes):
        return Invocation(self.session(), self.job, path or self.path).invoke("probe_lift", dict(self.lift, **changes))

    def assert_writes(self):
        self.assertEqual([op for op, args in self.bench.writes], ["set_gripper_width", "move_l"])
        self.assertEqual(len(self.log.actions(self.job["id"])), 2)

    def test_reread_after_visual_failure_keeps_receipt_and_restores_evidence(self):
        failed = self.failed()
        self.assertIsNone(failed["held"])
        self.assertAlmostEqual(failed["follow_check"]["error_m"], .00412)
        self.assertEqual(failed["follow_check"]["tolerance_m"], .003)
        self.assertAlmostEqual(failed["rise_check"]["rise_m"], .012)
        self.assertEqual(failed["position_check"]["tolerance_m"], .010)
        self.assertTrue(Path(failed["before_keyframe_path"]).is_file())
        self.assertTrue(Path(failed["keyframe_path"]).is_file())
        before, frames = self.stage["before_lift"], self.bench.frames
        resumed = self.session().resume(self.job["id"])
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        held = resumed.facts["probe_lift"]
        self.assertTrue(held["held"])
        self.assertEqual(held["receipt"], failed["receipt"])
        self.assertEqual(held["previous_frame_id"], before["frame_id"])
        self.assertTrue(held["measurement"]["revalidated"])
        self.assertEqual(self.bench.frames, frames + 2)
        saved = self.log.load(resumed.job_id)
        self.assertTrue(saved["evidence"][held["observation_id"]]["held"])
        self.assertTrue(saved["grasp_baselines"]["left"]["candidate"])
        self.assertEqual(saved["manipulation"][self.path]["before_lift"], before)
        self.assert_writes()

    def test_legacy_operator_localization_remains_separate_from_motion(self):
        self.lift.pop("co_motion_tolerance_m")
        self.lift.pop("rise_tolerance_m")
        self.lift["tolerance_m"] = .003
        self.failed(shift=(.0042, 0., 0.), reason="object_not_at_gripper")
        # Old jobs saved the operator's localization edit on the pre-motion
        # frame and the original arguments on the failed tool event.
        self.state.pop("lift_path")
        self.state["recheck"] = "invalid"
        self.stage.pop("lift_criteria")
        self.stage.pop("last_lift_sample")
        self.stage["before_lift"]["position_check"].update(source="operator", tolerance_m=.010)
        self.bench.point[0] = .0042
        failed = self.invoke()
        self.assertEqual(failed["gaps"], ["object_did_not_follow"])
        self.assertEqual(failed["position_check"]["tolerance_m"], .010)
        self.assertEqual(failed["follow_check"]["tolerance_m"], .003)
        self.bench.point[0] = 0.
        self.assertTrue(self.invoke()["held"])
        self.assert_writes()

    def test_read_only_holding_check_and_new_path_cannot_repeat_motion(self):
        self.failed()
        self.assertIn("lift_already_dispatched", self.invoke("other")["gaps"])
        frames = self.bench.frames
        result = Invocation(self.session(), self.job, "review").invoke("check_holding", dict(arm="left"))
        self.assertTrue(result["held"], result.get("gaps"))
        self.assertEqual(self.bench.frames, frames + 2)
        self.assertIn("lift_already_dispatched", self.invoke("another")["gaps"])
        self.assert_writes()

    def test_holding_after_recovery_preserves_lift_camera_and_operator_localization(self):
        task = dict(goal="Trial", steps=[dict(tool="probe_grasp", args=dict(
            self.grasp, tolerance_m=.004, camera="left_wrist"))], verification=dict(id="grasp_candidate"))
        task["budget"] = dict(calls=150)
        job_id = self.session().run_task(task).job_id
        self.job = self.log.load(job_id)
        self.path = "next"
        self.state = self.job["grasp_baselines"]["left"]
        self.job["operator_localization"] = dict(path=self.path, arm="left", tolerance_m=.010,
                                                 action_id=self.state["action_id"])
        self.lift["tolerance_m"] = .003
        self.bench.point[0], self.bench.relative[0] = .005, .009
        self.assertIn("object_did_not_follow", self.invoke()["gaps"])
        self.bench.point[0] = .005
        self.assertTrue(self.invoke()["held"])
        result = Invocation(self.session(), self.job, "review").invoke("check_holding", dict(arm="left"))
        self.assertTrue(result["held"], result.get("gaps"))
        self.assertEqual(result["measurement"]["position_check"]["tolerance_m"], .010)
        self.assertEqual(result["camera"], "fixed")
        strict = Invocation(self.session(), self.job, "strict").invoke(
            "check_holding", dict(arm="left", tolerance_m=.002))
        self.assertIn("object_not_at_gripper", strict["gaps"])
        self.assert_writes()

    def test_nested_pick_and_place_resumes_after_original_lift(self):
        task = example_task()
        task["steps"][0]["args"]["tolerance_m"] = .006
        task["feedback_monitor"] = dict(co_motion_tolerance_m=.001)
        original = self.bench.call

        def bad_image(device, operation, **kwargs):
            if operation == "capture" and len(self.bench.writes) == 5:
                self.bench.point[0] += .004
                try:
                    return original(device, operation, **kwargs)
                finally:
                    self.bench.point[0] -= .004
            return original(device, operation, **kwargs)

        with patch.object(self.bench, "call", side_effect=bad_image):
            paused = self.session().run_task(task)
        self.assertIn("object_did_not_follow", paused.reason)
        self.assertEqual(len(self.bench.writes), 5)
        resumed = self.session().resume(paused.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertTrue(resumed.facts["pick_and_place"]["placed"])
        self.assertEqual(len(self.bench.writes), 9)
        self.assertEqual(sum(".lift." in a["path"] for a in resumed.actions), 1)

    def test_transient_follow_gap_at_placement_restores_evidence_before_transport(self):
        task = dict(goal="Place", budget=dict(calls=160), steps=[
            dict(tool="probe_grasp", args=self.grasp), dict(tool="probe_lift", args=self.lift),
            dict(tool="place_object", args=dict(self.grasp, approach_m=.04, destination=[.015, .006, .4]))],
            verification=dict(id="placed", arm="left", target=RED))
        original = self.bench.call

        def bad_placement(device, operation, **kwargs):
            if operation == "capture" and self.bench.frames == 4:
                self.bench.point[0] += .004
                try:
                    return original(device, operation, **kwargs)
                finally:
                    self.bench.point[0] -= .004
            return original(device, operation, **kwargs)

        with patch.object(self.bench, "call", side_effect=bad_placement):
            paused = self.session().run_task(task)
        self.assertIn("missing_confirmed_holding", paused.reason)
        self.assertEqual(len(self.bench.writes), 2)
        state = self.log.load(paused.job_id)["grasp_baselines"]["left"]
        self.assertEqual(state["lift_gaps"], ["object_did_not_follow"])
        resumed = self.session().resume(paused.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(len(self.bench.writes), 6)
        self.assertEqual(sum(".lift." in a["path"] for a in resumed.actions), 1)
        self.assertEqual(sum(e["kind"] == "lift_revalidated" for e in self.log.events(paused.job_id)), 1)

    def test_placement_still_requires_its_own_tighter_check(self):
        self.failed()
        self.bench.point[0] = .0015
        frames = self.bench.frames
        result = Invocation(self.session(), self.job, "place").invoke(
            "place_object", dict(self.grasp, approach_m=.04, tolerance_m=.001, destination=[.015, .006, .4]))
        self.assertIn("object_not_at_gripper", result["gaps"])
        self.assertEqual(self.bench.frames, frames + 3)
        self.assert_writes()

    def test_alignment_observes_its_landmarks_after_recovery(self):
        self.failed()
        frames = self.bench.frames
        args = dict(self.grasp, tolerance_m=.001, destination=[0., 0., .412])
        aligned = Invocation(self.session(), self.job, "align").invoke("align_objects", args)
        self.assertTrue(aligned["aligned"], aligned.get("gaps"))
        self.assertEqual(self.bench.frames, frames + 3)
        Invocation(self.session(), self.job, "again").invoke("align_objects", args)
        self.assertEqual(self.bench.frames, frames + 4)
        self.assert_writes()

    def test_journal_completion_survives_missing_stage_receipt(self):
        self.failed()
        self.stage.pop("lift")
        self.state.pop("lift_path")
        self.assertIn("lift_already_dispatched", self.invoke("new")["gaps"])
        self.assertTrue(self.invoke()["held"])
        self.assert_writes()

    def test_omitted_speed_matches_dispatch_default_without_accepting_other_speeds(self):
        self.cell.inventory.devices["left"]["speed_percent"] = 27
        self.failed()
        intent = self.stage["lift_intent"]["args"]
        self.assertNotIn("speed_percent", intent)
        self.assertEqual(self.bench.writes[-1][1]["speed_percent"], 27)
        self.assertIsNone(self.invoke(speed_percent=31)["held"])
        intent["speed_percent"] = 31
        self.assertIn("grasp_action_changed", self.invoke(speed_percent=31)["gaps"])
        intent.pop("speed_percent")
        self.cell.inventory.devices["left"]["speed_percent"] = 15
        self.assertTrue(self.invoke()["held"])
        self.assert_writes()

    def test_camera_restart_requires_two_advancing_rgbd_exposures(self):
        self.failed()
        for sample in (self.stage["before_lift"], self.stage["last_lift_sample"]):
            sample.update(camera_stream_id="old", color_device_frame_id=110, depth_device_frame_id=111,
                          color_device_time_s=10., depth_device_time_s=10.)
        original = self.bench.call
        valid = False

        def restarted(device, operation, **kwargs):
            frame = original(device, operation, **kwargs)
            if operation == "capture":
                frame.update(camera_stream_id="new", depth_device_frame_id=self.bench.frames,
                             color_device_time_s=20. + self.bench.frames,
                             depth_device_time_s=20. + self.bench.frames if valid else 10.)
            return frame

        with patch.object(self.bench, "call", side_effect=restarted):
            self.assertIn("missing_new_frame", self.invoke()["gaps"])
            valid = True
            self.assertTrue(self.invoke()["held"])
        self.assert_writes()

    def test_duplicate_images_do_not_count(self):
        self.failed()
        original = self.bench.call
        same = self.bench.frames + 1

        def repeated(device, operation, **kwargs):
            result = original(device, operation, **kwargs)
            if operation == "capture":
                result["color_device_frame_id"] = same
            return result

        with patch.object(self.bench, "call", side_effect=repeated):
            self.assertIn("missing_new_frame", self.invoke()["gaps"])
        self.assertNotIn("lift", self.state)
        self.assertTrue(self.invoke()["held"])
        self.assert_writes()

    def test_lost_contact_never_repaired_by_appearance(self):
        self.failed()
        self.bench.effort = 0.
        Invocation(self.session(), self.job, "read").invoke("get_gripper_feedback", dict(arm="left"))
        self.bench.effort = .3
        self.assertEqual(self.state["recheck"], "invalid")
        self.assertIsNone(self.invoke()["held"])
        self.assert_writes()

    def ambiguous(self, drift=0.):
        self.cell.config.setdefault("feedback_monitor", {})["width_tol_m"] = .001
        self.failed()
        self.bench.width, self.bench.effort = .001, -.341
        self.bench.point[0] += drift
        result = self.invoke()
        self.assertIsNone(result["held"])
        self.assertIn("ambiguous_grasp", result["gaps"])
        self.assertEqual(result["contact_check"]["closed_limit_m"], .001)
        self.assertEqual(self.state["recheck"], "lift_pending")
        self.assertNotIn("candidate", self.state)
        self.assertNotIn("lift", self.state)
        return result

    def test_closed_limit_preserves_reference_but_needs_two_new_passing_frames(self):
        self.assertEqual(self.ambiguous()["gaps"], ["ambiguous_grasp"])
        self.assertIsNone(self.invoke()["held"])
        self.bench.width = .0011
        frames = self.bench.frames
        self.assertTrue(self.invoke()["held"])
        self.assertEqual(self.bench.frames, frames + 2)
        self.assert_writes()

    def test_contact_uncertainty_also_reports_visual_drift(self):
        result = self.ambiguous(.005)
        self.assertIn("object_did_not_follow", result["gaps"])
        self.assertGreater(result["follow_check"]["error_m"], .003)
        self.assertEqual(result["follow_check"]["tolerance_m"], .003)
        self.assertEqual(result["position_check"]["tolerance_m"], .010)
        self.assert_writes()

    def legacy_ambiguous(self):
        self.ambiguous()
        self.state["recheck"] = "invalid"
        self.state.pop("lift_gaps", None)
        self.log.event(self.job["id"], "tool", name="probe_lift", path=self.path, args=self.lift,
                       output=dict(arm="left", held=None, candidate=False, gaps=["missing_grasp_baseline"],
                                   receipt=self.stage["lift"]))
        self.bench.width = .0011

    def test_legacy_recheck_and_continue_recovers_from_frameless_denial(self):
        self.legacy_ambiguous()
        self.log.save(self.job)
        frames = self.bench.frames
        self.assertTrue(self.log.advise(self.job["id"], self.job["version"], self.job["question"],
                                        "recheck and continue"))
        result = self.session().follow(self.job["id"], advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["probe_lift"]["receipt"], self.stage["lift"])
        self.assertTrue(result.facts["probe_lift"]["held"])
        self.assertEqual(self.bench.frames, frames + 2)
        self.assert_writes()

    def test_legacy_recheck_needs_matching_exposure(self):
        self.legacy_ambiguous()
        self.stage["last_lift_sample"]["frame_id"] = "different"
        frames = self.bench.frames
        self.assertIsNone(self.invoke()["held"])
        self.assertEqual(self.bench.frames, frames)
        self.assert_writes()

    def test_legacy_recheck_rejects_later_loss_of_contact(self):
        self.legacy_ambiguous()
        self.log.event(self.job["id"], "tool", name="get_gripper_feedback", args=dict(arm="left"),
                       output=dict(arm="left", width_m=0., effort_nm=0., enabled=True, faults=[]))
        self.assertIsNone(self.invoke()["held"])
        self.assert_writes()

    def test_loss_after_ambiguous_reading_cannot_be_undone_by_an_image(self):
        self.ambiguous()
        self.bench.width = self.bench.effort = 0.
        Invocation(self.session(), self.job, "read").invoke("get_gripper_feedback", dict(arm="left"))
        self.bench.width, self.bench.effort = .0011, -.341
        self.assertEqual(self.state["recheck"], "invalid")
        self.assertIn("empty_closure", self.invoke()["gaps"])
        self.assert_writes()

    def test_changed_criteria_or_receipt_cannot_change_observation(self):
        self.failed()
        frames = self.bench.frames
        for change in (dict(co_motion_tolerance_m=.009), dict(lift_m=.010), dict(grasp_offset_m=[0, 0, 0]),
                       dict(camera="left_wrist"), dict(target="different")):
            self.assertIsNone(self.invoke(**change)["held"])
        self.stage["lift"]["state"] = "UNKNOWN"
        self.assertIsNone(self.invoke()["held"])
        self.assertEqual(self.bench.frames, frames)
        self.assert_writes()

    def test_intervening_write_disqualifies_recovery(self):
        self.failed()
        self.session().call_tool("move_l", arm="left", T_base_tcp=self.bench.tcp.tolist())
        self.assertIsNone(self.invoke()["held"])
        self.assertEqual(len(self.bench.writes), 3)

    def test_optional_rise_and_follow_limits_frozen_at_dispatch(self):
        self.cell.config.setdefault("feedback_monitor", {}).update(co_motion_tolerance_m=.001, rise_tolerance_m=.005)
        self.lift.pop("co_motion_tolerance_m")
        self.lift["rise_tolerance_m"] = .002
        result = self.failed(shift=(0., 0., -.003), feedback=dict(co_motion_tolerance_m=.004),
                             reason="lift_not_observed")
        self.assertEqual(result["follow_check"]["tolerance_m"], .004)
        self.assertEqual(result["rise_check"]["tolerance_m"], .002)
        self.assertAlmostEqual(result["rise_check"]["error_m"], .003)
        self.job["task"]["feedback_monitor"]["co_motion_tolerance_m"] = .020
        held = self.invoke()
        self.assertTrue(held["held"], held["gaps"])
        self.assertEqual(held["measurement"]["follow_check"]["tolerance_m"], .004)
        self.assert_writes()
