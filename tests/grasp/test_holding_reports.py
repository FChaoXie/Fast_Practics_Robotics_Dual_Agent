"""Offline recovery of an already lifted object with an ambiguous jaw opening."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from examples.pick_place_offline import Bench, RED, example_task
from harness import Journal, ToolSession, Workcell, read_cell
from harness.grasp.holding_reports import active_report, independent, pending_path
from harness.planner.planning import ModelPlanner


POSE = dict(tool="get_end_pose", args=dict(arm="left"), **{"as": "geometry"})
RELEASE = dict(tool="set_gripper_width", args=dict(arm="left", width_m=.06))


class ThinSample(Bench):
    reads = 0

    def call(self, device, operation, **args):
        result = super().call(device, operation, **args)
        if operation == "move_l" and self.attached:
            self.width = .001
        if operation == "get_gripper_feedback":
            self.reads += 1
        return result


class HoldingReportTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.bench = ThinSample()
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.cell.config["feedback_monitor"] = dict(width_tol_m=.001, lift_observation_frames=3)

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.library)

    def pending(self, tail=(), *, nested=False, upload=True):
        if nested:
            task = example_task()
        else:
            self.bench.tcp[2, 3] = .4
            args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.010)
            lift = dict(args, lift_m=.012, co_motion_tolerance_m=.003, rise_tolerance_m=.003, save=True)
            task = dict(goal="Inspect the red sample", steps=[
                dict(tool="probe_grasp", args=args), dict(tool="probe_lift", args=lift), *tail],
                verification=dict(id="grasp", arm="left", target=RED))
        task.update(constraints=dict(allow_image_upload=upload), budget=dict(calls=220))
        self.result = self.session().run_task(task)
        self.assertEqual(self.result.status, "WAITING_INPUT", self.result.reason)
        self.assertIn("ambiguous_grasp", self.result.reason)
        self.job_id = self.result.job_id
        self.original = self.log.load(self.job_id)
        self.path = pending_path(self.original)
        self.assertTrue(self.path, self.original["failure"].get("origin"))
        assessment = self.original["manipulation"][self.path]["latest_assessment"]
        self.assertIs(assessment["visual_support"], True, assessment)
        self.assertEqual(assessment["contact"], "ambiguous")
        self.actions = self.log.actions(self.job_id)
        self.reads, self.frames, self.writes = self.bench.reads, self.bench.frames, list(self.bench.writes)

    def reply(self, text, advisor=None):
        self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id, text))
        with patch.object(self.log, "submit", side_effect=AssertionError("unexpected dispatch")) as submit:
            self.result = self.session().follow(self.job_id, advisor=advisor, wait=False)
            submit.assert_not_called()
        self.assertEqual(self.log.actions(self.job_id), self.actions)
        self.assertEqual(self.bench.writes, self.writes)
        return self.log.load(self.job_id)

    def assert_report(self, job, source, keys):
        self.assertEqual(self.result.status, "WAITING_INPUT", self.result.reason)
        report = job["holding_report"]
        self.assertEqual(active_report(self.session(), job), report)
        self.assertEqual(report["source"], source)
        self.assertEqual(report["action_id"], self.actions[-1]["id"])
        self.assertEqual(list(report["observations"]), keys, report.get("message"))
        self.assertFalse(report["physical_proof"])
        self.assertEqual(job["position"], self.original["position"])
        self.assertNotIn("lift", job["grasp_baselines"]["left"])
        # A previous successful lift stays in the history if a later check
        # failed. The report must not recreate a currently valid proof.
        self.assertNotIn("probe_lift", job["facts"])
        archived = job.get("historical_facts", {}).get("probe_lift", {})
        self.assertEqual(archived.get("value"), self.original["facts"].get("probe_lift"))
        self.assertFalse(any(row.get("held") and row.get("arm") == "left"
                             for row in job["evidence"].values()))
        self.assertEqual(job["human"], self.original["human"])

    def test_double_confirmation_runs_only_independent_observations_across_restart(self):
        self.pending([POSE, RELEASE])
        first = self.reply("confirm holding")
        self.assertEqual(first["operator_update"]["decision"], "holding_conflict")
        self.assertIn("ambiguous_grasp", self.result.reason)
        self.assertNotIn("holding_report", first)
        second = self.reply("再次确认抓取")
        self.assert_report(second, "operator", ["geometry"])
        self.assertEqual((self.bench.reads, self.bench.frames), (self.reads, self.frames))
        self.assertEqual(second["failure"], self.original["failure"])
        self.assertEqual(second["grasp_baselines"], self.original["grasp_baselines"])
        self.assertNotIn("geometry", self.result.facts)

    def test_observation_plan_must_not_authorize_motion_or_repeated_contact_checks(self):
        self.pending()
        self.reply("已确认抓取")
        model = Mock(return_value=dict(probes=[], steps=[POSE, dict(tool="get_gripper_feedback", args=dict(arm="left")),
                                               RELEASE]))
        saved = self.reply("confirm holding", ModelPlanner(model))
        self.assert_report(saved, "operator", ["geometry"])
        model.assert_called_once()
        self.assertEqual((self.bench.reads, self.bench.frames), (self.reads, self.frames))
        session = self.session()
        for tool in ("verify_grasp", "check_holding", "probe_lift", "probe_grasp", "pick_and_place",
                     "move_l", "stop_motion", "unknown", "release_alias"):
            self.assertFalse(independent(session, dict(tool_aliases={"release_alias": "set_gripper_width"}), tool))

    def test_confirmation_does_not_save_pending_settings_or_survive_a_new_assessment(self):
        self.pending()
        self.reply("width_tol_m=0.9mm")
        saved = self.reply("confirm holding")
        self.assertEqual(saved["operator_update"]["decision"], "confirm")
        self.assertNotIn("review_criteria", saved["manipulation"][self.path])
        self.reply("discard changes")
        waiting = self.reply("confirm holding")
        waiting["manipulation"][self.path]["latest_assessment"]["frame_ids"] = ["different"]
        self.log.save(waiting)
        changed = self.reply("confirm holding")
        self.assertNotIn("holding_report", changed)
        self.assertEqual(changed["operator_update"]["decision"], "holding_conflict")
        changed["grasp_baselines"]["left"]["action_id"] = "other"
        self.log.save(changed)
        stale = self.reply("confirm holding")
        self.assertNotIn("holding_report", stale)
        self.assertEqual(stale["operator_update"]["decision"], "not_applied")
        self.assertEqual(self.bench.reads, self.reads)

    def test_different_calibration_invalidates_the_report(self):
        self.pending()
        self.reply("confirm holding")
        job = self.reply("confirm holding")
        self.assertIsNotNone(active_report(self.session(), job))
        job["grasp_baselines"]["left"]["calibration"] = "another revision"
        self.assertIsNone(active_report(self.session(), job))
        job = self.log.load(self.job_id)
        job["manipulation"][self.path]["before_lift"]["calibration_version"] = "another revision"
        self.assertIsNone(active_report(self.session(), job))

    def test_inconclusive_refresh_preserves_operator_report_without_proving_a_grasp(self):
        self.pending([POSE])
        self.reply("confirm holding")
        accepted = self.reply("confirm holding")["holding_report"]
        original = self.bench.call

        def no_depth(device, operation, **kwargs):
            sample = original(device, operation, **kwargs)
            if operation == "capture":
                sample["depth"].fill(0.)
            return sample

        with patch.object(self.bench, "call", side_effect=no_depth):
            job = self.reply("recheck only")
        self.assertEqual(self.result.status, "WAITING_INPUT", self.result.reason)
        self.assertEqual(job["position"], self.original["position"])
        assessment = job["manipulation"][self.path]["latest_assessment"]
        self.assertEqual(assessment["assessment"], "inconclusive")
        self.assertIn("missing_depth", assessment["gaps"])
        self.assertEqual(active_report(self.session(), job), accepted)
        self.assertEqual(accepted["status"], "reported_held")
        self.assertFalse(job["holding_decisions"]["left"]["physical_proof"])
        self.assertNotIn("lift", job["grasp_baselines"]["left"])
        self.assertNotIn("probe_lift", job["facts"])
        self.assertNotIn("geometry", job["facts"])
        # Reconnect with the same report. Do not start a second confirmation
        # workflow or collect another exposure just to repeat the decision.
        frames = self.bench.frames
        repeated = self.reply("confirm holding")
        self.assertEqual(repeated["operator_update"]["decision"], "reported_held")
        self.assertEqual(repeated["holding_report"], accepted)
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(sum(e["kind"] == "holding_report" for e in self.log.events(self.job_id)), 1)

    def test_fresh_pair_promotes_same_operator_report_without_repeating_the_trial(self):
        # Two synchronized samples can complete an operator decision. Three
        # would allow an independent visual decision and miss this branch.
        self.cell.config["feedback_monitor"]["lift_observation_frames"] = 2
        self.pending()
        self.reply("confirm holding")
        report = self.reply("confirm holding")["holding_report"]
        self.assertFalse(report["physical_proof"])
        old_ids = self.original["manipulation"][self.path]["latest_assessment"]["frame_ids"]
        original = self.bench.call

        def paired(device, operation, **kwargs):
            sample = original(device, operation, **kwargs)
            if operation == "capture":
                sample["depth_device_frame_id"] = self.bench.frames
            return sample

        with patch.object(self.bench, "call", side_effect=paired):
            job = self.reply("recheck and continue")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assertEqual(self.bench.frames - self.frames, 2)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        self.assertIsNone(active_report(self.session(), job))
        self.assertNotIn("holding_report", job)
        decision = job["holding_decisions"]["left"]
        proof = self.result.facts["probe_lift"]
        self.assertTrue(decision["physical_proof"])
        self.assertEqual(decision["source"], proof["holding_source"])
        self.assertEqual(proof["holding_source"], "operator")
        self.assertEqual(decision["close_id"], report["close_id"])
        self.assertEqual(decision["action_id"], report["action_id"])
        self.assertEqual(proof["receipt"]["action_id"], report["action_id"])
        self.assertTrue(job["evidence"][proof["observation_id"]]["held"])
        series = proof["measurement"]["grasp_assessment"]
        self.assertTrue(series["visual_support"])
        self.assertEqual(series["contact"], "ambiguous")
        self.assertTrue(set(old_ids).isdisjoint(series["frame_ids"]))
        self.assertEqual(series["review_frame_id"], series["frame_ids"][-1])

    def test_actual_loss_clears_an_existing_operator_report(self):
        self.pending()
        self.reply("confirm holding")
        held = self.reply("confirm holding")
        self.assertIsNotNone(active_report(self.session(), held))
        self.bench.width = self.bench.effort = 0.
        job = self.reply("recheck only")
        self.assertIn("empty_closure", job["grasp_baselines"]["left"]["invalid_gaps"])
        self.assertIsNone(active_report(self.session(), job))
        self.assertNotIn("holding_report", job)
        self.assertFalse(job["holding_decisions"]["left"]["physical_proof"])
        self.assertNotIn("lift", job["grasp_baselines"]["left"])

    def test_subsequent_measured_review_supersedes_a_report(self):
        self.pending()
        self.reply("confirm holding")
        self.reply("confirm holding")
        self.reply("width_tol_m=0.9mm contact_effort_nm=0.2Nm")
        self.reply("confirm settings")
        job = self.reply("recheck and continue")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assertTrue(self.result.facts["probe_lift"]["held"])
        self.assertIsNone(active_report(self.session(), job))
        self.assertNotIn("holding_report", job)

    @staticmethod
    def review(prompt, payload):
        frame = payload["history"]["failure"]["observation"]["frame_id"]
        return dict(probes=[], visual_grasp="held", frame_id=frame, retry_observation=True,
                    observation_steps=[POSE, RELEASE])

    def test_positive_image_review_skips_the_extra_e_retry(self):
        self.pending()
        model = Mock(side_effect=self.review)
        job = self.reply("recheck and continue", ModelPlanner(model))
        model.assert_called_once()
        self.assert_report(job, "model", ["geometry"])
        self.assertEqual(self.bench.frames - self.frames, 6)
        self.assertEqual(job["holding_report"]["frame_id"], job["failure"]["observation"]["frame_id"])
        self.assertFalse(job["failure"]["review"]["retry_observation"])

    def test_recheck_only_with_visual_report_cannot_run_even_the_read_only_tail(self):
        self.pending([POSE])
        job = self.reply("recheck only", ModelPlanner(Mock(side_effect=self.review)))
        self.assert_report(job, "model", [])
        self.assertEqual(self.bench.frames - self.frames, 6)

    def test_no_image_or_unmatched_frame_cannot_supply_a_visual_report(self):
        for allowed, response in ((False, self.review),
                                  (True, lambda *_: dict(probes=[], visual_grasp="held", frame_id="unseen")),
                                  (True, lambda *_: dict(held=True))):
            with self.subTest(upload=allowed, response=response):
                self.bench = self.cell.backend = ThinSample()
                self.pending(upload=allowed)
                job = self.reply("recheck only", ModelPlanner(Mock(side_effect=response)))
                self.assertNotIn("holding_report", job)
                self.assertNotIn("lift", job["grasp_baselines"]["left"])

    def test_nested_confirmation_continues_only_the_remaining_placement(self):
        self.pending(nested=True)
        self.reply("confirm holding")
        self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id, "confirm holding"))
        result = self.session().follow(self.job_id, advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(list(result.actions[:len(self.actions)]), list(self.actions))
        self.assertEqual([op for op, _ in self.bench.writes[len(self.writes):]],
                         ["move_l", "move_l", "set_gripper_width", "move_l"])
        self.assertEqual(sum(".lift." in row["path"] for row in result.actions), 1)
        self.assertEqual(sum(".close." in row["path"] for row in result.actions), 1)
        decisions = [e for e in self.log.events(self.job_id) if e["kind"] == "holding_decision_reused"]
        self.assertEqual(len(decisions), 1)
        self.assertFalse(decisions[0]["physical_proof"])
        self.assertNotIn("left", self.log.load(self.job_id)["holding_decisions"])

    def test_nested_contact_review_never_replays_the_parent(self):
        self.pending(nested=True)
        proposal = self.reply("width_tol_m=0.9mm")
        self.assertEqual(proposal["operator_update"]["decision"], "confirm", self.result.reason)
        reviewed = self.reply("confirm execute once")
        self.assertEqual(reviewed["operator_update"]["decision"], "reviewed", self.result.reason)
        self.assertIn("lift", reviewed["grasp_baselines"]["left"])
        self.assertEqual(reviewed["position"], 0)
        self.assertEqual(self.bench.frames - self.frames, 3)

    def test_nested_saved_recheck_only_uses_local_then_visual_reviewer(self):
        self.pending(nested=True)
        self.reply("width_tol_m=1.1mm")
        untouched = self.reply("recheck only")
        self.assertEqual(untouched["operator_update"]["decision"], "confirm")
        self.reply("confirm settings")
        model = Mock(side_effect=self.review)
        job = self.reply("recheck only", ModelPlanner(model))
        model.assert_called_once()
        self.assert_report(job, "model", [])
        self.assertEqual(self.bench.frames - self.frames, 6)
        self.assertEqual(job["failure"]["observation"]["contact_check"]["width_tol_m"], .0011)
        self.reply("width_tol_m=0.9mm")
        self.reply("confirm settings")
        restored = self.reply("recheck only")
        self.assertEqual(restored["operator_update"]["decision"], "reviewed", self.result.reason)
        self.assertNotIn("failure", restored)
        self.assertNotIn("holding_report", restored)
        self.assertIn("lift", restored["grasp_baselines"]["left"])
        self.assertEqual(restored["position"], 0)
        self.assertEqual(self.bench.frames - self.frames, 9)

    def test_a_new_scene_between_confirmation_replies_is_not_accepted(self):
        self.pending()
        self.reply("confirm holding")
        self.log.submit(self.cell.id, "other", "v1/0", dict(device="rear", operation="move_l"),
                        lambda: dict(state="COMPLETED"))
        stale = self.reply("confirm holding")
        self.assertNotIn("holding_report", stale)
        self.assertEqual(stale["operator_update"]["decision"], "holding_conflict")

    def test_dynamic_read_cannot_trigger_another_contact_check(self):
        self.pending()
        self.reply("confirm holding")
        session = self.session()
        self.assertFalse(independent(session, {}, "get_robot_state"))

        @session.catalog.register("read_extra", context=True)
        def read_extra(ctx):
            return ctx.call("get_gripper_feedback", arm="left")

        model = Mock(return_value=dict(probes=[], steps=[dict(tool="read_extra")]))
        with patch.object(self, "session", return_value=session):
            saved = self.reply("confirm holding", ModelPlanner(model))
        self.assert_report(saved, "operator", [])
        self.assertIn("cannot invoke get_gripper_feedback", saved["holding_report"]["observation_error"])
        self.assertEqual(self.bench.reads, self.reads)

    def test_pre_lift_contact_edit_does_not_reclose_or_override_the_controller(self):
        for tool in ("check_holding", "probe_lift"):
            with self.subTest(tool=tool):
                self.bench = self.cell.backend = ThinSample()
                self.bench.tcp[2, 3] = .4
                args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.010)
                after = dict(args, lift_m=.012) if tool == "probe_lift" else args
                task = dict(goal="Inspect the test sample", budget=dict(calls=160),
                            steps=[dict(tool="probe_grasp", args=args), dict(tool=tool, args=after)],
                            verification=dict(id="grasp", arm="left", target=RED))
                original = self.bench.call

                def narrow(device, operation, **kwargs):
                    if operation == "capture" and self.bench.frames == 2:
                        self.bench.width = .001
                    return original(device, operation, **kwargs)

                with patch.object(self.bench, "call", side_effect=narrow):
                    self.result = self.session().run_task(task)
                self.assertIn("ambiguous_grasp", self.result.reason)
                self.job_id = self.result.job_id
                self.actions = self.log.actions(self.job_id)
                self.writes = list(self.bench.writes)
                self.assertEqual(len(self.actions), 1)
                first = self.reply("width_tol_m=0.9mm contact_effort_nm=0.2Nm")
                self.assertEqual(first["operator_update"]["decision"], "confirm", self.result.reason)
                saved = self.reply("confirm settings")
                state = saved["grasp_baselines"]["left"]
                self.assertEqual(state["width_review"]["close_id"], self.actions[0]["id"])
                self.assertEqual(state["width_tol_m"], .001)
                self.assertEqual(self.cell.config["feedback_monitor"]["width_tol_m"], .001)
                self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id, "execute once"))
                self.result = self.session().follow(self.job_id, advisor=None, wait=False)
                observed = self.log.load(self.job_id)
                self.assertEqual(len(self.bench.writes), 2 if tool == "probe_lift" else 1, self.result.reason)
                self.assertTrue(observed["grasp_baselines"]["left"]["candidate"])
                if tool == "probe_lift":
                    self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
                    self.assertEqual(observed["manipulation"]["v1/1"]["lift_criteria"]["width_tol_m"], .0009)

    def test_nested_continue_after_unsuccessful_child_check_keeps_receipts(self):
        self.pending(nested=True)
        self.reply("recheck only")
        self.reply("width_tol_m=0.9mm")
        self.reply("confirm settings")
        self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id,
                                        "recheck and continue"))
        # Only this synthetic test explicitly allows the remaining placement.
        result = self.session().follow(self.job_id, advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.log.actions(self.job_id)[:len(self.actions)], self.actions)
        self.assertEqual(len([a for a in result.actions if ".lift." in a["path"]]), 1)
        self.assertEqual(len([a for a in result.actions if ".close." in a["path"]]), 1)
        self.assertEqual([op for op, _ in self.bench.writes[len(self.writes):]],
                         ["move_l", "move_l", "set_gripper_width", "move_l"])

    def test_uncertain_depth_can_use_latest_rgb_but_never_an_old_exposure(self):
        self.pending()
        original = self.bench.call

        def no_depth(device, operation, **kwargs):
            sample = original(device, operation, **kwargs)
            if operation == "capture":
                sample["depth"].fill(0.)
            return sample

        with patch.object(self.bench, "call", side_effect=no_depth):
            saved = self.reply("recheck and continue", ModelPlanner(Mock(side_effect=self.review)))
        self.assert_report(saved, "model", ["geometry"])
        assessment = saved["failure"]["observation"]["grasp_assessment"]
        self.assertEqual(assessment["assessment"], "inconclusive")
        self.assertEqual(assessment["review_frame_id"], saved["holding_report"]["frame_id"])
        self.assertIn("missing_depth", assessment["gaps"])

        def stale_capture(device, operation, **kwargs):
            sample = no_depth(device, operation, **kwargs)
            if operation == "capture":
                sample["color_device_frame_id"] = 1
            return sample

        with patch.object(self.bench, "call", side_effect=stale_capture):
            stopped = self.reply("recheck only", ModelPlanner(Mock(side_effect=self.review)))
        self.assertNotIn("holding_report", stopped)
        self.assertNotIn("lift", stopped["grasp_baselines"]["left"])

    def test_report_cannot_reinstate_lost_load_or_a_fault(self):
        self.pending()
        self.bench.width = self.bench.effort = 0.
        job = self.reply("recheck only", ModelPlanner(Mock(side_effect=self.review)))
        self.assertNotIn("holding_report", job)
        self.assertIn("empty_closure", job["grasp_baselines"]["left"]["invalid_gaps"])
        self.reply("confirm holding")
        declined = self.reply("confirm holding")
        self.assertEqual(declined["operator_update"]["decision"], "not_applied")
        self.assertNotIn("holding_report", declined)

    def test_later_holding_tool_resolves_the_same_completed_trial(self):
        self.bench.tcp[2, 3] = .4
        args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.010)
        task = dict(goal="Inspect the sample after the lift", budget=dict(calls=220), steps=[
            dict(tool="probe_grasp", args=args), dict(tool="probe_lift", args=dict(args, lift_m=.012)),
            dict(tool="check_holding", args=dict(arm="left", target=RED))],
            verification=dict(id="grasp", arm="left", target=RED))
        original = self.bench.call

        def later_read(device, operation, **kwargs):
            sample = original(device, operation, **kwargs)
            if operation == "get_gripper_feedback" and len(self.bench.writes) == 2 and self.bench.frames <= 6:
                sample["width_m"] = .0011
            return sample

        with patch.object(self.bench, "call", side_effect=later_read):
            self.result = self.session().run_task(task)
        self.job_id = self.result.job_id
        self.original = self.log.load(self.job_id)
        self.actions, self.writes = self.log.actions(self.job_id), list(self.bench.writes)
        self.assertEqual(self.original["position"], 2, self.result.reason)
        self.assertEqual(pending_path(self.original), "v1/1")
        self.reply("confirm holding")
        self.assert_report(self.reply("confirm holding"), "operator", [])
        self.reply("width_tol_m=0.9mm")
        self.reply("confirm settings")
        job = self.reply("recheck and continue")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assertNotIn("holding_report", job)
        self.assertTrue(self.result.facts["check_holding"]["held"])
