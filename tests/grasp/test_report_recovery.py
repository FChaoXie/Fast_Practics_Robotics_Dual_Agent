"""Exercise operator decisions and the task supervisor together without devices or a network."""
from unittest import TestCase
from unittest.mock import Mock, patch

from harness.planner.planning import ModelPlanner
from harness.grasp.holding_reports import accepted_report, pending_report
from harness.runtime.execution import Invocation, NotDispatched
from harness.runtime.physical_state import accepted
from tests.grasp import test_holding_reports as reports
from tests.grasp import test_visual_grasp_decisions as paired


class ReportRecovery(TestCase):
    setUp = reports.HoldingReportTests.setUp
    session = reports.HoldingReportTests.session
    reply = reports.HoldingReportTests.reply
    pending = reports.HoldingReportTests.pending

    def accepted(self):
        self.pending()
        self.reply("confirm holding")
        return self.reply("confirm holding")

    def test_legacy_confirmation_survives_restart_and_does_not_remeasure_the_lift(self):
        job = self.accepted()
        # Old checkpoint: separate report and per-arm binding, no explicit acceptance flag.
        report, row = job["holding_report"], job["holding_decisions"]["left"]
        for record in (report, row):
            record.pop("accepted")
        report["message"] = "Physical holding evidence remains pending."
        job["operator_update"]["message"] = report["message"]
        job["steps"].append(reports.POSE)
        job["task"]["verification"] = dict(id="present", value="$geometry")
        self.log.save(job)
        saved = self.reply("recheck and continue")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assertEqual(self.bench.frames, self.frames)
        self.assertEqual(self.bench.reads, self.reads)
        self.assertEqual(saved["human"], job["human"])
        self.assertTrue(saved["holding_decisions"]["left"]["accepted"])
        self.assertNotIn("pending", saved["holding_report"]["message"])
        self.assertIsNone(pending_report(self.session(), saved))
        self.assertFalse(saved["facts"]["probe_lift"]["physical_proof"])
        self.assertNotIn("observation_id", saved["facts"]["probe_lift"])
        self.assertNotIn("lift", saved["grasp_baselines"]["left"])
        self.assertEqual(saved["facts"]["probe_lift"]["receipt"]["action_id"], row["action_id"])

    def test_negative_correction_withdraws_report_and_pending_conflict(self):
        self.pending()
        self.reply("confirm holding")
        revoked = self.reply("object lost")
        self.assertEqual(revoked["operator_update"]["decision"], "revoked")
        self.assertIn("operator_reported_not_held", revoked["grasp_baselines"]["left"]["invalid_gaps"])
        self.assertNotIn("holding_report", self.reply("confirm holding"))

    def test_revoke_active_operator_decision_without_replay(self):
        job = self.accepted()
        self.assertIsNotNone(accepted(self.session(), job, "left"))
        saved = self.reply("revoke holding")
        self.assertEqual(saved["holding_decisions"]["left"]["status"], "revoked")
        self.assertIsNone(accepted(self.session(), saved, "left"))
        self.assertNotIn("holding_report", saved)
        self.assertNotIn("holding_report", self.reply("confirm holding"))

    def test_another_closure_cannot_reuse_existing_decision(self):
        job = self.accepted()
        job["task"]["verification"] = dict(id="model")
        self.assertIsNotNone(accepted_report(self.session(), job))
        self.log.submit(self.cell.id, "other", "v1/0", dict(device="left", operation="set_gripper_width"),
                        lambda: dict(state="COMPLETED"))
        self.assertIsNone(accepted_report(self.session(), job))

    def test_recheck_receives_multiple_changed_plans_then_asks_once(self):
        accepted = self.accepted()
        calls = []

        def advice(_, payload):
            history = payload["history"]
            calls.append(history)
            if "recovery_review" in history:
                return dict(probes=[], advice="Inspect two independent readings.", observation_steps=[
                    dict(tool="capture", args=dict(camera="fixed"), **{"as": "frame"}),
                    dict(tool="measure_region", args=dict(frame="$frame", lower=[255, 255, 255]),
                         **{"as": "white"}),
                    dict(tool="set_gripper_width", args=dict(arm="left", width_m=.06)),
                    dict(tool="evaluate_view", args=dict(frame="$white"), **{"as": "dependent"}), reports.POSE])
            if len(calls) == 2:
                return dict(probes=[], steps=[dict(tool="get_end_pose", args=dict(arm="left"), **{"as": "other_pose"})])
            return {"probes": [], "steps": []}

        saved = self.reply("recheck and continue", ModelPlanner(Mock(side_effect=advice)))
        self.assertEqual(len(calls), 3, self.result.reason)
        self.assertEqual(calls[0]["holding_report"]["source"], "operator")
        self.assertIn("observation_tools", calls[0])
        context = calls[1]["observation_recovery"]
        self.assertIn("geometry", context["available"])
        self.assertTrue(calls[1]["images"])
        self.assertTrue(any("missing_dependency" in f["error"] for f in context["failures"]))
        self.assertIn("other_pose", saved["holding_report"]["observations"])
        self.assertIn("target_not_found", saved["holding_report"]["observation_gaps"])
        self.assertNotIn("other_pose", saved["facts"])
        self.assertFalse(saved["holding_decisions"]["left"]["physical_proof"])
        self.assertEqual(saved["human"], accepted["human"] + 1)
        self.assertEqual(saved["position"], accepted["position"])
        events = self.log.events(self.job_id)
        self.assertEqual(sum(e["kind"] == "human_request" for e in events), saved["human"])
        self.assertEqual(sum(e["kind"] == "operator_response" for e in events), 2)
        self.assertEqual(sum(e["kind"] == "holding_report" for e in events), 1)
        self.assertEqual(sum(e["kind"] == "independent_observation_blocked" for e in events), 1)
        self.assertEqual([e["strategy"] for e in events if e["kind"] == "recovery"][-1], "human")
        self.assertEqual(self.result.status, "WAITING_INPUT")
        same = self.session().follow(self.job_id, advisor=None, wait_for_reply=True, wait=False)
        self.assertEqual(same.question_id, self.result.question_id)
        self.assertEqual(self.log.load(self.job_id)["human"], saved["human"])

    def test_operator_guidance_cannot_let_r_replace_the_interrupted_motion(self):
        accepted = self.accepted()
        model = Mock(return_value=dict(probes=[], steps=[reports.RELEASE, reports.POSE]))
        message = "Retain the current grasp and inspect the geometry."
        saved = self.reply(message, ModelPlanner(model))
        history = model.call_args.args[1]["history"]
        self.assertEqual(history["operator_instruction"], message)
        self.assertTrue(history["read_only"])
        self.assertEqual(saved["steps"], accepted["steps"])
        self.assertEqual(saved["failure"], accepted["failure"])
        self.assertIn("geometry", saved["holding_report"]["observations"])
        self.assertNotIn("geometry", saved["facts"])

    def test_budget_is_not_a_new_operator_question(self):
        before = self.accepted()
        before["limits"].update(calls=before["calls"] + 1, human=before["human"])
        self.log.save(before)
        model = Mock(return_value=dict(probes=[], steps=[reports.POSE, dict(tool="get_end_pose", args=dict(arm="left"))]))
        saved = self.reply("Inspect geometry from both views.", ModelPlanner(model))
        self.assertEqual(saved["exhausted"], "calls")
        self.assertNotIn("human_budget_blocked", saved)
        self.assertIn("calls budget exhausted", self.result.reason)
        self.assertEqual(saved["human"], before["human"])


class ConflictingReport(TestCase):
    setUp = paired.VisualGraspDecisions.setUp
    session = paired.VisualGraspDecisions.session
    task = paired.VisualGraspDecisions.task

    def alignment_task(self, *, closure_only=False):
        self.bench.shifted = not closure_only
        self.bench.narrow_on_close = closure_only
        task = self.task()
        task.update(constraints=dict(allow_image_upload=True),
                    verification=dict(id="aligned", arm="left", target=self.args["target"]))
        task["steps"].append(dict(tool="align_objects", args=dict(self.args, destination=[0., 0., .412])))
        return self.session().run_task(task)

    def respond(self, result, text, model=None):
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, text))
        with patch.object(self.log, "submit", side_effect=AssertionError("unexpected dispatch")) as submit:
            follow = self.session().follow(result.job_id, advisor=ModelPlanner(model) if model else None, wait=False)
            submit.assert_not_called()
        self.assertEqual(follow.actions, result.actions)
        return follow

    def test_operator_resolves_conflict_and_aligns_from_fresh_geometry_only(self):
        result = self.alignment_task()
        frames = self.bench.frames
        result = self.respond(result, "confirm holding")
        result = self.respond(result, "confirm holding")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        # One new exposure for alignment, none for the accepted lift.
        self.assertEqual(self.bench.frames, frames + 1)
        self.assertTrue(result.facts["align_objects"]["aligned"])
        job = self.log.load(result.job_id)
        self.assertFalse(job["holding_decisions"]["left"]["physical_proof"])
        self.assertEqual(job["manipulation"]["v1/1"]["latest_assessment"]["assessment"], "contradicted")
        self.assertNotIn("lift", job["grasp_baselines"]["left"])
        session = self.session()
        with self.assertRaises(NotDispatched):
            Invocation(session, job, "v7/6").invoke("set_width", dict(arm="left", width_m=.06))
        self.bench.width = self.bench.effort = 0.
        Invocation(session, job, "v7/7").invoke("get_gripper_feedback", dict(arm="left"))
        self.assertIsNone(accepted_report(session, job))
        self.assertFalse(job["holding_decisions"]["left"]["accepted"])

    def test_decision_on_a_close_never_invents_or_sends_a_lift(self):
        result = self.alignment_task(closure_only=True)
        result = self.respond(result, "confirm holding")
        result = self.respond(result, "confirm holding")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(result.actions), 1)
        self.assertFalse(result.facts["probe_lift"]["lift_performed"])
        self.assertNotIn("receipt", result.facts["probe_lift"])
        self.assertEqual(result.facts["probe_lift"]["close_receipt"]["action_id"], result.actions[0]["id"])

    def test_r_resolves_current_frame_conflict_without_a_new_grasp_or_lift(self):
        # PiPER's fixed camera has a named support that is not a robot arm.
        self.cell.inventory.devices["fixed"]["mounted_on"] = "fixed_stand"
        result = self.alignment_task()
        model = Mock(side_effect=reports.HoldingReportTests.review)
        result = self.respond(result, "recheck and continue", model)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        model.assert_called_once()
        row = self.log.load(result.job_id)["holding_decisions"]["left"]
        self.assertEqual(row["source"], "model")
        self.assertEqual(row["frame_id"], model.call_args.args[1]["history"]["failure"]["observation"]["frame_id"])
        self.assertFalse(row["physical_proof"])

    def test_observer_wrist_cannot_supply_a_model_holding_verdict(self):
        self.cell.inventory.devices["fixed"]["mounted_on"] = "rear"
        result = self.alignment_task()
        self.assertIn("object_did_not_follow", result.reason)
        result = self.respond(result, "recheck and continue", Mock(side_effect=reports.HoldingReportTests.review))
        self.assertNotIn("holding_report", self.log.load(result.job_id))
        self.assertNotIn("align_objects", result.facts)

    def test_initial_alignment_keyframe_is_never_replaced_by_supplied_coordinates(self):
        result = self.alignment_task()
        for _ in range(2):
            result = self.respond(result, "confirm holding")
        job, session = self.log.load(result.job_id), self.session()
        frame = Invocation(session, job, "v5/0").invoke("capture_keyframe", dict(arm="left", camera="fixed", save=False))
        frames = self.bench.frames
        args = dict(self.args, destination=[0., 0., .412], frame=frame)
        aligned = Invocation(session, job, "v5/1").invoke("probe_alignment", args)
        self.assertTrue(aligned["aligned"])
        self.assertEqual(self.bench.frames, frames)
        rejected = Invocation(session, job, "v5/2").invoke("probe_alignment", dict(args, frame=dict(frame)))
        self.assertEqual(rejected["gaps"], ["stale_frame"])
        self.assertEqual(self.bench.frames, frames)
        # The historical pair is replayed from the receipt on re-entry. The
        # supplied keyframe must not be used for post-motion measurement.
        self.bench.shifted = False
        moved = dict(args, destination=[.022, 0., .412])
        writes = len(self.bench.writes)
        for i in range(2):
            result = Invocation(session, job, "v5/3").invoke("probe_alignment", moved)
            self.assertTrue(result["aligned"])
            self.assertEqual(len(self.bench.writes), writes + 1)
            self.assertEqual(self.bench.frames, frames + 1 + i)
            self.assertNotEqual(result["frame_id"], frame["frame_id"])

    def test_r_wrong_action_cannot_override_an_ambiguous_measurement(self):
        result = self.alignment_task()
        def wrong(prompt, payload):
            return dict(reports.HoldingReportTests.review(prompt, payload), action_id="different", retry_observation=False)
        result = self.respond(result, "recheck and continue", Mock(side_effect=wrong))
        self.assertNotIn("holding_report", self.log.load(result.job_id))
        self.assertNotIn("align_objects", result.facts)

    def test_second_confirmation_rechecks_existing_receipt_and_auto_recovers(self):
        self.bench.shifted = True
        result = self.session().run_task(self.task())
        before = self.log.load(result.job_id)
        self.assertIn("object_did_not_follow", result.reason)
        # A corrected observation of the same simulated object now agrees with the lift.
        self.bench.point[0] -= .008
        with patch.object(self.log, "submit", side_effect=AssertionError("unexpected dispatch")) as submit:
            for _ in range(2):
                self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, "confirm holding"))
                result = self.session().follow(result.job_id, advisor=None, wait=False)
            submit.assert_not_called()
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertTrue(result.facts["probe_lift"]["held"])
        self.assertEqual(self.log.load(result.job_id)["human"], before["human"])
        self.assertEqual(len(result.actions), 2)
