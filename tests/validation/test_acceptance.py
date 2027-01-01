"""Offline final verification and optional human sign-off, without another motion."""
from unittest import TestCase
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.planning import ModelPlanner
from harness.validation import acceptance


class FinalAcceptanceTests(TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.s = ToolSession(self.cell, journal=self.db, experience_mode="off")
        self.task = dict(goal="Open the gripper to 20 mm", steps=[
            dict(tool="set_gripper_width", args=dict(arm="left", width_m=.02)),
            dict(tool="get_gripper_feedback", args=dict(arm="left"))],
            verification=dict(id="equals", value="$get_gripper_feedback.width_m", target=.02))

    def answer(self, result, text):
        self.assertTrue(self.db.advise(result.job_id, result.version, result.question_id, text))
        return self.s.follow(result.job_id, advisor=None, wait=False)

    def test_evidence_suffices_unless_explicitly_overridden(self):
        for goal in ("", "最后的验收不一定必须人工验收", "If insertion cannot proceed, ask for assistance."):
            with self.subTest(goal=goal):
                task = dict(self.task, goal=self.task["goal"] + ". " + goal)
                result = self.s.run(task, wait=False, advisor=None)
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                self.assertFalse(self.db.load(result.job_id).get("human"))
                self.assertEqual(len(result.actions), 1)

    def test_human_request_follows_evidence_and_exact_reply_rechecks_without_motion(self):
        task = dict(self.task, constraints=dict(require_human_acceptance=True))
        result = self.s.run(task, wait=False, advisor=None)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertIn("final_acceptance", self.db.load(result.job_id))
        result = self.answer(result, "continue")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        result = self.answer(result, "I accept the final result.")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(result.actions), 1)
        self.assertEqual(self.db.load(result.job_id)["human"], 1)
        self.assertEqual(sum(e["kind"] == "final_acceptance" for e in self.db.events(result.job_id)), 1)

    def test_combined_gripper_delegation_and_waiver_reuses_review_without_a_second_request(self):
        task = dict(self.task, constraints=dict(require_human_acceptance=True),
                    completion_criteria=["The actual opening is 20 mm."])
        answer = dict(success=True, checks=[dict(criterion=i, satisfied=True, reason="Measured 20 mm.",
                      evidence=["$get_gripper_feedback.width_m"]) for i in range(2)])
        model = Mock(return_value=dict(probes=[], assessment=answer))
        result = self.s.run(task, wait=False, advisor=ModelPlanner(model))
        self.assertTrue(model.call_args.args[1]["history"]["completion"]["require_human_acceptance"])
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertIn("final_acceptance", self.db.load(result.job_id))
        result = self.answer(result, "是否保持或者松开夹爪由R推理的动作决定，最后的验收不一定必须人工验收")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(result.actions), 1)
        self.assertEqual(model.call_count, 1)
        self.assertFalse(acceptance.required(self.db.load(result.job_id)))
        self.assertFalse(any(e["kind"] == "final_acceptance" for e in self.db.events(result.job_id)))

    def test_waiver_or_approval_does_not_accept_invalidated_evidence(self):
        for reply in ("无需人工验收", "确认验收通过"):
            with self.subTest(reply=reply):
                task = dict(self.task, goal="Open the gripper. Require human acceptance.", budget=dict(replans=0))
                result = self.s.run(task, wait=False, advisor=None)
                self.assertEqual(result.status, "WAITING_INPUT", result.reason)
                ToolSession(self.cell, journal=self.db).call_tool("set_gripper_width", arm="left", width_m=.05)
                # Keep the changed external state across the synthetic backend restart.
                with patch.object(self.cell.backend, "restore"):
                    result = self.answer(result, reply)
                self.assertNotEqual(result.status, "SUCCEEDED")
                self.assertNotIn("final_acceptance", self.db.load(result.job_id))
                self.assertEqual(len(result.actions), 1)

    def test_generated_criteria_and_quoted_questions_do_not_create_sign_off(self):
        job = dict(task=self.task, completion_criteria=["Require final human acceptance."])
        self.assertFalse(acceptance.required(job))
        job["human_advice"] = [dict(text="最终必须由人工验收。")]
        self.assertTrue(acceptance.required(job))
        job["human_advice"].append(dict(text="Do not require human acceptance?"))
        self.assertTrue(acceptance.required(job))
        job["human_advice"].append(dict(text="Human approval is optional."))
        self.assertFalse(acceptance.required(job))
