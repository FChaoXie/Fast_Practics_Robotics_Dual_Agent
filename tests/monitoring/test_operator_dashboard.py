"""Offline dashboard protocol for operator instructions and execution feedback."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from harness import Journal
from harness.monitoring.dashboard import Dashboard, WEB


class OperatorDashboardTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Journal(Path(tmp.name) / "task.sqlite3")
        self.addCleanup(self.log.close)
        cell = SimpleNamespace(id="bench", config={"devices": [], "platform": "sim"})
        self.ui = Dashboard(self.log, cell, 0, session=SimpleNamespace(active_job_id="task"))
        self.job = dict(id="task", version=4, cell=cell.id, status="WAITING_INPUT", question="q4",
                        task={"goal": "Check the grasp"}, reason="How should the task proceed?",
                        steps=[{"tool": "probe_lift"}], position=0)
        self.log.create(self.job)

    def test_command_result_is_separate_from_the_question_and_filtered(self):
        self.assertNotIn("operator_update", self.ui.snapshot()["task"])
        result = dict(path="v4/0", tool="probe_lift", message="Updated the grasp location tolerance.",
                      requested_m=.004, effective_m=.004, camera="fixed", decision="updated")
        self.log.save(dict(self.job, operator_update=dict(result, api_key="private", rgb=["private"])))
        self.log.event("task", "operator_command", **result)
        task = self.ui.snapshot()["task"]
        self.assertEqual(task["reason"], self.job["reason"])
        self.assertEqual(task["operator_update"], result)
        self.assertEqual(task["events"][0]["kind"], "operator_command")
        self.assertEqual(task["events"][0]["message"], result["message"])

    def test_commands_follow_the_versioned_reply_path_without_dispatch(self):
        for command in ("execute", "execute once", "recheck only", "recheck and continue",
                        "tolerance=5mm", "width_tol_m=1mm contact_effort_nm=0.2Nm",
                        "confirm holding", "confirm settings", "confirm execute once",
                        "discard changes", "执行一次", "确认修改", "确认执行一次"):
            with self.subTest(command=command):
                current = self.log.load("task")
                self.log.save(dict(self.job, checkpoint_version=current["checkpoint_version"]))
                reply = dict(action="advise", text=command, job="task", version=4, question="q4")
                with self.assertRaises(ValueError):
                    self.ui.control(dict(reply, question="old"))
                self.ui.control(reply)
                with self.assertRaises(ValueError):
                    self.ui.control(reply)
                self.assertEqual(self.log.load("task")["advice"], command)
                self.assertTrue(self.ui.snapshot()["task"]["advice_pending"])
                self.assertFalse(self.log.actions("task"))

    def test_proposal_keeps_selected_tool_and_question_binding(self):
        proposal = dict(tool="probe_lift", selected="check_arm_status", decision="confirm",
                        version=4, reply_to="q4", message="Use check_arm_status?")
        self.log.save(dict(self.job, operator_update=proposal, reason=proposal["message"]))
        task = self.ui.snapshot()["task"]
        self.assertEqual(task["steps"][task["position"]]["name"], "probe_lift")
        self.assertEqual(task["operator_update"], proposal)
        self.assertEqual(task["question"], proposal["reply_to"])
        self.assertEqual(task["version"], proposal["version"])

    def test_standalone_check_offer_is_bound_to_one_question(self):
        self.assertNotIn("skip_offer", self.ui.snapshot()["task"])
        offer = dict(check="verify_grasp", next_tool="probe_lift", question="q4", version=4)
        steps = [{"tool": offer["check"]}, {"tool": offer["next_tool"]}]
        self.log.save(dict(self.job, steps=steps, skip_offer=dict(offer, token="private")))
        self.assertEqual(self.ui.snapshot()["task"]["skip_offer"], offer)
        reply = dict(action="advise", text="confirm skip verify_grasp", job="task", version=4, question="q4")
        for stale in (dict(reply, version=3), dict(reply, question="old")):
            with self.assertRaises(ValueError):
                self.ui.control(stale)
        self.ui.control(reply)
        self.assertEqual(self.log.load("task")["advice"], reply["text"])
        self.assertFalse(self.log.actions("task"))

    def test_lift_recovery_label_uses_only_the_current_completed_action(self):
        self.assertFalse(self.ui.snapshot()["task"]["completed_lift"])
        intent = dict(device="rear", operation="move_l")
        for path in ("v4/00.lift.1", "v4/0.lift.1"):
            self.log.submit("bench", "task", path, intent, lambda: {"state": "COMPLETED"})
            self.assertEqual(self.ui.snapshot()["task"]["completed_lift"], path == "v4/0.lift.1")

    def completed_trial(self, *, nested=False):
        path = "v4/0.pick.1" if nested else "v4/0"
        step = dict(tool="transfer" if nested else "probe_lift")
        receipt = self.log.submit("bench", "task", path + ".lift.1", dict(device="rear", operation="move_l"),
                                  lambda: {"state": "COMPLETED"})
        lift = dict(state=receipt.state, action_id=receipt.action_id)
        stage = dict(lift=lift, before_lift=dict(arm="rear"),
                     lift_criteria=dict(close_id="close", co_motion_tolerance_m=.003, rise_tolerance_m=.004))
        self.job.update(steps=[step], manipulation={path: stage},
                        grasp_baselines=dict(rear=dict(action_id="close", width_tol_m=.001)),
                        failure=dict(step=step, observation=dict(receipt=lift), error="ambiguous_grasp"))
        return stage, receipt.action_id

    def test_current_review_includes_adaptive_load_and_station_policy(self):
        stage, action_id = self.completed_trial()
        self.log.save(self.job)
        task = self.ui.snapshot()["task"]
        self.assertTrue(task["direct_lift"])
        self.assertEqual(task["lift_review"]["width_tol_m"], dict(original_m=.001, effective_m=.001))
        self.assertEqual(task["lift_review"]["contact_effort_nm"], dict(original_nm=None, effective_nm=None))
        self.ui.cell.config["feedback_monitor"] = dict(contact_effort_nm=.23)
        self.job["task"]["feedback_monitor"] = dict(contact_effort_nm=.13)
        stage["review_criteria"] = dict(action_id=action_id, width_tol_m=.002)
        self.log.save(self.job)
        limits = self.ui.snapshot()["task"]["lift_review"]
        self.assertEqual(limits["contact_effort_nm"], dict(original_nm=None, effective_nm=.23))
        self.assertEqual(limits["width_tol_m"], dict(original_m=.001, effective_m=.002))
        stage["review_criteria"]["contact_effort_nm"] = .1
        self.log.save(self.job)
        self.assertNotIn("lift_review", self.ui.snapshot()["task"])

    def test_nested_review_shows_only_bound_assessment_and_report(self):
        stage, action_id = self.completed_trial(nested=True)
        stage["review_criteria"] = dict(action_id=action_id, contact_effort_nm=.22)
        assessment = dict(visual_support=True, contact="ambiguous", assessment="visual_only")
        stage["latest_assessment"] = dict(assessment, action_id=action_id, frame_ids=["private"])
        for source in ("operator", "model"):
            report = dict(source=source, action_id=action_id, status="reported_held", message="Report recorded.")
            self.job["holding_report"] = dict(report, observations=dict(other="private"))
            self.log.save(self.job)
            task = self.ui.snapshot()["task"]
            self.assertTrue(task["completed_lift"])
            self.assertFalse(task["direct_lift"])
            self.assertEqual(task["lift_path"], "v4/0.pick.1")
            self.assertEqual(task["lift_action_id"], action_id)
            self.assertEqual(task["lift_review"]["contact_effort_nm"]["effective_nm"], .22)
            self.assertEqual(task["holding_report"], report)
            self.assertEqual(task["latest_assessment"], assessment)
        self.job["holding_report"]["action_id"] = "old"
        stage["latest_assessment"]["action_id"] = "old"
        self.log.save(self.job)
        task = self.ui.snapshot()["task"]
        self.assertNotIn("holding_report", task)
        self.assertNotIn("latest_assessment", task)
        self.job["steps"] = [dict(tool="another_step")]
        self.log.save(self.job)
        self.assertNotIn("lift_review", self.ui.snapshot()["task"])

    def test_instructions_leave_the_question_available_for_copy(self):
        html = (WEB / "index.html").read_text()
        self.assertIn('<p id="question"></p>', html)
        self.assertIn('id="operatorMessage"', html)
        self.assertIn('id="omitCheck" hidden', html)
        self.assertIn('id="confirmHolding" hidden>Report holding</button>', html)
        self.assertIn("<code>width_tol_m</code>", html)
        self.assertIn("<code>contact_effort_nm</code>", html)
        self.assertIn('data-reply="execute">Execute &amp; continue', html)
        self.assertIn("Recheck & continue", (WEB / "app.js").read_text())
        self.assertIn('aria-describedby="commandHint"', html)
        self.assertIn("<code>tolerance=5mm</code>", html)
        for command, label in (("execute once", "Execute once"), ("confirm settings", "Save only"),
                               ("confirm execute once", "Apply &amp; run once"), ("discard changes", "Discard")):
            self.assertIn(f'data-reply="{command}">{label}</button>', html)
