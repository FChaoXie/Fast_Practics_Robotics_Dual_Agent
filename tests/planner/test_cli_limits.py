"""Budget integration tests use SQLite, synthetic feedback and fake model transports."""
from contextlib import closing, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.cli import execute, parser
from harness.review import get_review, process


class CliLimits(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "tasks.db"
        self.task = Path(root.name) / "example.json"
        self.task.write_text(json.dumps(dict(goal="measure", steps=[dict(tool="measure")],
            verification={"id": "measured"}, budget={"requests": 7, "calls": 20, "captures": 3})))
        self.prefix = ["--database", str(self.path), "--library", root.name]
        self.plan = {"outline": ["Use measure to get target depth and check for measurement gaps."],
                     "steps": [{"tool": "measure"}], "estimated_rounds": 1,
                     "verification": {"id": "measured"}}

    def cli(self, *args):
        return execute(parser().parse_args(self.prefix + list(args)))

    def load(self, result):
        with closing(Journal(self.path)) as db:
            return db.load(result.job_id)

    def test_catalog_filters_by_category_before_comparing_profiles(self):
        rows = self.cli("catalog", "--platform", "piper", "--category", "viewpoint")
        self.assertIn("aim_camera", [row["name"] for row in rows])
        self.assertEqual({row["category"] for row in rows}, {"viewpoint"})
        comparison = self.cli("catalog", "--platform", "piper", "--category", "视角计算与主动观察",
                              "--compare-with", "piper_left")
        self.assertTrue(comparison["effects"])
        names = {row["name"] for row in rows}
        for effect in comparison["effects"]:
            self.assertTrue(set(effect["source_tools"]).intersection(names))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("catalog", "--category", "typo")

    def test_reject_negative_non_integer_limits(self):
        for flag in ("--max-model-requests", "--max-tool-calls", "--max-human-requests"):
            for bad in ("-1", "0.1"):
                with self.subTest(flag=flag, bad=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.cli("run", "--goal", "read", flag, bad)

    def test_explicit_zero_overrides_task_preserves_other_limits_no_remote_review(self):
        with patch("harness.cli.JsonModel") as factory:
            result = self.cli("run", "--task", str(self.task), "--max-model-requests", "0",
                              "--max-human-requests", "0", "--once")
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertEqual(self.load(result)["limits"], dict(calls=20, captures=3, human=0, requests=0))
            factory.return_value.assert_not_called()
            factory.assert_called_once_with(allow_transport_retry=False)
            with closing(Journal(self.path)) as db:
                self.assertEqual(get_review(db, result.job_id)["reason"], "model_budget_exhausted")

    def test_cap_covers_repair_and_automatic_review_no_bad_dispatch(self):
        bad = dict(steps=[dict(tool="set_gripper_width", args={"width_m": .01})])
        with patch("harness.cli.JsonModel") as factory:
            model = factory.return_value
            model.side_effect = [bad, {**self.plan, "estimated_rounds": 2}]
            result = self.cli("run", "--goal", "measure", "--max-model-requests", "2",
                              "--max-human-requests", "0", "--once")
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertFalse(result.actions)
            self.assertEqual(model.call_count, 2)
            history = model.call_args.args[1]["history"]
            self.assertEqual(history["budget"]["requests"], {"used": 2, "limit": 2})
            self.assertIn("outline", history["failure"]["error"])
            self.assertEqual(self.load(result)["expected_rounds"], 2)

    def test_review_retry_cannot_exceed_remaining_quota(self):
        with patch("harness.cli.JsonModel") as factory:
            model = factory.return_value
            model.side_effect = [self.plan, TimeoutError, TimeoutError]
            result = self.cli("run", "--goal", "measure", "--max-model-requests", "3", "--max-review-requests", "4", "--once")
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            with closing(Journal(self.path)) as db:
                self.assertEqual(get_review(db, result.job_id)["state"], "RETRY")
                self.assertTrue(process(db, result.job_id, model, force=True))
                self.assertFalse(process(db, result.job_id, model, force=True))
                review = get_review(db, result.job_id)
                self.assertEqual(review["state"], "LOCAL")
                self.assertEqual(sum(a["requests"] for a in review["accounting"]), 2)
                self.assertEqual(model.call_count, 3)

    def test_resume_auto_goal_after_zero_request_limit(self):
        with patch("harness.cli.JsonModel") as factory:
            model = factory.return_value
            model.return_value = self.plan
            state = self.cli("run", "--goal", "measure", "--max-model-requests", "0",
                             "--max-human-requests", "1", "--once")
            self.assertEqual(state.status, "WAITING_INPUT")
            model.assert_not_called()
            self.assertTrue(self.cli("advise", state.job_id, str(state.version),
                                     state.question_id, "/extend")["matched"])
            result = self.cli("resume", state.job_id, "--once")
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            model.assert_called_once()
            job = self.load(result)
            self.assertEqual((job["human"], job["requests"], job["limits"]["requests"]), (1, 1, 1))

    def test_wait_for_reply_reuses_original_prompt_across_pause_without_retry(self):
        waiting = self.cli("run", "--task", str(self.task), "--planner", "local",
                           "--max-tool-calls", "0", "--once")
        original = self.load(waiting)
        self.assertEqual((waiting.status, original["human"]), ("WAITING_INPUT", 1))
        attach = ("resume", waiting.job_id, "--wait-for-reply")
        with patch.object(ToolSession, "_drive") as drive, patch("harness.action_feedback.refresh_pending") as poll:
            with patch("harness.supervision.Supervisor._input", return_value="/pause"), redirect_stderr(io.StringIO()):
                paused = self.cli(*attach)
            self.assertEqual((paused.status, paused.reason), ("PAUSED", "pause"))
            self.assertEqual(self.load(paused)["signal"], "pause")
            again = self.cli(*attach, "--once")
            self.assertEqual(again, waiting)
            self.assertEqual(self.load(again), original)
            drive.assert_not_called()
            poll.assert_not_called()
        self.assertTrue(self.cli("advise", waiting.job_id, str(waiting.version),
                                 waiting.question_id, "/extend")["matched"])
        with self.assertRaisesRegex(ValueError, "pending advice"):
            self.cli(*attach, "--once")
        self.assertEqual(self.load(waiting)["advice"], "/extend")

    def test_wait_for_reply_rejects_unsafe_states_without_consuming_signals(self):
        waiting = self.cli("run", "--task", str(self.task), "--planner", "local",
                           "--max-tool-calls", "0", "--once")
        with closing(Journal(self.path)) as db, Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=db)
            with self.assertRaisesRegex(ValueError, "supervisor"):
                session.resume(waiting.job_id, wait_for_reply=True)
            original = db.load(waiting.job_id)
            def rejected():
                before = db.load(waiting.job_id)
                with self.assertRaises(ValueError):
                    session.follow(waiting.job_id, wait_for_reply=True, advisor=None, wait=False)
                self.assertEqual(db.load(waiting.job_id), before)
                self.assertIsNone(session.active_job_id)
            db.signal(waiting.job_id, "cancel")
            rejected()
            db.signal(waiting.job_id, "pause")
            for question in (None, "mismatched"):
                db.save(dict(original, status="PAUSED", question=question))
                rejected()
            db.signal(waiting.job_id, "")
            db.save(dict(original, pending_advice="earlier reply"))
            rejected()
            db.save(original)
            stop = db.submit(cell.id, "other", "stop", dict(operation="stop_motion"),
                             lambda: dict(state="COMPLETED"))
            rejected()
            db.unlock_motion(cell.id, stop.action_id, "test", "simulated stop")
            db.submit(cell.id, "other", "move", {}, lambda: dict(state="IN_FLIGHT"))
            rejected()
            self.assertFalse(cell.backend.writes)

    def test_dashboard_reattach_rechecks_advice_after_preflight(self):
        waiting = self.cli("run", "--task", str(self.task), "--planner", "local",
                           "--max-tool-calls", "0", "--once")
        with patch("harness.dashboard.Dashboard") as dashboard, patch.object(ToolSession, "_drive") as drive:
            def run(task, job_id, options):
                self.assertTrue(options["wait_for_reply"])
                with closing(Journal(self.path)) as db:
                    self.assertTrue(db.advise(job_id, waiting.version, waiting.question_id, "/retry"))
                return dashboard.call_args.kwargs["session"].follow(job_id, **options)
            dashboard.return_value.__enter__.return_value.run.side_effect = run
            with self.assertRaisesRegex(ValueError, "pending advice"):
                self.cli("resume", waiting.job_id, "--dashboard", "--wait-for-reply", "--once")
            self.assertEqual(self.load(waiting)["advice"], "/retry")
            drive.assert_not_called()

    def test_human_hold_survives_resume_no_hidden_nested_calls(self):
        state = self.cli("run", "--task", str(self.task), "--planner", "local", "--once",
                         "--max-tool-calls", "1", "--max-human-requests", "0")
        self.assertEqual(state.status, "WAITING_INPUT")
        job = self.load(state)
        self.assertTrue(job["human_budget_blocked"])
        self.assertEqual((job["calls"], job["exhausted"]), (1, "calls"))
        self.assertEqual(job.get("human", 0), 0)
        again = self.cli("resume", state.job_id, "--once")
        self.assertEqual(again.question_id, state.question_id)
        def reply(prompt, text):
            return self.cli("advise", prompt.job_id, str(prompt.version), prompt.question_id, text)["matched"]
        self.assertFalse(reply(state, "/retry"))
        self.assertTrue(reply(state, "/extend"))
        original = self.cli("resume", state.job_id, "--once")
        self.assertEqual(original.reason, job["deferred_question"])
        self.assertNotEqual(original.question_id, state.question_id)
        self.assertEqual(self.load(original)["calls"], 1)
        self.assertTrue(reply(original, "/extend"))
        done = self.cli("resume", state.job_id, "--once")
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertEqual(self.load(done)["human"], 1)

    def test_human_limit_caps_callbacks_and_recovers_same_question(self):
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            callback = Mock(return_value=None)
            session = ToolSession(cell, journal=db, on_pause=callback)
            result = session.run(dict(goal="read", steps=[dict(tool="get_joints")],
                                      budget=dict(human=1)), advisor=None, wait=False)
            callback.assert_called_once()
            resumed = session.follow(result.job_id, advisor=None, wait=False)
            self.assertEqual(resumed.question_id, result.question_id)
            callback.assert_called_once()
            def reply(prompt, text):
                self.assertTrue(db.advise(prompt.job_id, prompt.version, prompt.question_id, text))
                return session.follow(prompt.job_id, advisor=None, wait=False)
            held = reply(result, "/verify bad")
            self.assertEqual(held.status, "WAITING_INPUT")
            callback.assert_called_once()
            restored = reply(held, "/extend")
            self.assertIn("/verify", restored.reason)
            self.assertEqual(callback.call_count, 2)
            self.assertEqual(db.load(result.job_id)["human"], 2)
            self.assertFalse(cell.backend.writes)

    def test_interrupted_nested_call_does_not_refund_the_quota(self):
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=db)
            with patch.object(cell.backend, "call", side_effect=KeyboardInterrupt):
                paused = session.run(dict(goal="measure", steps=[dict(tool="measure")],
                                          budget=dict(calls=2)), advisor=None, wait=False)
            self.assertEqual(paused.status, "PAUSED")
            self.assertEqual(db.load(paused.job_id)["calls"], 2)
            resumed = session.follow(paused.job_id, advisor=None, wait=False)
            self.assertEqual(resumed.status, "WAITING_INPUT")
            self.assertEqual(db.load(paused.job_id)["exhausted"], "calls")

    def test_zero_tools_prevents_the_first_registered_call(self):
        state = self.cli("run", "--task", str(self.task), "--planner", "local", "--once",
                         "--max-tool-calls", "0")
        self.assertEqual(state.status, "WAITING_INPUT")
        job = self.load(state)
        self.assertEqual((job.get("calls", 0), job["captures"]), (0, 0))
        self.assertEqual(job["exhausted"], "calls")
