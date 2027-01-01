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
        self.plan = {"probes": [], "outline": ["Use measure to get target depth and check for measurement gaps."],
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
        bad = dict(probes=[dict(step_ref="close")], steps=[dict(step_id="close", tool="set_gripper_width", args={"width_m": .01})])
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

    def test_review_reservation_is_inside_the_global_ceiling(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["run", "--goal", "measure", "--max-review-requests", "2"])
        with patch("harness.cli.JsonModel") as factory:
            model = factory.return_value
            model.return_value = self.plan
            result = self.cli("run", "--goal", "measure", "--max-model-requests", "3",
                              "--max-review-requests", "1", "--once")
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            with closing(Journal(self.path)) as db:
                self.assertEqual(db.load(result.job_id)["limits"]["requests"], 2)
                self.assertFalse(process(db, result.job_id, model, force=True))
                self.assertEqual(get_review(db, result.job_id)["critic_requests"], 0)
                model.assert_called_once()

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
            self.assertEqual((job.get("human", 0), job["requests"], job["limits"]["requests"]), (0, 1, 1))

    def test_wait_for_reply_reuses_original_prompt_across_pause_without_retry(self):
        waiting = self.cli("run", "--task", str(self.task), "--planner", "local",
                           "--max-tool-calls", "0", "--once")
        original = self.load(waiting)
        self.assertEqual((waiting.status, original.get("human", 0)), ("WAITING_INPUT", 0))
        attach = ("resume", waiting.job_id, "--wait-for-reply")
        with patch.object(ToolSession, "_drive") as drive, patch("harness.action_feedback.refresh_pending") as poll:
            with patch("harness.supervision.Supervisor._input", return_value="/pause"), redirect_stderr(io.StringIO()):
                paused = self.cli(*attach)
            self.assertEqual((paused.status, paused.reason), ("PAUSED", "pause"))
            self.assertEqual(self.load(paused)["signal"], "pause")
            again = self.cli(*attach, "--once")
            self.assertEqual(again, waiting)
            attached = self.load(again)
            self.assertGreater(attached["checkpoint_version"], original["checkpoint_version"])
            self.assertEqual(attached, dict(original, checkpoint_version=attached["checkpoint_version"]))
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
                db.save(dict(original, checkpoint_version=db.load(waiting.job_id)["checkpoint_version"], status="PAUSED", question=question))
                rejected()
            db.signal(waiting.job_id, "")
            db.save(dict(original, checkpoint_version=db.load(waiting.job_id)["checkpoint_version"], pending_advice="earlier reply", budget_wait=False))
            rejected()
            db.save(dict(original, checkpoint_version=db.load(waiting.job_id)["checkpoint_version"]))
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

    def test_one_atomic_extension_for_tool_and_human_quota(self):
        state = self.cli("run", "--task", str(self.task), "--planner", "local", "--once",
                         "--max-tool-calls", "1", "--max-human-requests", "0")
        job = self.load(state)
        self.assertEqual(state.status, "WAITING_INPUT")
        self.assertTrue(job["budget_wait"])
        self.assertEqual((job["calls"], job["exhausted"]), (1, "calls"))
        self.assertEqual(job.get("human", 0), 0)
        again = self.cli("resume", state.job_id, "--once")
        self.assertEqual(again.question_id, state.question_id)
        def reply(*text):
            return self.cli("advise", state.job_id, str(state.version), state.question_id, *text)["matched"]
        self.assertTrue(reply("/extend"))
        status = self.load(state)
        self.assertIn("Limits unchanged", status["budget_notice"])
        self.assertEqual(status["limits"], job["limits"])
        self.assertEqual(status["question"], state.question_id)
        self.assertTrue(reply("/extend", "calls=20", "human=2"))
        self.assertTrue(reply("/extend human=2 calls=20"))
        approved = self.load(state)
        self.assertEqual((approved["limits"]["calls"], approved["limits"]["human"]), (21, 2))
        self.assertEqual(approved.get("human_advice", []), [])
        done = self.cli("resume", state.job_id, "--once")
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertEqual(self.load(done).get("human", 0), 0)
        with closing(Journal(self.path)) as db:
            events = db.events(state.job_id)
            self.assertEqual(sum(e["kind"] == "extend" for e in events), 1)
            self.assertFalse(any(e["kind"] == "human_request" for e in events))

    def test_partial_round_extension_cannot_dispatch_over_the_paid_ceiling(self):
        with patch("harness.cli.JsonModel") as factory:
            model = factory.return_value
            model.return_value = self.plan
            state = self.cli("run", "--goal", "measure", "--max-rounds", "0",
                             "--max-model-requests", "0", "--max-human-requests", "0", "--once")
            self.assertEqual(state.status, "WAITING_INPUT")
            self.assertIn("rounds", state.reason)
            self.assertIn("requests", state.reason)
            def reply(*text):
                return self.cli("advise", state.job_id, str(state.version), state.question_id, *text)["matched"]
            self.assertTrue(reply("/extend", "rounds=1"))
            again = self.cli("resume", state.job_id, "--once")
            self.assertEqual((again.status, again.question_id), ("WAITING_INPUT", state.question_id))
            held = self.load(again)
            self.assertEqual(held["limits"]["rounds"], 1)
            self.assertEqual(held["limits"]["requests"], 0)
            self.assertEqual(held.get("human", 0), 0)
            self.assertNotIn("advice", held)
            model.assert_not_called()
            self.assertTrue(reply("/extend", "1"))
            done = self.cli("resume", state.job_id, "--once")
            self.assertEqual(done.status, "SUCCEEDED", done.reason)
            self.assertEqual(model.call_count, 1)
            ctx = model.call_args.args[1]
            self.assertEqual(ctx["task"]["budget"]["requests"], 1)
            self.assertEqual(ctx["history"]["budget"]["rounds"], {"used": 1, "limit": 1})
            self.assertEqual(ctx["history"]["progress"]["effective_main_remaining"], 0)

    def test_direct_resume_keeps_unanswered_budget_questions_with_or_without_a_marker(self):
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=db)
            waiting = session.run_task(dict(goal="Measure", budget=dict(calls=0), steps=[dict(tool="measure")]))
            self.assertEqual(waiting.status, "WAITING_INPUT")
            job = db.load(waiting.job_id)
            self.assertTrue(job["budget_wait"])
            with patch.object(ToolSession, "_drive") as drive:
                self.assertEqual(session.resume(waiting.job_id), waiting)
                job.pop("budget_wait")
                job.pop("exhausted")
                db.save(job)
                self.assertEqual(session.resume(waiting.job_id), waiting)
                self.assertEqual(session.follow(waiting.job_id, advisor=None, wait=False), waiting)
                self.assertEqual(job, db.load(waiting.job_id))
                drive.assert_not_called()

    def test_extension_preserves_an_unanswered_question_with_a_stale_tool_marker(self):
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=db)
            job = session._create(dict(goal="select", budget=dict(requests=0, human=0, calls=0)))
            job.update(status="WAITING_INPUT", exhausted="calls", question="original-q",
                       human_budget_blocked=True, deferred_question="Which part?",
                       clarification="Which part?", reason="Human quota exhausted.")
            db.save(job)
            self.assertTrue(db.advise(job["id"], job["version"], job["question"], "/extend calls=10"))
            self.assertNotIn("advice", db.load(job["id"]))
            self.assertTrue(db.advise(job["id"], job["version"], job["question"], "/extend human=1"))
            with patch.object(ToolSession, "_drive") as drive:
                waiting = session.follow(job["id"], advisor=None, wait=False)
                drive.assert_not_called()
            self.assertEqual(waiting.status, "WAITING_INPUT")
            self.assertEqual(waiting.reason, "Which part?")
            self.assertEqual(db.load(job["id"])["human"], 1)
            self.assertFalse(cell.backend.writes)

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
