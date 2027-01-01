"""All models, fixtures and task ledgers in this file are synthetic."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, critic, read_cell
from harness.cli import execute, parser
from harness.planner.planning import JsonModel
from harness.review import complete, get_review, process, activate_candidate
from harness.analysis.review_candidates import validate


class AutomaticReview(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.path = Path(self.root.name) / "test.sqlite3"
        self.log = Journal(self.path)
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.s = ToolSession(self.cell, journal=self.log, library=self.root.name)

    def job(self, status="SUCCEEDED"):
        job = self.s._create({"goal": "test task", "verification": {"id": "measured"},
                              "budget": {"review_requests": 1}})
        job.update(status=status, reason="done", requests=1, calls=2, version=1)
        self.log.event(job["id"], "reasoning_request", round=1)
        self.log.event(job["id"], "tool", name="measure", version="1",
                       args={"camera": "fixed", "api_key": "DO_NOT_SEND", "rgb": "PIXELS"},
                       output={"camera": "fixed", "gaps": ["missing_depth"]})
        self.log.event(job["id"], "failure", error="missing_depth", step={"tool": "measure"})
        self.log.event(job["id"], "recovery", reason="missing_depth", strategy="model_revision")
        self.log.event(job["id"], "verification", gaps=[])
        return job

    def test_after_terminal_commit_only_and_separate_accounting(self):
        job = self.job()
        jid = job["id"]

        def remote(prompt, context):
            self.assertEqual(context["mode"], "review")
            self.assertLessEqual(len(json.dumps(context).encode()), 4096)
            self.assertNotIn("timeline", context)
            self.assertIn("first_seq", context["frequent"][0])
            self.assertNotIn("PIXELS", json.dumps(context))
            self.assertNotIn("DO_NOT_SEND", json.dumps(context))
            with closing(Journal(self.path)) as other:
                self.assertEqual(other.load(jid)["status"], "SUCCEEDED")
                self.assertEqual(other.events(jid)[-1]["kind"], "result")
                self.assertEqual(get_review(other, jid)["state"], "RUNNING")
                # A second consumer cannot take over an active lease.
                self.assertFalse(process(other, jid, remote, force=True))
            return {"probes": [], "advice": ["try a different view"], "evidence": [context["frequent"][0]["first_seq"]]}

        remote.usage = {"total_tokens": 53}
        complete(self.s, job, remote)
        complete(self.s, job, remote)
        r = get_review(self.log, jid)
        self.assertEqual(r["state"], "DONE", r)
        self.assertEqual(r["model"]["advice"], ["try a different view"])
        self.assertEqual(r["accounting"][0]["usage"]["total_tokens"], 53)
        self.assertEqual(r["local"]["metrics"]["reasoning_requests"], 1)
        self.assertEqual(len(r["accounting"]), 1)
        self.assertEqual(self.log.load(jid)["requests"], 1)
        self.assertEqual(sum(e["kind"] == "result" for e in self.log.events(jid)), 1)
        self.assertFalse(process(self.log, jid, remote, force=True))
        self.assertFalse(self.cell.backend.writes)

    def test_task_to_automatic_review_and_release_cli(self):
        model = Mock(return_value={"probes": [], "advice": ["reuse observation"]})
        self.s.review_model = model
        self.s.call_tool("measure", camera="fixed")
        model.assert_not_called()
        result = self.s.run_task({"goal": "measure depth", "budget": {"requests": 0},
                                  "steps": [{"tool": "measure", "args": {
                                      "camera": "fixed", "selector": {"lower": [150, 0, 0],
                                                                       "upper": [255, 100, 100]}}}],
                                  "verification": {"id": "measured"}})
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertNotIn("requests", self.log.load(result.job_id))
        model.assert_not_called()
        args = ["--database", str(self.path), "--library", self.root.name]
        report = execute(parser().parse_args(args + ["critic", result.job_id]))
        self.assertEqual(report["automatic"]["critic_requests"], 0)
        with patch("harness.cli.JsonModel") as redundant:
            again = execute(parser().parse_args(args + ["critic", result.job_id, "--model"]))
            self.assertEqual(again["model_status"], "model_budget_exhausted")
            redundant.assert_not_called()
        candidate = report["automatic"]["candidates"][0]
        old = dict(critic._inspection(), version="0.9.0")
        critic.release(self.s.library, old)
        execute(parser().parse_args(args + ["activate-candidate", candidate["id"]]))
        status = get_review(self.log, result.job_id, self.s.library)["candidates"][0]["deployment"]
        self.assertEqual(status["state"], "ACTIVE")
        self.assertEqual(status["rollback_version"], "0.9.0")
        execute(parser().parse_args(args + ["revert", old["name"]]))
        state = get_review(self.log, result.job_id, self.s.library)["candidates"][0]["deployment"]["state"]
        self.assertEqual(state, "ROLLED_BACK")
        self.assertEqual(critic.load(self.s.library), [old])
        self.assertNotIn(old["name"], self.s.catalog.specs)

    def test_offline_deduplication_replay_and_explicit_publication(self):
        candidates = []
        with patch("harness.review.subprocess.Popen") as launcher:
            for status in ("SUCCEEDED", "CANCELLED"):
                job = self.job(status)
                complete(self.s, job)
                r = get_review(self.log, job["id"])
                self.assertEqual(r["state"], "LOCAL")
                self.assertEqual(r["accounting"][0]["requests"], 0)
                candidates.append(r["candidates"][0])
                self.assertFalse(process(self.log, job["id"], Mock(), force=True))
                self.assertEqual(self.log.load(job["id"])["status"], status)
            launcher.assert_not_called()
        self.assertEqual(candidates[0]["id"], candidates[1]["id"])
        self.assertEqual(candidates[0]["state"], "VALIDATED")
        self.assertEqual(candidates[0]["independent_cases"], 3)
        self.assertTrue(all(t["passed"] for t in candidates[0]["checks"]))
        self.assertEqual(self.log.db.execute("SELECT COUNT(*) FROM review_candidates").fetchone()[0], 1)
        self.assertFalse(critic.load(self.s.library))
        activate_candidate(self.log, self.s.library, candidates[0]["id"])
        self.assertEqual(critic.load(self.s.library), [critic._inspection()])
        self.assertNotIn("inspect_color_depth", self.s.catalog.specs)

    def test_clean_tasks_leave_reserved_slot_unused(self):
        job = self.s._create(dict(goal="Inspect", budget=dict(requests=100, review_requests=1)))
        self.assertEqual(job["limits"]["requests"], 99)
        job.update(status="SUCCEEDED", reason="done", requests=99)
        model = Mock()
        complete(self.s, job, model)
        model.assert_not_called()
        self.assertEqual(get_review(self.log, job["id"])["reason"], "no_unresolved_cost_or_conflict")

    def test_model_error_cannot_be_retried_by_manual_cli(self):
        job = self.job()
        jid = job["id"]
        model = Mock(side_effect=TimeoutError("DO_NOT_PERSIST"))
        complete(self.s, job, model)
        original = self.log.load(jid)
        report = get_review(self.log, jid)
        self.assertEqual(report["state"], "LOCAL")
        self.assertEqual(report["accounting"][0]["outcome"], "delivery_unknown")
        self.assertNotIn("DO_NOT_PERSIST", json.dumps(report))
        self.assertFalse(process(self.log, jid, model, force=True))
        with patch("harness.cli.JsonModel") as factory:
            execute(parser().parse_args(["--database", str(self.path), "--library", self.root.name,
                                         "critic", jid, "--model"]))
            factory.assert_not_called()
        self.assertEqual(get_review(self.log, jid)["critic_requests"], 1)
        self.assertEqual(original, self.log.load(jid))
        self.assertEqual(self.log.events(jid)[-1]["kind"], "result")

    def test_default_review_timeout_cannot_send_a_second_request(self):
        job = self.job()
        model = Mock(side_effect=TimeoutError("unknown delivery"))
        complete(self.s, job, model)
        self.assertFalse(process(self.log, job["id"], model, force=True))
        self.assertEqual(model.call_count, 1)
        result = get_review(self.log, job["id"])
        self.assertEqual(result["state"], "LOCAL")
        self.assertEqual(result["local"]["metrics"]["status"], "SUCCEEDED")

    def test_worker_launch_and_stale_claim(self):
        from harness.review import _claim
        job = self.job()
        model = JsonModel()
        with patch("harness.review.subprocess.Popen") as launch:
            complete(self.s, job, model)
            self.assertIn("--online", launch.call_args.args[0])
        jid = job["id"]
        self.assertEqual(get_review(self.log, jid)["state"], "PENDING")
        self.assertFalse(process(self.log, jid, None))
        self.assertIsNotNone(_claim(self.log.db, jid, model, False))
        with self.log.db:
            self.log.db.execute("UPDATE review_outbox SET ready=0")
        with patch.object(JsonModel, "__call__", return_value={"probes": [], "advice": ["ok"]}) as review:
            self.assertTrue(process(self.log, jid, model))
            review.assert_called_once()
        self.assertEqual(get_review(self.log, jid)["state"], "DONE")

    def test_no_writes_from_a_candidate_and_negative_tests_are_quarantined(self):
        job = self.job()
        bad = {"name": "demo", "version": "2", "effect": "demo",
               "steps": [{"tool": "move_j", "args": {"arm": "left", "q_rad": [0]*6}}]}
        complete(self.s, job, lambda *a: {"probes": [], "proposal": bad, "tests": [{"args": {}, "expected": 1}]})
        review = get_review(self.log, job["id"])
        self.assertEqual(review["model_status"], "unverified_hypothesis")
        self.assertFalse(any(r["definition"] == bad for r in review["candidates"]))
        self.assertFalse(self.cell.backend.writes)
        self.assertNotEqual(validate(bad, job["manifest"])["state"], "VALIDATED")
        proposal = {"name": "my_length", "version": "1", "effect": "length",
                    "expression": {"op": "norm", "values": ["$args.x"]}}
        case = {"args": {"x": [3, 4]}, "expected": 5.0}
        self.assertEqual(validate(proposal, job["manifest"], [case])["state"], "VALIDATED")
        self.assertEqual(validate(proposal, job["manifest"], [dict(case, expected=0)])["state"],
                         "QUARANTINED")
        self.assertEqual(validate(dict(proposal, name="move_j"), job["manifest"])["state"],
                         "QUARANTINED")

    def test_nonterminal_jobs_are_not_sent(self):
        for status in ("WAITING_INPUT", "RECONCILE", "SAFETY_HOLD", "RETURNED", "PAUSED", "RECOVERING"):
            job = self.job(status)
            model = Mock()
            with self.assertRaises(ValueError):
                complete(self.s, job, model)
            model.assert_not_called()
            self.assertIsNone(get_review(self.log, job["id"]))

    def test_replayed_feedback_for_one_lift_does_not_inflate_statistics(self):
        def trial(key, held):
            return dict(kind="tool", name="probe_lift",
                        output={"receipt": {"action_id": key}, "held": held})
        events = [trial("first", None), trial("first", True), trial("second", False),
                  dict(kind="recovery"), dict(kind="result", status="SUCCEEDED")]
        summary = critic.analyze(events)["metrics"]
        self.assertEqual(summary["trial_lifts"], 2)
        self.assertEqual(summary["verified_lift_rate"], .5)
        self.assertTrue(summary["recovered"])
        self.assertIsNone(summary["false_pass"])

    def test_long_legacy_journal_keeps_unsent_leafs_recovery_and_scrubbed_guidance(self):
        from harness.review import _context
        job = self.job()
        jid = job["id"]
        def add(kind, **fields):
            self.log.event(jid, kind, **fields)
        for _ in range(50):
            add("progress")
        for _ in range(17):
            add("recovery", strategy="local_refresh")
        reason = "MotionCheckGap: inter_arm_feedback:left:controller_not_reached"
        for uid in ("one", "two"):
            add("inter_arm_recheck", reason=reason, feedback={"left": dict(
                motion_status=1, controller_reached=False, speed_rad_s=0., rgb="RAW_PIXELS")})
            add("action", receipt=dict(action_id=uid, path="v8/0.1", state="NOT_SENT",
                                       details=dict(error=reason, secret="SENSITIVE", image="RAW_PIXELS")))
            add("tool", name="move_l", path="v8/0.1", error=reason, args={"password": "SENSITIVE"})
            add("tool", name="probe_view", path="v8/0", error=reason)
            add("failure", step=dict(tool="probe_view"), recovery_stage="vision", error=reason)
            add("recovery", strategy="local_refresh" if uid == "one" else "human", stage="vision")
        add("advice", matched=True, text="Change view. authorization=Bearer SENSITIVE /home/private/file")
        for _ in range(80):
            add("progress")
        add("clarification", reason="The controller is still not ready.")
        add("result", status="CANCELLED", reason="cancel")
        events = self.log.events(jid, with_seq=True)
        report = critic.analyze(events)
        context = _context(job, events, report)
        self.assertEqual(report["first_deviation"]["reason"], "missing_depth")
        self.assertEqual(context["metrics"]["not_sent"], 2)
        block = report["final_blocker"]
        self.assertEqual((block["tool"], block["parent"], block["cause_stage"]), ("move_l", "probe_view", "motion"))
        self.assertEqual((block["state"], block["action_id"]), ("NOT_SENT", "two"))
        self.assertGreater(len(report["failure_chain"]), 16)
        self.assertNotIn("timeline", context)
        self.assertNotIn("Change view.", json.dumps(context))
        self.assertLessEqual(len(json.dumps(context).encode()), 4096)
        for secret in ("SENSITIVE", "RAW_PIXELS", "/home/private", "DO_NOT_SEND"):
            self.assertNotIn(secret, json.dumps(context))
