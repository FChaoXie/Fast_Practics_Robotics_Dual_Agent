"""Fixed simulation fixtures and an optional immutable v64 SQLite export."""
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.monitoring.dashboard import _summary
from harness.planner.planning import ModelPlanner
from harness.runtime.execution import Invocation


TRIAL = "9e120082d47843ff85b1cb20f2dd7b2d"


class SimulatedBudgetResume(TestCase):
    def test_legacy_v64_is_reusable_without_an_archive_or_exhausted_marker(self):
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            callback = Mock(return_value=None)
            model = Mock()
            session = ToolSession(cell, journal=db, planner=ModelPlanner(model), on_pause=callback,
                                  experience_mode="off")
            job = session._create(dict(goal="Inspect alignment", budget=dict(requests=30, calls=64)))
            reason = ("The planning request budget is exhausted (80/80), although 268 tool calls remain. "
                      "Can you extend the planning request budget so I can continue from this checkpoint?")
            job.update(version=64, status="PAUSED", reason="pause", question="budget-64", clarification=reason,
                       planning="model", request_kind="main", requests=80, main_rounds=40, expected_rounds=26,
                       calls=1232, human=25, limits=dict(requests=80, calls=1500, human=40, captures=None),
                       position=43, steps=[dict(tool="remember", args=dict(name=f"old{i}", value=i))
                                           for i in range(43)] + [dict(tool="replan")])
            key = job["id"]
            db.save(job)
            db.event(key, "human_request", question=job["question"], count=25)
            db.event(key, "result", status="WAITING_INPUT", reason=reason)
            db.signal(key, "pause")
            db.event(key, "result", status="PAUSED", reason="pause")
            for reconnect in (False, True):
                waiting = session.follow(key, wait=False, wait_for_reply=reconnect)
                self.assertEqual((waiting.status, waiting.question_id), ("WAITING_INPUT", job["question"]))
                self.assertEqual(db.load(key)["position"], 43)
                model.assert_not_called()
            for _ in range(2):
                self.assertTrue(db.advise(key, 64, job["question"], "/extend 20"))
            self.assertEqual(db.load(key)["limits"], dict(job["limits"], requests=100))

            def plan(prompt, context):
                db.signal(key, "pause")
                return dict(probes=[], steps=[dict(tool="measure")])

            model.side_effect = plan
            paused = session.follow(key, wait=False)
            self.assertEqual(paused.status, "PAUSED", paused.reason)
            saved = db.load(key)
            self.assertEqual((saved["requests"], saved["calls"], saved["human"]), (81, 1232, 25))
            self.assertEqual(model.call_count, 1)
            ctx = model.call_args.args[1]
            self.assertEqual(ctx["task"]["budget"]["requests"], 100)
            self.assertEqual(ctx["history"]["progress"]["effective_main_remaining"], 19)
            self.assertEqual(ctx["history"]["progress"]["severity"], "strict")
            self.assertEqual(sum(e["kind"] == "extend" for e in db.events(key)), 1)
            self.assertFalse(db.actions(key))
            callback.assert_not_called()

    def test_single_arm_measurement_resumes_without_requesting_human_assistance(self):
        config, calibration = read_cell("sim")
        config["devices"] = [d for d in config["devices"] if d["id"] != "rear"]
        config["aliases"].pop("observer")
        with closing(Journal(":memory:")) as db, Workcell(config, calibration) as cell:
            self.assertEqual(cell.inventory.candidates("arm"), ["left"])
            session = ToolSession(cell, journal=db, experience_mode="off")
            result = session.run(dict(goal="Measure target depth", steps=[dict(tool="measure")],
                                      verification=dict(id="measured"), budget=dict(calls=0, human=0)),
                                 advisor=None, wait=False)
            self.assertEqual(result.status, "WAITING_INPUT")
            self.assertTrue(db.advise(result.job_id, result.version, result.question_id, "/extend 12"))
            done = session.resume(result.job_id)
            self.assertEqual(done.status, "SUCCEEDED", done.reason)
            self.assertIn("measure", done.facts)
            self.assertFalse(done.actions)
            self.assertFalse(any(e["kind"] == "human_request" for e in db.events(result.job_id)))


class ArchivedBudgetResume(TestCase):
    def setUp(self):
        source = os.environ.get("FPMA_OFFLINE_ARCHIVE")
        if not source:
            self.skipTest("Set FPMA_OFFLINE_ARCHIVE to the offline v64 SQLite export")
        archive = Path(source).resolve(strict=True)
        self.assertFalse(archive.with_name(archive.name + "-wal").exists(), "Use a closed archive")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "replay.sqlite3"
        with closing(sqlite3.connect(archive.as_uri() + "?mode=ro&immutable=1", uri=True)) as src:
            with closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
        self.log = Journal(path)
        self.addCleanup(self.log.close)
        self.before = self.log.load(TRIAL)
        self.assertEqual((self.before["version"], self.before["status"], self.before["position"]),
                         (64, "PAUSED", 43))
        self.assertEqual((self.before["main_rounds"], self.before["expected_rounds"]), (40, 26))
        self.assertEqual(self.before["steps"][43]["tool"], "replan")
        self.assertNotIn("exhausted", self.before)
        self.receipts = self.log.actions(TRIAL)
        self.seq = self.log.db.execute("SELECT max(seq) FROM events").fetchone()[0]

        # Match the execution profile without loading or constructing the real adapter.
        self.deny = Mock(side_effect=AssertionError("No device, dispatch or network during offline replay"))
        for obj, key in ((socket.socket, "connect"), (socket, "getaddrinfo"), (Workcell, "capture"),
                         (Invocation, "submit"), (Journal, "submit"), (ToolSession, "_run_step")):
            guard = patch.object(obj, key, self.deny)
            guard.start()
            self.addCleanup(guard.stop)
        offline = type("Hardware", (), dict(__module__="harness.adapters.hardware", call=self.deny))
        cell = Workcell(*read_cell("piper"), backend=offline())
        self.assertEqual(cell.execution_profile(), self.before["execution_profile"])
        self.model = Mock(side_effect=self.pause_during_plan)
        self.callback = Mock(return_value=None)
        self.session = ToolSession(cell, journal=self.log, planner=ModelPlanner(self.model),
                                   library=Path(tmp.name) / "library", experience_mode="off", on_pause=self.callback)

    def pause_during_plan(self, prompt, context):
        self.log.signal(TRIAL, "pause")
        return dict(probes=[], steps=[dict(tool="check_arm_status", args=dict(arm="rear"))],
                    blocker=dict(kind="evidence", reason="Refresh the state before planning motion.",
                                 missing=["current arm status"]))

    def test_real_history_uses_receipts_not_nested_tool_counts_or_old_pixels(self):
        from harness.analysis.critic import _metrics
        from harness.planner.planning_context import project_arrays
        from harness.skills.compat_tools import _rgb
        events = self.log.events(TRIAL, with_seq=True)
        rows = {event["seq"]: event for event in events}
        self.assertEqual([rows[i]["key"] for i in (2447, 2448)], ["calls", "human"])
        self.assertEqual(rows[3705]["action_id"], rows[3847]["action_id"])
        self.assertFalse(rows[3848]["output"]["physical_proof"])
        package = rows[4222]["output"]
        self.assertEqual(_rgb(package).shape, (96, 300, 3))
        self.assertEqual(project_arrays(package)["result"]["shape"], [96, 300, 3])
        self.assertLess(len(json.dumps(project_arrays(package))), len(json.dumps(package)) // 100)
        self.assertEqual(rows[4437]["receipt"]["state"], "NOT_SENT")
        self.assertEqual(rows[4446]["receipt"]["state"], "IN_FLIGHT")
        self.assertNotEqual(rows[4437]["receipt"]["action_id"], rows[4446]["receipt"]["action_id"])
        self.assertEqual(rows[4446]["receipt"]["action_id"], rows[4451]["action_id"])
        self.assertEqual(rows[4451]["state"], "COMPLETED")
        metrics = _metrics(events, self.before)
        self.assertEqual((metrics["plan_versions"], metrics["main_rounds"], metrics["reasoning_requests"]),
                         (64, 40, 80))
        self.assertEqual((metrics["trial_lifts"], metrics["verified_lifts"], metrics["reported_lifts"]),
                         (1, 0, 1))
        self.assertEqual((metrics["completed_actions"], metrics["not_sent"]), (10, 9))
        self.assertEqual((metrics["tool_charges"], metrics["human_charges"]), (1232, 25))
        self.assertIsNone(metrics["success"])
        self.deny.assert_not_called()

    def test_resume_the_original_budget_question_and_pause_after_one_request(self):
        view = _summary(self.log.db, TRIAL, self.session.cell.id, self.session.cell)
        self.assertEqual(view["budget_blockers"], ("requests",))
        self.assertEqual(view["effective_main_remaining"], 0)
        self.assertEqual(view["observed_effects"]["rear_test_lift"], "completed")
        self.assertEqual(view["observed_effects"]["rear_transport_motion"], "completed")
        self.assertEqual(len(view["criterion_status"]), len(view["criteria"]))
        self.assertEqual(self.log.load(TRIAL), self.before)
        for wait_for_reply in (False, True, False):
            result = self.session.follow(TRIAL, wait_for_reply=wait_for_reply, wait=False)
            self.assertEqual(result.status, "WAITING_INPUT", result.reason)
            self.assertEqual(result.question_id, self.before["question"])
            held = self.log.load(TRIAL)
            self.assertEqual((held["position"], held["requests"], held["calls"], held["human"]),
                             (43, 80, 1232, 25))
            self.model.assert_not_called()
            self.callback.assert_not_called()
        for _ in range(2):
            self.assertTrue(self.log.advise(TRIAL, result.version, result.question_id, "/extend 20"))
        approved = self.log.load(TRIAL)
        self.assertEqual(approved["limits"], dict(self.before["limits"], requests=100))
        self.assertEqual(approved["human_advice"], self.before["human_advice"])
        self.assertEqual((approved["requests"], approved["main_rounds"]), (80, 40))

        paused = self.session.follow(TRIAL, wait=False)
        self.assertEqual(paused.status, "PAUSED", paused.reason)
        current = self.log.load(TRIAL)
        self.assertEqual((current["requests"], current["main_rounds"], current["calls"], current["human"]),
                         (81, 41, 1232, 25))
        self.assertEqual(current["limits"], approved["limits"])
        self.assertEqual(self.receipts, self.log.actions(TRIAL))
        self.assertEqual(self.model.call_count, 1)
        context = self.model.call_args.args[1]
        self.assertEqual(context["task"]["budget"]["requests"], 100)
        history = context["history"]
        self.assertEqual(history["budget"]["requests"], dict(used=81, limit=100))
        self.assertEqual(history["progress"]["effective_main_remaining"], 19)
        self.assertEqual(history["progress"]["severity"], "strict")
        self.assertIsNone(history["progress"]["rounds_limit"])
        guidance = " ".join(row["text"] for row in history["human_advice"])
        for text in (guidance, history["operator_instruction"]):
            self.assertNotIn("/extend", text)
            self.assertNotIn("schedule probe_lift directly", text)
            self.assertNotIn("Proceed with the transport lift as the next physical operation", text)
            self.assertNotIn("raise the rear arm with the held RAM module", text)
            self.assertIn("Preserve the current gripper state", text)
            self.assertIn("Do not regrasp", text)
            self.assertIn("Do not use package_call for image magnification", text)
        records = [json.loads(row[0]) for row in self.log.db.execute(
            "SELECT event FROM events WHERE job=? AND seq>? ORDER BY seq", (TRIAL, self.seq))]
        self.assertEqual(sum(e["kind"] == "extend" for e in records), 1)
        self.assertFalse(any(e["kind"] in ("human_request", "tool") for e in records))
        self.deny.assert_not_called()
        self.callback.assert_not_called()

    def test_resume_projects_only_unfinished_instructions_without_losing_the_signed_replies(self):
        from harness.operator.directives import conflict

        waiting = self.session.follow(TRIAL, wait_for_reply=True, allow_seated_release="rear", wait=False)
        self.assertEqual((waiting.status, waiting.question_id), ("WAITING_INPUT", self.before["question"]))
        self.assertTrue(self.log.advise(TRIAL, waiting.version, waiting.question_id, "/extend 20"))
        paused = self.session.follow(TRIAL, wait=False)
        self.assertEqual(paused.status, "PAUSED", paused.reason)
        self.model.assert_called_once()
        context = self.model.call_args.args[1]
        history = context["history"]
        self.assertEqual(context["task"]["goal"], self.before["task"]["goal"])
        self.assertEqual(history["current_task_summary"]["version"], 64)
        lift, = history["current_task_summary"]["completed_lifts"]
        self.assertEqual(lift["holding_decision"], "accepted")
        self.assertFalse(lift["physical_proof"])
        summary = history["instruction_summary"]
        self.assertTrue({"grasp_request", "trial", "transport"} <= {e["scope"] for e in summary["completed"]})
        self.assertTrue({"budget_window_elapsed", "holding_decision"} <= {e["kind"] for e in summary["expired"]})
        self.assertTrue(any(e.get("receipt_id") == lift["receipt"] and "missing_visual_co_motion" in e.get("gaps", ())
                            for e in summary["unresolved"]))
        self.assertEqual(history["grasp_baselines"]["rear"]["release_policy"], "verified_seating_only")

        active = " ".join(" ".join(row["text"].split()) for row in history["human_advice"])
        for obsolete in ("remaining 8 calls", "stationary during this process", "Use check_holding with arm=",
                         "Revalidate the existing grasp", "perform a single controlled test lift",
                         "Perform exactly one controlled test lift", "schedule probe_lift directly",
                         "Proceed with the transport lift", "raise the rear arm with the held RAM module",
                         "After lifting, capture fresh observations", "Please first attempt to grasp"):
            self.assertNotIn(obsolete.casefold(), active.casefold())
        for retained in ("Do not repeat the grasp or test lift", "Do not move or reset the left arm",
                         "Refresh the alignment measurements", "DIMM slot 4", "Stop before any insertion press"):
            self.assertIn(retained, active)

        saved = self.log.load(TRIAL)
        signed = {row["id"]: row["text"] for row in saved["human_advice"]}
        for row in self.before["human_advice"]:
            self.assertEqual(signed[row["id"]], row["text"])
        self.assertTrue(conflict(self.session.catalog, saved, "probe_view", args=dict(arm="left"), candidate=True))
        self.assertEqual(self.log.actions(TRIAL), self.receipts)
        self.deny.assert_not_called()
        self.callback.assert_not_called()

    def test_v64_release_delegation_keeps_the_question_receipts_and_press_restriction(self):
        from harness.operator.directives import active_policy, conflict
        from harness.operator.gripper_scope import release_policy
        from harness.planner.advice import reconcile_advice
        from harness.validation.acceptance import required

        job = self.log.load(TRIAL)
        reconcile_advice(job, self.receipts)
        policy = active_policy(self.session.catalog, job)
        self.assertEqual(release_policy(job, policy, "rear"), "blocked_by_operator")
        self.assertFalse({"probe_grasp", "probe_lift"}.intersection(policy.get("disabled_tools", ())))
        for _ in range(2):
            paused = self.session.follow(TRIAL, wait_for_reply=True, allow_seated_release="rear", wait=False)
            self.assertEqual(paused.question_id, self.before["question"])
        job = self.log.load(TRIAL)
        reconcile_advice(job, self.receipts)
        policy = active_policy(self.session.catalog, job)
        self.assertEqual(release_policy(job, policy, "rear"), "verified_seating_only")
        self.assertEqual(len([r for r in policy["gripper_scopes"] if r["kind"] == "seated_only"]), 1)
        self.assertFalse(required(job))
        self.assertTrue(conflict(self.session.catalog, job, "probe_lift", args=dict(arm="rear")))
        self.assertTrue(conflict(self.session.catalog, job, "set_gripper_width", args=dict(arm="rear")))
        self.assertTrue(conflict(self.session.catalog, job, "place_object", args=dict(arm="rear")))
        self.assertIsNone(conflict(self.session.catalog, job, "place_object",
                                   args=dict(arm="rear", release_evidence="outcome")))
        self.assertIsNone(conflict(self.session.catalog, job, "probe_view", args=dict(arm="rear"), candidate=True))
        self.assertTrue(conflict(self.session.catalog, job, "probe_view", args=dict(arm="left"), candidate=True))
        self.assertIn("Keep all press restrictions", job["human_advice"][-1]["text"])
        self.assertEqual(self.log.actions(TRIAL), self.receipts)
        self.deny.assert_not_called()
        self.model.assert_not_called()
