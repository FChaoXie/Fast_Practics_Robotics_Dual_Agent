"""Operator replies through the supervisor with simulated tools, journal and reviewer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from harness import Journal, ToolSession, Workcell, read_cell
from harness.resilience.recovery import path_of
from tests.resilience.test_recovery import FaultBench, jaw_steps
from tests.resilience.test_supervision import measurement


class OperatorRecoveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = Journal(self.root / "jobs.sqlite3")
        self.addCleanup(self.log.close)
        config, calibration = read_cell("sim")
        self.bench = FaultBench(config, calibration)
        self.addCleanup(self.bench.close)
        self.cell = Workcell(config, calibration, backend=self.bench)
        self.reviewer = Mock(spec=["plan"])
        self.reviewer.plan.return_value = dict(probes=[], advice="Refresh the original observation.", retry_observation=True)

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.root)

    def reply(self, state, command):
        self.assertTrue(self.log.advise(state.job_id, state.version, state.question_id, command))
        return self.session().follow(state.job_id, advisor=self.reviewer, wait=False)

    def stages(self, state):
        return [e["strategy"] for e in self.log.events(state.job_id) if e["kind"] == "recovery"]

    def paused_skill(self):
        # A different session must reconstruct this skill and its nested receipt from the journal.
        session = self.session()
        session.create_skill(name="adjust_and_inspect", effect="inspect_adjustment", steps=[
            {"tool": "set_width", "as": "sent", "args": {"arm": "rear", "width_m": .026}},
            {"tool": "capture_after_move", "as": "shot", "args": {"receipt": "$sent", "camera": "fixed"}},
        ], outputs={"action_id": "$sent.action_id", "frame_id": "$shot.frame.frame_id"})
        self.bench.bad_frames = 1
        first = session.run_task(dict(goal="Inspect the adjustment then set the left jaw width", steps=[
            {"tool": "get_joints", "args": {"arm": "rear"}},
            {"tool": "adjust_and_inspect", "as": "proof"},
            *jaw_steps("left", .012),
        ], verification=dict(id="equals", value="$reading.width_m", target=.012)))
        self.assertEqual(first.status, "WAITING_INPUT", first.reason)
        self.assertIn("frame unavailable", first.reason)
        self.assertEqual(self.log.load(first.job_id)["position"], 1)
        action, = first.actions
        self.assertEqual(action["state"], "COMPLETED")
        return first

    def test_transient_read_recovers_locally_before_review(self):
        self.bench.bad_frames = 2  # Initial prompt, then failure of the explicit command.
        first = self.session().run_task(measurement())
        self.assertEqual(first.status, "WAITING_INPUT", first.reason)
        result = self.reply(first, "execute once")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.stages(result), ["local_refresh"])
        self.assertEqual(self.bench.reads, ["fixed"] * 3)
        self.assertEqual(result.facts["reading"]["camera"], "fixed")
        self.reviewer.plan.assert_not_called()

    def test_deterministic_calculation_gets_diagnosis_without_identical_local_retry(self):
        session = self.session()
        calls = []

        @session.catalog.register("convert_width")
        def convert_width(value):
            calls.append(value)
            raise ValueError("unknown units")

        first = session.run_task(dict(goal="Convert the given width", steps=[
            dict(tool="convert_width", args=dict(value=5)),
        ], verification=dict(id="present", value="$convert_width")))
        self.assertEqual(first.status, "WAITING_INPUT", first.reason)
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "execute once"))
        self.reviewer.plan.return_value = dict(probes=[], advice="Specify the units.", retry_observation=False)
        result = session.follow(first.job_id, advisor=self.reviewer, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.stages(result), ["local_diagnosis", "model_revision", "human"])
        self.assertIn("unknown units", result.reason)
        self.assertEqual(calls, [5, 5])  # Initial call and the explicit operator request.
        self.reviewer.plan.assert_called_once()

    def test_review_declines_refresh_even_when_next_frame_would_succeed(self):
        first = self.paused_skill()
        self.bench.bad_frames = 2
        self.reviewer.plan.return_value = dict(probes=[], advice="Inspect camera wiring.", retry_observation=False)
        result = self.reply(first, "execute")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision", "human"])
        self.assertIn("Inspect camera wiring.", result.reason)
        self.assertEqual(self.bench.reads, ["fixed"] * 3)
        self.assertEqual(result.actions, first.actions)
        self.assertEqual(len(self.bench.writes), 1)
        self.reviewer.plan.assert_called_once()

    def test_failed_reviewed_read_prompts_once_and_reattaches_without_automatic_retry(self):
        first = self.paused_skill()
        self.bench.bad_frames = 3
        pending = self.reply(first, "execute once")
        self.assertEqual(pending.status, "WAITING_INPUT", pending.reason)
        self.assertEqual(self.stages(pending), ["local_refresh", "model_revision", "human"])
        self.assertIn("frame unavailable", pending.reason)
        self.assertEqual(self.session().resume(first.job_id).question_id, pending.question_id)
        self.assertEqual(self.bench.reads, ["fixed"] * 4)
        self.assertEqual(self.log.load(first.job_id)["position"], 1)
        result = self.reply(pending, "execute once")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.log.load(first.job_id)["position"], 2)
        self.assertEqual(len(self.bench.writes), 1)
        self.assertEqual(result.actions, first.actions)
        self.reviewer.plan.assert_called_once()

    def test_completed_operator_write_is_not_reissued_after_failed_postcondition(self):
        session = self.session()
        session.create_skill(name="paired_adjustment", effect="adjust_pair", steps=[
            {"tool": "set_width", "as": "sent", "args": {"arm": "rear", "width_m": .026}},
            {"tool": "capture_after_move", "args": {"receipt": "$sent", "camera": "fixed"}},
            {"tool": "set_width", "args": {"arm": "left", "width_m": .012}},
        ], outputs={"action_id": "$last.action_id"})
        self.bench.unavailable.add("rear")
        first = session.run_task(dict(goal="Adjust both jaws", steps=[
            {"tool": "paired_adjustment"}, {"tool": "get_gripper_feedback", "args": {"arm": "left"}},
        ], verification=dict(id="equals", value="$get_gripper_feedback.width_m", target=.012)))
        self.assertEqual(first.status, "WAITING_INPUT", first.reason)
        self.assertEqual(first.actions[0]["state"], "NOT_SENT")
        self.assertFalse(self.bench.writes)
        self.bench.unavailable.clear()
        self.bench.bad_frames = 1
        result = self.reply(first, "execute once")
        self.assertEqual(self.stages(result), ["local_refresh"], result.reason)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.log.load(result.job_id)["position"], 1)
        self.assertEqual(self.bench.reads, ["fixed", "fixed"])
        self.assertEqual([arm for arm, _, _ in self.bench.writes], ["rear", "left"])
        self.assertEqual(result.facts["paired_adjustment"]["action_id"], result.actions[-1]["id"])
        self.reviewer.plan.assert_not_called()

    def reviewed_skill(self, command):
        first = self.paused_skill()
        job = self.log.load(first.job_id)
        # Both the explicit invocation and the local refresh fail. Only the reviewed read works.
        self.bench.bad_frames = 2
        result = self.reply(first, command)
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision"], result.reason)
        self.reviewer.plan.assert_called_once()
        history = self.reviewer.plan.call_args.args[-1]
        self.assertTrue(history["recovery_review"]["read_only"])
        self.assertTrue(history["recovery_review"]["can_retry_observation"])
        self.assertEqual(history["recovery_review"]["path"], path_of(job))
        self.assertEqual(tuple(history["actions"]), first.actions)
        self.assertIn("frame unavailable", history["failure"]["error"])
        self.assertEqual(history["operator_update"]["path"], path_of(job))
        self.assertEqual(self.bench.reads, ["fixed"] * 4)
        self.assertEqual(result.version, first.version)
        self.assertEqual(self.log.load(first.job_id)["steps"], job["steps"])
        self.assertEqual(result.actions[0], first.actions[0])
        self.assertEqual(result.facts["proof"]["action_id"], first.actions[0]["id"])
        self.assertTrue(result.facts["proof"]["frame_id"])
        return result

    def test_once_stops_after_recovered_skill_until_new_reply(self):
        result = self.reviewed_skill("execute once")
        self.assertEqual(self.log.load(result.job_id)["human"], 1)  # Only the original question.
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.log.load(result.job_id)["position"], 2)
        self.assertEqual(len(self.bench.writes), 1)
        self.assertEqual(self.session().resume(result.job_id).question_id, result.question_id)
        self.assertEqual(len(self.bench.writes), 1)
        final = self.reply(result, "execute")
        self.assertEqual(final.status, "SUCCEEDED", final.reason)
        self.assertEqual([arm for arm, _, _ in self.bench.writes], ["rear", "left"])
        self.reviewer.plan.assert_called_once()

    def test_execute_continues_original_tail_after_recovered_skill(self):
        result = self.reviewed_skill("execute")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["reading"]["width_m"], .012)
        self.assertEqual([arm for arm, _, _ in self.bench.writes], ["rear", "left"])

    def test_reviewer_cannot_replace_pending_skill_or_invent_evidence(self):
        first = self.paused_skill()
        original = self.log.load(first.job_id)
        self.bench.bad_frames = 10
        self.reviewer.plan.return_value = dict(steps=jaw_steps("left", .019),
                                               facts={"proof": {"held": True}}, completed=True)
        result = self.reply(first, "execute")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision", "human"])
        self.reviewer.plan.assert_called_once()
        saved = self.log.load(result.job_id)
        self.assertEqual(path_of(saved), path_of(original))
        self.assertEqual(saved["steps"], original["steps"])
        self.assertEqual(saved["human"], original["human"] + 1)
        self.assertNotEqual(result.question_id, first.question_id)
        self.assertIn("frame unavailable", result.reason)
        self.assertNotIn("proof", result.facts)
        self.assertEqual(result.actions, first.actions)
        self.assertEqual(len(self.bench.writes), 1)
        self.assertFalse(self.log.advise(first.job_id, first.version, first.question_id, "execute"))

    def test_review_outage_preserves_original_error_and_receipt(self):
        first = self.paused_skill()
        self.bench.bad_frames = 2
        self.reviewer.plan.side_effect = OSError("reviewer offline")
        result = self.reply(first, "execute once")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision", "human"])
        self.assertIn("frame unavailable", result.reason)
        self.assertIn("reviewer offline", result.reason)
        self.assertEqual(result.actions, first.actions)
        self.assertEqual(self.log.load(result.job_id)["position"], 1)
        self.assertEqual(len(self.bench.writes), 1)
        self.reviewer.plan.assert_called_once()
