"""Named operator steps on an offline bench with a temporary task journal."""
from functools import partial
from unittest import TestCase
from unittest.mock import patch

from harness import build_catalog
from tests.operator_controls import test_operator_commands as fixtures


class GeneralOperatorTests(TestCase):
    # Share the simulated failed pre-lift check and versioned reply path without
    # inheriting and rediscovering the command grammar tests.
    setUp = fixtures.OperatorCommandTests.setUp
    session = fixtures.OperatorCommandTests.session
    waiting = fixtures.OperatorCommandTests.waiting
    reply = fixtures.OperatorCommandTests.reply

    def assert_lift(self, result, distance):
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([name for name, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        self.assertAlmostEqual(self.bench.tcp[2, 3], .4 + distance)
        self.assertTrue(result.facts["probe_lift"]["held"])
        self.assertAlmostEqual(result.facts["probe_lift"]["lift_m"], distance)
        self.advisor.plan.assert_not_called()

    def test_named_current_step_uses_existing_arguments_immediately(self):
        state = self.waiting()
        self.bench.point[2] = .4
        self.assert_lift(self.reply(state, "执行一次 probe_lift"), .012)

    def test_named_lift_edit_waits_for_confirmation_then_uses_millimeters(self):
        state = self.waiting()
        self.bench.point[2] = .4
        frames = self.bench.frames
        pending = self.reply(state, "execute once probe_lift lift_m=10mm")
        self.assertEqual(pending.status, "WAITING_INPUT", pending.reason)
        self.assertIn("probe_lift", pending.reason)
        self.assertIn("lift_m", pending.reason)
        job = self.log.load(state.job_id)
        self.assertEqual(job["operator_update"]["decision"], "confirm")
        self.assertEqual(job["steps"][job["position"]]["args"]["lift_m"], .012)
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(len(self.bench.writes), 1)
        self.assert_lift(self.reply(pending, "确认继续执行"), .010)

    def test_alternative_read_runs_once_and_preserves_pending_lift(self):
        state = self.waiting()
        original = self.log.load(state.job_id)["steps"][1]
        with patch.object(self.bench, "call", return_value={"q_rad": [0.] * 6}) as backend:
            pending = self.reply(state, '执行一次 get_joints {"arm":"left"}')
            self.assertEqual(pending.status, "WAITING_INPUT", pending.reason)
            self.assertIn("probe_lift", pending.reason)
            self.assertIn("get_joints", pending.reason)
            self.assertEqual(self.log.load(state.job_id)["operator_update"]["decision"], "confirm")
            backend.assert_not_called()
            result = self.reply(pending, "确认执行一次")
            backend.assert_called_once_with("left", "get_joints")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        job = self.log.load(state.job_id)
        self.assertEqual(job["steps"][job["position"]], original)
        self.assertEqual(len(self.log.actions(state.job_id)), 1)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_registered_computation_preserves_structured_arguments(self):
        catalog = build_catalog()
        calls = []

        @catalog.register("sample_total")
        def sample_total(samples, scale):
            calls.append((samples, scale))
            return sum(samples) * scale

        self.session = partial(self.session, catalog=catalog)
        state = self.waiting()
        pending = self.reply(state, 'execute once sample_total {"samples":[2,3,5],"scale":0.5}')
        self.assertEqual(pending.status, "WAITING_INPUT", pending.reason)
        self.assertIn("sample_total", pending.reason)
        self.assertEqual(calls, [])
        result = self.reply(pending, "confirm execute once")
        self.assertEqual(calls, [([2, 3, 5], .5)])
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_discard_keeps_task_and_grasp_unchanged(self):
        state = self.waiting()
        old = self.log.load(state.job_id)
        pending = self.reply(state, "执行一次 tolerance=5mm")
        after = self.reply(pending, "discard changes")
        job = self.log.load(state.job_id)
        self.assertEqual(job["operator_update"]["decision"], "discard")
        self.assertEqual(job["steps"], old["steps"])
        self.assertEqual(job["human"], old["human"])
        self.assertNotIn("operator_localization", job)
        self.assertEqual(self.session().resume(state.job_id).question_id, after.question_id)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_skip_cannot_bypass_the_built_in_review(self):
        state = self.waiting()
        before = self.bench.frames
        response = self.reply(state, "跳过这个检查")
        self.assertIn("built-in checks", response.reason)
        again = self.reply(response, "确认跳过")
        self.assertIn("built-in checks", again.reason)
        self.assertEqual(self.bench.frames, before)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_redundant_summary_is_replaced_by_lifts_own_review(self):
        state = self.waiting()
        job = self.log.load(state.job_id)
        job["steps"].insert(1, dict(tool="verify_grasp", args={"feedback": {"held": None}}))
        self.log.save(job)
        before = self.bench.frames
        pending = self.reply(state, "跳过这个检查")
        self.assertIn("verify_grasp", pending.reason)
        self.assertIn("probe_lift", pending.reason)
        self.assertEqual(self.bench.frames, before)
        review = self.reply(pending, "确认跳过")
        self.assertIn("5.566 mm", review.reason)
        self.assertEqual(self.bench.frames, before+2)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_called_once()
        self.assertTrue(self.advisor.plan.call_args.args[-1]["recovery_review"]["read_only"])

    def test_workcell_task_and_step_can_supply_distinct_trial_defaults(self):
        from examples.pick_place_offline import RED
        self.cell.config.setdefault("feedback_monitor", {})["grasp_localization_tol_m"] = .003
        for task_default, explicit, expected in [(None, None, .003), (.004, None, .004), (.004, .002, .002)]:
            args = dict(arm="left", camera="fixed", target=RED)
            if explicit is not None:
                args["tolerance_m"] = explicit
            task = dict(goal="Trial close", steps=[dict(tool="probe_grasp", args=args)],
                        verification=dict(id="grasp_candidate", arm="left", target=RED))
            if task_default is not None:
                task["feedback_monitor"] = {"grasp_localization_tol_m": task_default}
            self.bench = fixtures.Bench()
            self.bench.tcp[2, 3] = .4
            self.cell.backend = self.bench
            result = self.session().run_task(task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            state = self.log.load(result.job_id)["grasp_baselines"]["left"]
            self.assertEqual(state["tolerance_m"], expected)

    def test_changed_step_requires_a_new_proposal(self):
        state = self.waiting()
        pending = self.reply(state, "执行一次 tolerance=5mm")
        job = self.log.load(state.job_id)
        job["steps"][1]["args"]["lift_m"] = .011
        self.log.save(job)
        result = self.reply(pending, "确认执行一次")
        self.assertIn("proposal changed", result.reason)
        self.assertNotIn("operator_localization", self.log.load(state.job_id))
        self.assertEqual(len(self.bench.writes), 1)

    def test_paused_proposal_remains_a_question_on_resume(self):
        state = self.waiting()
        pending = self.reply(state, "执行一次 tolerance=5mm")
        frames = self.bench.frames
        self.log.signal(state.job_id, "pause")
        self.session()._finish(self.log.load(state.job_id), "PAUSED", "pause")
        resumed = self.session().resume(state.job_id)
        self.assertEqual(resumed.question_id, pending.question_id)
        self.assertEqual(resumed.status, "WAITING_INPUT")
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(len(self.bench.writes), 1)
