"""Single-check confirmations use a synthetic bench and a temporary journal."""
from copy import deepcopy
from unittest import TestCase

from examples.pick_place_offline import RED
from harness.operator.operator_checks import offer
from harness.operator.operator_commands import parse_command
from harness.runtime.journal import StaleCheckpoint
from tests.operator_controls import test_operator_commands as fixtures


class OperatorChecks(TestCase):
    setUp = fixtures.OperatorCommandTests.setUp
    session = fixtures.OperatorCommandTests.session
    waiting = fixtures.OperatorCommandTests.waiting
    reply = fixtures.OperatorCommandTests.reply

    def summary_failure(self):
        args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.004)
        task = dict(goal="Review a grasp", budget=dict(calls=120), steps=[
            dict(tool="probe_grasp", args=args),
            dict(tool="verify_grasp", args={"feedback": {"held": None}}),
            dict(tool="probe_lift", args=dict(args, tolerance_m=.003, lift_m=.012)),
            dict(tool="replan")], verification=dict(id="grasp", arm="left", target=RED))
        result = self.session().run_task(task)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertIn("missing_grasp_observation", result.reason)
        self.assertIn("confirm skip verify_grasp", result.reason)
        return result

    def test_one_confirmation_after_conflict_runs_the_next_step_only(self):
        state = self.summary_failure()
        old = self.log.load(state.job_id)
        self.assertEqual(old["skip_offer"]["question"], state.question_id)
        self.assertEqual(self.session().resume(state.job_id).question_id, state.question_id)
        result = self.reply(state, "确认跳过该项检查，继续执行")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertIn("probe_lift completed", result.reason)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        job = self.log.load(state.job_id)
        self.assertNotIn("skip_offer", job)
        self.assertEqual(job["omitted_checks"][0]["check"], "verify_grasp")
        self.assertNotIn("verify_grasp", job["facts"])
        self.assertEqual(job["steps"][job["position"]]["tool"], "replan")
        self.assertTrue(self.log.actions(job["id"])[-1]["path"].startswith(old["skip_offer"]["next_path"] + "."))
        self.assertFalse(self.log.advise(state.job_id, state.version, state.question_id, "confirm skip verify_grasp"))
        self.advisor.plan.assert_not_called()

    def test_wrong_name_and_changed_lift_do_not_consume_an_approval(self):
        state = self.summary_failure()
        original = self.log.load(state.job_id)
        result = self.reply(state, "confirm skip check_holding")
        self.assertIn("pending step is verify_grasp", result.reason)
        self.assertEqual(len(self.bench.writes), 1)
        original["steps"][2]["args"]["lift_m"] = .010
        with self.assertRaises(StaleCheckpoint):
            self.log.save(original)
        current = self.log.load(result.job_id)
        current["steps"][2]["args"]["lift_m"] = .010
        self.log.save(current)
        result = self.reply(result, "confirm skip verify_grasp")
        self.assertIn("confirm skip verify_grasp", result.reason)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_no_skipping_needed_results_or_post_lift_observations(self):
        state = self.summary_failure()
        job = self.log.load(state.job_id)
        for field, value in (("arm", "rear"), ("held", False)):
            changed = deepcopy(job)
            changed["steps"][1]["args"]["feedback"][field] = value
            self.assertIsNone(offer(self.session(), changed))
        job["steps"][3] = dict(tool="remember", args=dict(name="evidence", value="$verify_grasp.feedback"))
        self.assertIsNone(offer(self.session(), job))
        job["steps"].pop()
        job["grasp_baselines"]["left"]["lift"] = {"frame_id": "prior"}
        self.assertIsNone(offer(self.session(), job))

    def test_real_conflict_is_reported_without_an_extra_read(self):
        state = self.waiting()
        frames = self.bench.frames
        result = self.reply(state, "确认跳过 object_not_at_gripper")
        for item in ("object_not_at_gripper", "5.566 mm", "3 mm", "probe_lift"):
            self.assertIn(item, result.reason)
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_joint_diagnostic_is_only_covered_at_same_configuration(self):
        q = [0.] * 6
        job = self.session()._create({"goal": "diagnostic"})
        job["steps"] = [dict(tool="check_joint_limits", args=dict(arm="left", q_rad=q)),
                        dict(tool="check_trajectory", args=dict(arm="left", path_rad=[q, [.1]*6]))]
        self.assertEqual(offer(self.session(), job)["next_tool"], "check_trajectory")
        job["steps"][0]["args"]["q_rad"] = [.2]*6
        self.assertIsNone(offer(self.session(), job))
        job["steps"][1] = dict(tool="move_j", args=dict(arm="left", q_rad=[.2]*6))
        self.assertIsNone(offer(self.session(), job))

    def test_confirm_and_request_are_distinct(self):
        self.assertEqual(parse_command("跳过该项检查")["mode"], "skip")
        self.assertEqual(parse_command("confirm skip check_holding"),
                         dict(mode="confirm_skip", check="check_holding", values={}))
        for text in ("可以跳过吗？", "不要跳过这项检查", "do not skip", "can I confirm skip?"):
            self.assertIsNone(parse_command(text))
