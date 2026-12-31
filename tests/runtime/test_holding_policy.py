"""An accepted decision survives a new plan, including primitive writes via aliases."""
from unittest import TestCase
from unittest.mock import Mock, patch

from harness.planner.planning import ModelPlanner
from harness.runtime.execution import Invocation, NotDispatched
from tests.grasp import test_holding_reports as reports


class HoldingPolicy(TestCase):
    setUp = reports.HoldingReportTests.setUp
    session = reports.HoldingReportTests.session
    pending = reports.HoldingReportTests.pending
    reply = reports.HoldingReportTests.reply

    def test_repeated_confirmations_and_replanned_release_stay_inert(self):
        self.pending([reports.POSE, reports.RELEASE])
        self.reply("confirm holding")
        accepted = self.reply("confirm holding")
        repeat = self.reply("confirm holding")
        self.assertEqual(accepted["holding_report"], repeat["holding_report"])
        self.assertEqual(len([r for r in self.log.events(self.job_id) if r["kind"] == "holding_report"]), 1)
        self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id,
                                       "Only inspect destination geometry with no motion."))
        model = Mock(return_value=dict(steps=[reports.RELEASE], outline=["Verify"], expected_rounds=2))
        with patch.object(self.log, "submit", side_effect=AssertionError("unexpected dispatch")) as submit:
            result = self.session().follow(self.job_id, advisor=ModelPlanner(model), wait=False)
            submit.assert_not_called()
        self.assertNotEqual(result.status, "SUCCEEDED")
        self.assertEqual(self.log.actions(self.job_id), self.actions)
        self.assertEqual(self.bench.writes, self.writes)
        self.assertTrue(model.call_count)
        self.assertEqual(model.call_args_list[0].args[1]["history"]["holding_decisions"]["left"]["source"],
                         "operator")

    def test_nested_primitive_or_new_trial_cannot_replace_the_grasp(self):
        self.pending([reports.POSE])
        self.reply("confirm holding")
        job = self.reply("confirm holding")
        session = self.session()
        for name, kwargs in (("set_width", {"width_m": .04}), ("set_gripper_width", {"width_m": 0.}),
                             ("probe_grasp", {"target": "different"}), ("probe_lift", {"target": "different"})):
            with self.subTest(name=name), self.assertRaises(NotDispatched):
                Invocation(session, job, "v5/4.1").invoke(name, dict(arm="left", **kwargs))
        self.assertEqual(self.log.actions(self.job_id), self.actions)
        self.assertEqual(self.bench.writes, self.writes)
