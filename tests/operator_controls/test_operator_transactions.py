"""Operator proposals must remain inert until the exact proposal is accepted."""
from unittest import TestCase

from harness.operator.operator_commands import parse_command
from tests.operator_controls import test_operator_checks as checks


class OperatorTransactions(TestCase):
    setUp = checks.OperatorChecks.setUp
    session = checks.OperatorChecks.session
    waiting = checks.OperatorChecks.waiting
    reply = checks.OperatorChecks.reply
    summary_failure = checks.OperatorChecks.summary_failure

    def test_alternate_preview_and_discard_do_not_mutate_baseline(self):
        first = self.waiting()
        old = self.log.load(first.job_id)
        proposal = self.reply(first, "execute once check_holding arm=left width_tol_m=0.9mm")
        pending = self.log.load(first.job_id)
        self.assertEqual(pending["operator_update"]["decision"], "confirm")
        after = self.log.load(self.reply(proposal, "discard changes").job_id)
        for snapshot in (pending, after):
            for key in ("grasp_baselines", "task", "parameter_overrides", "steps", "operator_localization"):
                self.assertEqual(snapshot.get(key), old.get(key), key)
        self.assertEqual(len(self.bench.writes), 1)

    def test_skip_cannot_be_saved_as_settings(self):
        proposal = self.reply(self.summary_failure(), "skip")
        rejected = self.reply(proposal, "confirm settings")
        self.assertEqual(self.log.load(rejected.job_id)["position"], 1)
        self.assertEqual(len(self.bench.writes), 1)
        self.assertIn("skip", rejected.reason.lower())

    def test_generic_confirm_binds_to_explained_skip(self):
        proposal = self.reply(self.summary_failure(), "skip")
        explained = self.reply(proposal, "explain conflict")
        self.assertEqual(len(self.bench.writes), 1)
        self.assertIn("verify_grasp", explained.reason)
        result = self.reply(explained, "confirm")
        self.assertEqual(len(self.bench.writes), 2)
        self.assertIn("probe_lift completed", result.reason)

    def test_settings_scope_and_natural_language(self):
        self.assertEqual(parse_command("scope=task 把抓取定位容差改成 6 mm。"),
                         dict(mode="edit", scope="task", values={"tolerance_m": .006}))
        self.assertEqual(parse_command("刚才的位置判断太严格了，允许 8 mm 的定位误差。")["values"],
                         {"tolerance_m": .008})
        self.assertIsNone(parse_command("没有确认抓住物体，可以继续吗？"))

    def test_model_translation_is_a_proposal_and_never_an_instruction_to_run(self):
        from unittest.mock import Mock
        from harness.planner.planning import ModelPlanner
        first = self.waiting()
        model = Mock(return_value={"probes": [], "values": {"tolerance_m": "7mm"}})
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id,
                                        "把之前抓取的定位误差放宽到 7 毫米即可"))
        result = self.session().follow(first.job_id, advisor=ModelPlanner(model), wait=False)
        job = self.log.load(first.job_id)
        self.assertEqual(job["operator_update"]["decision"], "confirm", result.reason)
        self.assertEqual(job["operator_update"]["values"], {"tolerance_m": .007})
        self.assertNotIn("operator_localization", job)
        self.assertEqual(job["request_counts"]["repair"], 1)
        model.assert_called_once()
        saved = self.reply(result, "confirm settings")
        self.assertEqual(self.log.load(first.job_id)["operator_localization"]["tolerance_m"], .007)
        self.assertEqual(len(self.bench.writes), 1, saved.reason)

    def test_scene_change_makes_previous_confirmation_stale(self):
        from unittest.mock import patch
        first = self.waiting()
        proposal = self.reply(first, "tolerance=6mm")
        with patch.object(self.log, "latest_action", return_value="changed"):
            result = self.reply(proposal, "confirm execute once")
        self.assertEqual(self.log.load(first.job_id)["operator_update"]["decision"], "not_applied")
        self.assertEqual(len(self.bench.writes), 1, result.reason)

    def test_duration_and_angle_units(self):
        from math import pi
        self.assertEqual(parse_command("timeout_s=500ms joint_tol_rad=90deg")["values"],
                         {"timeout_s": .5, "joint_tol_rad": pi/2})
