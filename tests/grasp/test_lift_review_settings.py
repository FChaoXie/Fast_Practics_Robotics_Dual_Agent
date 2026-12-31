"""Review criteria for a completed trial. Everything runs on a synthetic bench."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from examples.pick_place_offline import Bench, RED
from harness import Journal, ToolSession, Workcell, read_cell
from harness.grasp.grasp_recovery import review_limits, validated_review_criteria
from harness.operator.operator_commands import parse_command
from harness.operator.operator_parameters import apply_parameters


class ShiftedBench(Bench):
    def call(self, device, operation, **args):
        result = super().call(device, operation, **args)
        if operation == "move_l":
            self.point[0] += .0042
        return result


class LiftReviewSettingsTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.bench = ShiftedBench()
        self.bench.tcp[2, 3] = .4
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.library)

    def pending(self, extra=()):
        args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.010)
        lift = dict(args, lift_m=.012, co_motion_tolerance_m=.003, rise_tolerance_m=.003)
        task = dict(goal="Inspect the test object", budget=dict(calls=220), steps=[
            dict(tool="probe_grasp", args=args), dict(tool="probe_lift", args=lift), *extra],
            verification=dict(id="grasp", arm="left", target=RED))
        self.result = self.session().run_task(task)
        self.assertEqual(self.result.status, "WAITING_INPUT", self.result.reason)
        self.assertIn("object_did_not_follow", self.result.reason)
        self.job_id = self.result.job_id
        self.original = self.log.load(self.job_id)
        self.path, self.stage = next((p, s) for p, s in self.original["manipulation"].items() if "lift" in s)
        self.actions = self.log.actions(self.job_id)
        self.frames = self.bench.frames

    def reply(self, text):
        self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id, text))
        # Construct a fresh executor for each reply to exercise checkpoint persistence.
        self.result = self.session().follow(self.job_id, advisor=None, wait=False)
        self.assertEqual(self.log.actions(self.job_id), self.actions)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        return self.log.load(self.job_id)

    def assert_original_trial(self, job):
        stage = job["manipulation"][self.path]
        for field in ("lift", "lift_criteria", "lift_intent", "before_lift"):
            self.assertEqual(stage[field], self.stage[field])
        self.assertEqual(job["steps"][1], self.original["steps"][1])
        self.assertEqual(job["task"], self.original["task"])

    def pause_and_reattach(self):
        prompt = self.result
        with patch("harness.supervision.Supervisor._input", side_effect=["/pause"]):
            paused = self.session().follow(self.job_id, advisor=None, wait_for_reply=True, wait=True)
        self.assertEqual(paused.status, "PAUSED")
        self.result = self.session().follow(self.job_id, advisor=None, wait_for_reply=True, wait=False)
        self.assertEqual(self.result.status, "WAITING_INPUT")
        self.assertEqual(self.result.question_id, prompt.question_id)
        self.assertEqual(self.result.reason, prompt.reason)
        self.assertEqual(self.log.load(self.job_id)["human"], self.original["human"])
        self.assertEqual(self.bench.frames, self.frames)

    def test_save_then_recheck_uses_new_limit_only_for_fresh_measurements(self):
        self.pending()
        proposed = self.reply("co_motion_tolerance_m=5mm")
        self.assertEqual(proposed["operator_update"]["decision"], "confirm")
        self.assertIn("3 mm", self.result.reason)
        self.assertIn("5 mm", self.result.reason)
        self.assertNotIn("review_criteria", proposed["manipulation"][self.path])
        saved = self.reply("confirm settings")
        self.assertEqual(saved["manipulation"][self.path]["review_criteria"],
                         dict(action_id=self.stage["lift"]["action_id"], co_motion_tolerance_m=.005))
        self.assert_original_trial(saved)
        self.assertEqual(self.bench.frames, self.frames)
        self.assertEqual(saved["human"], self.original["human"])
        job = self.reply("recheck and continue")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assert_original_trial(job)
        measured = self.result.facts["probe_lift"]["measurement"]
        self.assertTrue(measured["revalidated"])
        self.assertEqual(measured["follow_check"]["tolerance_m"], .005)
        self.assertEqual(measured["rise_check"]["tolerance_m"], .003)
        self.assertGreater(self.bench.frames, self.frames)

    def test_confirm_execute_once_checks_original_lift_and_stops_before_next_step(self):
        self.pending(extra=[dict(tool="replan")])
        self.reply("共同运动容差=5mm 试抬高度阈值=2mm")
        saved = self.reply("confirm execute once")
        self.assertEqual(self.result.status, "WAITING_INPUT", self.result.reason)
        self.assertEqual(saved["position"], 2)
        self.assertTrue(self.result.facts["probe_lift"]["held"])
        self.assertEqual(self.result.facts["probe_lift"]["measurement"]["rise_check"]["tolerance_m"], .002)
        self.assertIn("co_motion_tolerance_m=5 mm", saved["operator_update"]["message"])
        self.assert_original_trial(saved)

    def test_mixed_edits_and_invalid_values_never_change_anything(self):
        self.pending()
        for text in ("co_motion_tolerance_m=5mm speed_percent=20", "rise_tolerance_m=4mm tolerance=6mm",
                     "co_motion_tolerance_m=-1mm", "rise_tolerance_m=4mm effort_nm=0.1Nm",
                     "width_tol_m=1mm width_m=0mm", "contact_effort_nm=0Nm",
                     "contact_effort_nm=-0.1Nm", "width_tol_m=-0.5mm",
                     'execute once {"rise_tolerance_m":true}'):
            with self.subTest(text=text):
                job = self.reply(text)
                self.assertEqual(job["operator_update"]["decision"], "not_applied")
                self.assertEqual(job["manipulation"][self.path], self.stage)
                self.assert_original_trial(job)
                self.assertEqual(self.bench.frames, self.frames)

    def test_contact_review_is_bound_to_the_recorded_lift_without_changing_motion_policy(self):
        self.cell.config["feedback_monitor"] = {"width_tol_m": .001}
        self.pending()
        proposal = self.reply("夹爪闭合容差=0.9mm 接触力矩阈值=0.2N·m 试抬高度阈值=4mm")
        self.assertEqual(proposal["operator_update"]["decision"], "confirm")
        self.assertIn("width_tol_m=1 mm -> width_tol_m=0.9 mm", self.result.reason)
        self.assertIn("contact_effort_nm=adaptive -> contact_effort_nm=0.2 Nm", self.result.reason)
        self.assertIn("original measured load change", self.result.reason)
        self.assertNotIn("review_criteria", proposal["manipulation"][self.path])
        self.pause_and_reattach()
        saved = self.reply("confirm settings")
        self.assertEqual(saved["manipulation"][self.path]["review_criteria"],
                         dict(action_id=self.stage["lift"]["action_id"], width_tol_m=.0009,
                              contact_effort_nm=.2, rise_tolerance_m=.004, operator_confirmed=True))
        self.assertEqual(self.cell.config["feedback_monitor"], {"width_tol_m": .001})
        self.assertEqual(saved["grasp_baselines"], self.original["grasp_baselines"])
        self.assertEqual(self.bench.frames, self.frames)
        self.assert_original_trial(saved)
        self.pause_and_reattach()
        proposal = self.reply("co_motion_tolerance_m=5mm")
        self.assertEqual(proposal["operator_update"]["review_criteria"]["width_tol_m"], .0009)
        self.assertEqual(proposal["operator_update"]["review_criteria"]["contact_effort_nm"], .2)
        self.assertEqual(self.bench.frames, self.frames)

    def test_station_and_recorded_effort_minimums_are_rechecked_even_after_restart(self):
        base = dict(co_motion_tolerance_m=.003, rise_tolerance_m=.003, width_tol_m=.001)
        policy = dict(width_tol_m=.004)
        trial = dict(width_tol_m=.002)
        for floor in ("station", "trial", "dispatch"):
            with self.subTest(floor=floor):
                limits = dict(base, contact_effort_nm=.25 if floor == "dispatch" else None)
                current = dict(policy, contact_effort_nm=.25 if floor == "station" else None)
                state = dict(trial, threshold=.25 if floor == "trial" else None)
                stage = dict(lift_criteria=limits, review_criteria=dict(
                    action_id="verified", contact_effort_nm=.23, width_tol_m=.0009))
                with self.assertRaisesRegex(ValueError, "at least 0.25"):
                    review_limits(stage, "verified", current, state)
                stage["review_criteria"]["contact_effort_nm"] = .26
                report = review_limits(stage, "verified", current, state)
                self.assertEqual(report["width_tol_m"], {"original_m": .001, "effective_m": .0009})
                self.assertEqual(report["contact_effort_nm"]["effective_nm"], .26)
                self.assertEqual(report["contact_effort_nm"]["original_nm"], None if floor == "station" else .25)
                with self.assertRaises(ValueError):
                    review_limits(stage, "different", current, state)

    def test_fresh_review_applies_both_contact_parameters_without_replaying_motion(self):
        self.cell.config["feedback_monitor"] = {"width_tol_m": .001}
        self.pending()
        self.bench.width = .001
        self.reply("co_motion_tolerance_m=5mm width_tol_m=0.9mm contact_effort_nm=0.4Nm")
        pending = self.reply("confirm execute once")
        self.assertEqual(self.result.status, "WAITING_INPUT")
        self.assertIn("below_review_effort", self.result.reason)
        self.assertEqual(pending["grasp_baselines"]["left"]["recheck"], "lift_pending")
        self.assert_original_trial(pending)
        self.reply("contact_effort_nm=0.2Nm")
        restored = self.reply("confirm execute once")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assert_original_trial(restored)
        measurement = self.result.facts["probe_lift"]["measurement"]
        self.assertTrue(measurement["revalidated"])
        self.assertEqual(measurement["contact_check"]["closed_limit_m"], .0009)
        self.assertEqual(measurement["contact_check"]["contact_effort_nm"], .2)
        self.assertTrue(measurement["contact_check"]["adaptive"])
        self.assertEqual(measurement["review_limits"]["width_tol_m"],
                         dict(original_m=.001, effective_m=.0009))
        self.assertEqual(measurement["review_limits"]["contact_effort_nm"],
                         dict(original_nm=None, effective_nm=.2))

    def test_new_grasp_settings_are_step_local(self):
        self.cell.config["feedback_monitor"] = {"width_tol_m": .001}
        operator = self.session()
        job = {"task": {}, "facts": {}}
        for tool in ("probe_grasp", "pick_object", "pick_and_place"):
            step = dict(tool=tool, args=dict(target=RED, arm="left"))
            requested = dict(width_tol_m=.0009, contact_effort_nm=.2)
            proposal = apply_parameters(operator, job, step, "v1/0", requested, review=True)
            self.assertIn("width_tol_m=1 mm -> width_tol_m=0.9 mm", proposal["message"])
            self.assertNotIn("width_tol_m", step["args"])
            apply_parameters(operator, job, step, "v1/0", requested, review=True, confirmation=proposal)
            self.assertEqual(step["args"], dict(target=RED, arm="left", **requested))
        self.assertEqual(job["task"], {})
        self.assertEqual(self.cell.config["feedback_monitor"], {"width_tol_m": .001})
        self.assertEqual(self.bench.writes, [])
        step = dict(tool="move_l", args=dict(arm="left"))
        with self.assertRaisesRegex(ValueError, "does not accept width_tol_m"):
            apply_parameters(operator, job, step, "v1/0", dict(width_tol_m=.0008), review=True)

    def test_report_holding_is_a_whole_dedicated_reply(self):
        for text in ("confirm holding", "confirm holding again", "I confirm the object is held.",
                     "已确认抓取", "人工确认已抓住物体", "已确认抓住内存条", "再次确认抓取"):
            self.assertEqual(parse_command(text), dict(mode="report_holding", values={}))
        for text in ("do not confirm holding", "confirm holding?", "尚未确认抓取", "已确认抓取吗？",
                     "I confirm the object is held and move", "confirm holding speed_percent=30"):
            self.assertIsNone(parse_command(text), text)

    def test_contact_units_in_text_and_json(self):
        expected = dict(mode="edit", values=dict(width_tol_m=.0009, contact_effort_nm=.215))
        for text in ("width_tol_m=0.9mm contact_effort_nm=0.215Nm",
                     "夹爪开度容差=0.9毫米 接触力矩阈值=0.215N·m",
                     'set {"width_tol_m":"0.9mm","contact_effort_nm":"0.215N·m"}',
                     '{"width_tol_m":0.0009,"contact_effort_nm":0.215}'):
            self.assertEqual(parse_command(text), expected)
        for text in ("contact_effort_nm=1N", "夹爪开度容差=0.2Nm", "contact_effort_nm=0.3mm",
                     "开度容差=0.3mm width_tol_m=0.2mm", '{"width_tol_m":true}'):
            self.assertEqual(parse_command(text)["mode"], "error")

    def test_subsequent_changes_preserve_untouched_fields_and_current_values(self):
        self.pending()
        self.reply("co_motion_tolerance_m=5mm rise_tolerance_m=4mm")
        self.reply("confirm settings")
        queued = self.reply("co_motion_tolerance_m=2mm")
        self.assertEqual(queued["operator_update"]["changes"]["co_motion_tolerance_m"]["current"], .005)
        self.reply("discard changes")
        self.reply("co_motion_tolerance_m=3mm")
        job = self.reply("confirm settings")
        self.assertEqual(job["manipulation"][self.path]["review_criteria"],
                         dict(action_id=self.stage["lift"]["action_id"],
                              co_motion_tolerance_m=.003, rise_tolerance_m=.004))
        self.assert_original_trial(job)
        self.assertEqual(self.bench.frames, self.frames)

    def test_changed_review_between_proposal_and_confirmation_cannot_execute(self):
        self.pending()
        job = self.reply("co_motion_tolerance_m=5mm")
        saved = dict(action_id=self.stage["lift"]["action_id"], rise_tolerance_m=.002)
        job["manipulation"][self.path]["review_criteria"] = saved
        self.log.save(job)
        job = self.reply("confirm execute once")
        self.assertEqual(job["operator_update"]["decision"], "not_applied")
        self.assertEqual(job["manipulation"][self.path]["review_criteria"], saved)
        self.assertEqual(self.bench.frames, self.frames)

    def test_typed_recheck_does_not_accept_or_erase_a_proposal(self):
        self.pending()
        self.reply("co_motion_tolerance_m=5mm")
        self.pause_and_reattach()
        for command in ("recheck only", "recheck and continue"):
            waiting = self.reply(command)
            self.assertEqual(waiting["operator_update"]["decision"], "confirm")
            self.assertIn("discard changes", self.result.reason)
            self.assertEqual(self.bench.frames, self.frames)
            self.assertNotIn("review_criteria", waiting["manipulation"][self.path])
        self.pause_and_reattach()
        self.reply("confirm settings")
        saved = self.reply("Recheck & continue")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assert_original_trial(saved)

    def test_recheck_never_inherits_rejected_fields(self):
        self.pending()
        self.reply("rise_tolerance_m=4mm speed_percent=15")
        self.reply("co_motion_tolerance_m=5mm")
        self.reply("confirm settings")
        rejected = self.reply("co_motion_tolerance_m=2mm speed_percent=15")
        self.assertEqual(rejected["operator_update"]["decision"], "not_applied")
        self.pause_and_reattach()
        self.assertEqual(self.bench.frames, self.frames)
        saved = self.reply("recheck only")
        self.assertEqual(self.result.status, "SUCCEEDED", self.result.reason)
        self.assert_original_trial(saved)
        measured = self.result.facts["probe_lift"]["measurement"]
        self.assertEqual(measured["follow_check"]["tolerance_m"], .005)
        self.assertEqual(measured["rise_check"]["tolerance_m"], .003)

    def test_invalid_or_wrong_action_overrides_cannot_supply_parameters(self):
        self.assertEqual(validated_review_criteria({}, "lift"), {})
        for settings in (None, {}, {"action_id": "lift"}, dict(action_id="lift", speed_percent=1),
                         dict(action_id="other", co_motion_tolerance_m=.005),
                         dict(action_id="lift", rise_tolerance_m=False),
                         dict(action_id="lift", rise_tolerance_m=float("nan")),
                         dict(action_id="lift", rise_tolerance_m=-.003)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                validated_review_criteria({"review_criteria": settings}, "lift")

    def test_mismatched_recorded_lift_blocks_settings_confirmation(self):
        self.pending()
        job = self.reply("co_motion_tolerance_m=5mm")
        job["manipulation"][self.path]["lift"]["action_id"] = "another"
        self.log.save(job)
        job = self.reply("confirm execute once")
        self.assertEqual(job["operator_update"]["decision"], "not_applied")
        self.assertNotIn("review_criteria", job["manipulation"][self.path])
        self.assertEqual(self.bench.frames, self.frames)

    def test_legacy_trial_preserves_original_feedback_settings(self):
        self.pending()
        job = deepcopy(self.original)
        del job["manipulation"][self.path]["lift_criteria"]
        job["task"]["feedback_monitor"] = dict(co_motion_tolerance_m=.009)
        self.log.save(job)
        job = self.reply("co_motion_tolerance_m=5mm")
        # The original legacy tolerance came from the dispatched skill arguments.
        self.assertEqual(job["operator_update"]["changes"]["co_motion_tolerance_m"]["current"], .010)
        job = self.reply("confirm settings")
        self.assertNotIn("lift_criteria", job["manipulation"][self.path])
        self.assertEqual(self.bench.frames, self.frames)

    def test_named_tolerances_support_metric_units_and_whole_replies(self):
        expected = dict(mode="edit", values={"co_motion_tolerance_m": .005})
        for text in ("set co_motion_tolerance_m to 5 mm", "把共同运动阈值从3mm修改到5mm",
                     "co_motion_tolerance_m=0.005"):
            self.assertEqual(parse_command(text), expected)
        self.assertIsNone(parse_command("Should I change co_motion_tolerance_m to 5mm?"))
