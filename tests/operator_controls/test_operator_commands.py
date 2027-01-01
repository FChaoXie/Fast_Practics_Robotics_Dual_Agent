"""Versioned replies on a synthetic bench. No robot, model or camera connections."""
from tests.replies import human_choice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from examples.pick_place_offline import Bench, RED
from harness import Journal, ToolSession, Workcell, read_cell
from harness.operator.operator_commands import parse_command
from harness.planner.planning import ModelPlanner


class OperatorCommandTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name)
        self.log = Journal(self.library / "jobs.sqlite3")
        self.addCleanup(self.log.close)
        self.bench = Bench()
        self.bench.tcp[2, 3] = .4
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.advisor = Mock(spec=["plan"])
        self.advisor.plan.return_value = dict(probes=[], advice="Inspect the reported measurement.", retry_observation=False)

    def session(self, **opts):
        return ToolSession(self.cell, journal=self.log, library=self.library, **opts)

    def waiting(self, extra=()):
        args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.004)
        task = dict(goal="Check grasp", budget=dict(calls=120), steps=[
            dict(tool="probe_grasp", args=args),
            dict(tool="probe_lift", args=dict(args, tolerance_m=.003, speed_percent=30, lift_m=.012)),
            *extra], verification=dict(id="grasp", arm="left", target=RED))
        original = self.bench.call

        def miss(device, operation, **kwargs):
            if operation == "capture" and self.bench.frames == 2:
                self.bench.point[2] += .005566
            return original(device, operation, **kwargs)

        with patch.object(self.bench, "call", side_effect=miss):
            first = self.session().run_task(task)
        self.assertEqual(first.status, "WAITING_INPUT", first.reason)
        self.assertIn("object_not_at_gripper", first.reason)
        self.assertEqual(self.log.load(first.job_id)["position"], 1)
        return first

    def reply(self, prompt, text):
        self.assertTrue(self.log.advise(prompt.job_id, prompt.version, prompt.question_id, text))
        self.assertFalse(self.log.advise(prompt.job_id, prompt.version, prompt.question_id, text))
        return self.session().follow(prompt.job_id, advisor=self.advisor, wait=False)

    def test_command_grammar_does_not_execute_substrings_or_questions(self):
        for text in ("不要执行", "先不执行", "请问可以执行吗？", "Can we execute once?",
                     "Do not execute", "execute?", "I have checked the scene.", "/retry"):
            self.assertIsNone(parse_command(text), text)
        for text in ("执行", "已确认安全，执行", "execute", "Please execute", "确认执行", "confirm execute"):
            self.assertEqual(parse_command(text)["mode"], "execute")
        for text in ("执行一次", "execute once", "确认执行一次", "confirm execute once"):
            self.assertEqual(parse_command(text)["mode"], "once")
        self.assertEqual(parse_command("把抓取容差从4mm修改到5mm"), dict(mode="edit", values={"tolerance_m": .005}))
        for text in ("扩大阈值至4mm", "定位阈值=4毫米", "increase tolerance to 4 mm", "tolerance_m=.004"):
            self.assertEqual(parse_command(text), dict(mode="edit", values={"tolerance_m": .004}))
        for text in ("执行一次 camera=left_wrist tolerance=4mm", "camera=left_wrist, tolerance=4mm 并执行一次"):
            self.assertEqual(parse_command(text), dict(mode="once", values={"camera": "left_wrist", "tolerance_m": .004}))
        self.assertEqual(parse_command("速度阈值=0.01rad/s 力矩阈值=0.24N·m 执行速度=20%")["values"],
                         dict(max_speed_rad_s=.01, contact_effort_nm=.24, speed_percent=20))
        for text in ("tolerance=4", "tolerance=NaN", "speed_percent=50% speed_percent=5%",
                     "execute contact_effort_nm=3N", "tolerance=4mm really"):
            self.assertEqual(parse_command(text)["mode"], "error", text)

    def test_recheck_cannot_start_a_first_lift(self):
        state = self.waiting()
        self.bench.point[2] = .4
        for text in ("recheck and continue", "Recheck & continue", "Recheck only"):
            state = self.reply(state, text)
            self.assertEqual(state.status, "WAITING_INPUT", state.reason)
            self.assertIn("No lift will be started", state.reason)
            self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_direct_failure_tries_local_then_read_only_review_before_human(self):
        state = self.waiting()
        before = self.bench.frames
        result = self.reply(state, "执行")
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertIn("5.566 mm", result.reason)
        self.assertIn("3 mm", result.reason)
        self.assertIn("4 mm", result.reason)
        self.assertEqual(self.bench.frames, before+2)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_called_once()
        self.assertTrue(self.advisor.plan.call_args.args[-1]["recovery_review"]["read_only"])
        self.assertEqual([e["strategy"] for e in self.log.events(state.job_id) if e["kind"] == "recovery"],
                         ["local_refresh", "model_revision", "human"])
        saved = self.log.load(state.job_id)
        self.assertNotIn("operator_request", saved)
        self.assertNotIn("human_advice", saved)
        self.assertNotEqual(result.question_id, state.question_id)
        self.assertFalse(self.log.advise(state.job_id, state.version, state.question_id, "执行"))

    def test_edit_without_motion_then_one_scoped_step(self):
        state = self.waiting([dict(tool="replan")])
        frames = self.bench.frames
        updated = self.reply(state, "执行一次 camera=left_wrist tolerance=4mm speed_percent=15")
        self.assertEqual(updated.status, "WAITING_INPUT", updated.reason)
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(len(self.bench.writes), 1)
        saved = self.log.load(state.job_id)
        self.assertEqual(saved["operator_update"]["decision"], "confirm")
        self.assertNotIn("effective_m", saved["operator_update"])
        self.assertNotIn("operator_localization", saved)
        self.assertEqual(saved["steps"][1]["args"]["speed_percent"], 30)
        self.assertEqual(saved["steps"][1]["args"]["camera"], "fixed")
        self.assertEqual(saved["steps"][1]["args"]["tolerance_m"], .003)
        self.assertEqual(saved["grasp_baselines"]["left"]["tolerance_m"], .004)
        self.bench.point[2] = .4035
        # During the test lift the object must follow the jaws. No extra closure.
        self.bench.relative[2] = .0035
        result = self.reply(updated, "确认执行")
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual([n for n, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        self.assertEqual(self.bench.writes[-1][1]["speed_percent"], 15)
        self.assertEqual(self.bench.frames, frames+3)
        self.assertEqual(self.log.load(state.job_id)["position"], 2, result.reason)
        self.assertTrue(result.facts["probe_lift"]["held"])
        self.assertEqual(result.facts["probe_lift"]["camera"], "left_wrist")
        self.advisor.plan.assert_not_called()

    def test_operator_position_edit_overrides_both_old_distances_only(self):
        state = self.waiting()
        frames = self.bench.frames
        pending = self.reply(state, "执行一次 定位容差=5mm")
        self.assertEqual(self.bench.frames, frames)
        for text in ("3 mm", "original 4 mm", "5 mm"):
            self.assertIn(text, pending.reason)
        self.assertEqual(self.session().resume(state.job_id).question_id, pending.question_id)
        self.assertEqual(self.bench.frames, frames)
        result = self.reply(pending, "confirm execute once")
        self.assertIn("5.566 mm", result.reason)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(len(self.bench.writes), 1)
        saved = self.log.load(result.job_id)
        check = saved["failure"]["observation"]["position_check"]
        self.assertEqual(check["source"], "operator")
        self.assertEqual(check["original_tolerance_m"], .004)
        self.assertEqual(check["baseline_tolerance_m"], .005)
        self.assertEqual(check["tolerance_m"], .005)
        self.bench.point[2] = .40465
        self.bench.relative[2] = .00465
        result = self.reply(result, "确认执行")
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["probe_lift"]["measurement"]["position_check"]["tolerance_m"], .005)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        self.advisor.plan.assert_called_once()

    def test_operator_localization_does_not_change_co_motion(self):
        state = self.waiting()
        self.bench.point[2] = .40465
        self.bench.relative[2] = .0008
        pending = self.reply(state, "执行一次 tolerance=5mm")
        result = self.reply(pending, "确认执行一次")
        self.assertIn("object_did_not_follow", result.reason)
        self.assertIn("Co-motion error", result.reason)
        self.assertIn("tolerance 3 mm", result.reason)
        self.assertEqual(len(self.bench.writes), 2)
        self.assertIsNone(self.log.load(state.job_id)["failure"]["observation"]["held"])

    def test_replace_unconfirmed_settings_and_confirm_without_motion(self):
        state = self.waiting()
        frames = self.bench.frames
        pending = self.reply(state, "扩大阈值")
        self.assertIn("4 mm", pending.reason)
        revised = self.reply(pending, "把抓取容差从4mm修改到5mm")
        self.assertFalse(self.log.advise(pending.job_id, pending.version, pending.question_id, "确认执行一次"))
        self.assertNotIn("operator_localization", self.log.load(state.job_id))
        saved = self.reply(revised, "确认修改")
        job = self.log.load(state.job_id)
        self.assertEqual(job["operator_update"]["effective_m"], .005)
        self.assertEqual(job["operator_localization"]["tolerance_m"], .005)
        self.assertEqual(self.session().resume(state.job_id).question_id, saved.question_id)
        rejected = self.reply(saved, "扩大阈值")
        self.assertIn("not larger", rejected.reason)
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_unrelated_question_cannot_approve_a_proposal(self):
        state = self.waiting()
        pending = self.reply(state, "执行一次 tolerance=5mm")
        self.assertTrue(self.log.advise(state.job_id, pending.version, pending.question_id, "Which camera?"))
        planner = ModelPlanner(Mock(return_value=human_choice("Which one?")), require_plan=False)
        other = self.session().follow(state.job_id, advisor=planner, wait=False)
        self.assertNotIn("operator_update", planner.model.call_args.args[1]["history"])
        result = self.reply(other, "confirm")
        self.assertIn("no pending proposal", result.reason)
        self.assertNotIn("operator_localization", self.log.load(state.job_id))
        self.assertEqual(len(self.bench.writes), 1)

    def test_conflict_does_not_partially_edit_or_move(self):
        state = self.waiting()
        result = self.reply(state, "执行一次 camera=left_wrist tolerance=5mm speed_percent=120")
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertIn("speed_percent", result.reason)
        saved = self.log.load(state.job_id)
        self.assertEqual(saved["steps"][1]["args"]["camera"], "fixed")
        self.assertEqual(saved["steps"][1]["args"]["speed_percent"], 30)
        self.assertNotIn("operator_localization", saved)
        self.bench.point[2] = .4
        confirmation = self.reply(result, "确认执行")
        self.assertIn("speed_percent", confirmation.reason)
        self.assertEqual(len(self.bench.writes), 1)
        self.advisor.plan.assert_not_called()

    def test_nonblocking_resume_uses_the_same_command_path(self):
        state = self.waiting()
        self.assertTrue(self.log.advise(state.job_id, state.version, state.question_id, "execute once"))
        self.bench.point[2] = .4
        result = self.session().resume(state.job_id)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(self.bench.writes), 2)

    def test_latest_plain_instruction_reaches_planner_with_original_baseline(self):
        state = self.waiting()
        model = Mock(side_effect=[human_choice("What camera?"), human_choice("What next?")])
        planner = ModelPlanner(model, require_plan=False)
        for reply in ("Use the fixed camera.", "Use the left wrist camera instead."):
            self.assertTrue(self.log.advise(state.job_id, state.version, state.question_id, reply))
            state = self.session().follow(state.job_id, advisor=planner, wait=False)
            history = model.call_args.args[1]["history"]
            self.assertEqual(history["operator_instruction"], reply)
            self.assertEqual(history["grasp_baselines"]["left"]["tolerance_m"], .004)
        self.assertEqual(len(self.bench.writes), 1)
