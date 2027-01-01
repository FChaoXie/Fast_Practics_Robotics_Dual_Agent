"""Physical adapters are never opened. All exposures and writes are synthetic."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from examples.pick_place_offline import Bench, RED, example_task
from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.execution import Invocation
from harness.grasp.grasp_recovery import closure_width, pending_close, review_limits
from harness.grasp.holding_reports import trial
from harness.grasp.manipulation import promote_report
from harness.planner.planning import ModelPlanner
from tests.adapters.test_piper_closed_loop import PiperBench


class PairedBench(Bench):
    narrow_on_close = False
    shifted = False

    def call(self, device, operation, **args):
        data = super().call(device, operation, **args)
        if operation == "capture":
            data["depth_device_frame_id"] = self.frames
        if self.attached and (operation == "move_l" or self.narrow_on_close):
            self.width = .001
            if self.shifted and operation == "move_l":
                self.point[0] += .008
        return data


class PiPERWindowBench(PiperBench):
    """Reflect the adapter's absence of an adaptive baseline on an explicit torque."""
    paired = True
    residual = .001

    def call(self, device, operation, **args):
        data = super().call(device, operation, **args)
        if operation == "set_gripper_width":
            self.width = self.residual
            if args.get("contact_effort_nm") is not None:
                data.pop("gripper_before", None)
        if operation == "capture" and self.paired:
            data["depth_device_frame_id"] = self.frames
        return data


class VisualGraspDecisions(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.bench = PairedBench()
        self.bench.tcp[2, 3] = .4
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.cell.config["feedback_monitor"] = dict(width_tol_m=.001)
        self.args = dict(arm="left", camera="fixed", target=RED, tolerance_m=.010)

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.library)

    def task(self, **overrides):
        lift = dict(self.args, lift_m=.012, co_motion_tolerance_m=.003, rise_tolerance_m=.003)
        lift.update(overrides)
        return dict(goal="Inspect the sample", budget=dict(calls=220), steps=[
            dict(tool="probe_grasp", args=self.args), dict(tool="probe_lift", args=lift)],
            verification=dict(id="grasp", arm="left", target=RED))

    def pending(self):
        self.cell.config["feedback_monitor"]["lift_observation_frames"] = 2
        result = self.session().run_task(self.task())
        self.assertIn("ambiguous_grasp", result.reason)
        job = self.log.load(result.job_id)
        binding = trial(self.session(), job)
        self.assertTrue(binding)
        return job, binding

    def test_consistent_visual_motion_resolves_narrow_contact_without_another_lift(self):
        result = self.session().run_task(self.task())
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        proof = result.facts["probe_lift"]
        self.assertEqual(proof["holding_source"], "vision")
        self.assertEqual(proof["measurement"]["contact_uncertainty"], ["ambiguous_grasp"])
        self.assertEqual(proof["measurement"]["grasp_assessment"]["samples"], 3)
        decision = self.log.load(result.job_id)["holding_decisions"]["left"]
        self.assertTrue(decision["physical_proof"])
        self.assertEqual(decision["source"], "vision")
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])

    def test_redundant_holding_read_reuses_same_token_until_scene_changes(self):
        result = self.session().run_task(self.task())
        job = self.log.load(result.job_id)
        frames = self.bench.frames
        again = Invocation(self.session(), job, "v1/2").invoke(
            "check_holding", dict(arm="left", target=RED, camera="fixed"))
        self.assertEqual(again["observation_id"], result.facts["probe_lift"]["observation_id"])
        self.assertEqual(self.bench.frames, frames)
        self.assertEqual(len(self.bench.writes), 2)

    def test_report_uses_measured_series_and_can_resume_through_placement(self):
        job, binding = self.pending()
        session = self.session()
        reads, writes = self.bench.frames, len(self.bench.writes)
        proof = promote_report(session, job, binding, "operator")
        self.assertTrue(proof["held"])
        self.log.save(job)
        job = self.log.load(job["id"])
        resumed = Invocation(self.session(), job, binding["path"]).invoke("probe_lift", job["steps"][1]["args"])
        self.assertEqual(resumed["observation_id"], proof["observation_id"])
        self.assertEqual((self.bench.frames, len(self.bench.writes)), (reads, writes))
        placed = Invocation(self.session(), job, "v1/2").invoke(
            "place_object", dict(self.args, destination=[.015, .006, .4], approach_m=.04))
        self.assertTrue(placed["placed"])
        self.assertEqual([op for op, _ in self.bench.writes[writes:]],
                         ["move_l", "move_l", "set_gripper_width", "move_l"])

    def test_reported_grasp_continues_exact_step_or_nested_skill_without_repetition(self):
        def review(prompt, payload):
            frame = payload["history"]["failure"]["observation"]["frame_id"]
            return dict(probes=[], visual_grasp="held", frame_id=frame, retry_observation=True)

        self.cell.config["feedback_monitor"]["lift_observation_frames"] = 2
        for nested in (False, True):
            for source in ("operator", "model"):
                with self.subTest(nested=nested, source=source):
                    self.bench = self.cell.backend = PairedBench()
                    self.bench.tcp[2, 3] = .4
                    task = example_task() if nested else self.task()
                    task.update(budget={"calls": 300}, constraints=dict(allow_image_upload=True))
                    result = self.session().run_task(task)
                    self.assertIn("ambiguous_grasp", result.reason)
                    frames, writes = self.bench.frames, list(self.bench.writes)
                    model = Mock(side_effect=review)
                    if source == "operator":
                        replies = ["confirm holding", "confirm holding"]
                        planner = None
                    else:
                        replies = ["recheck and continue"]
                        planner = ModelPlanner(model)
                    for reply in replies:
                        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, reply))
                        result = self.session().follow(result.job_id, wait=False, advisor=planner)
                    self.assertEqual(result.status, "SUCCEEDED", result.reason)
                    self.assertEqual(model.call_count, int(source == "model"))
                    confirmations = [e for e in self.log.events(result.job_id) if e["kind"] == "holding_report"]
                    self.assertEqual(len(confirmations), 1)
                    self.assertTrue(confirmations[0]["physical_proof"])
                    self.assertEqual(confirmations[0]["source"], source)
                    self.assertEqual(self.bench.writes[:len(writes)], writes)
                    self.assertEqual([op for op, _ in self.bench.writes[len(writes):]],
                                     ["move_l", "move_l", "set_gripper_width", "move_l"] if nested else [])
                    if not nested:
                        # Two two-frame local attempts before R. No additional
                        # exposure after a human or R has resolved the trial.
                        self.assertEqual(self.bench.frames - frames, 4 if source == "model" else 0)

    def test_changed_settings_or_later_fault_cannot_promote_previous_frames(self):
        job, binding = self.pending()
        changed = deepcopy(job)
        changed["manipulation"][binding["path"]]["review_criteria"] = dict(
            action_id=binding["action_id"], width_tol_m=.002)
        self.assertIsNone(promote_report(self.session(), changed, binding, "model"))
        self.bench.effort = self.bench.width = 0.
        Invocation(self.session(), job, "read").invoke("get_gripper_feedback", {"arm": "left"})
        self.assertIsNone(promote_report(self.session(), job, binding, "operator"))
        self.assertNotIn("lift", job["grasp_baselines"]["left"])
        self.assertEqual(len(self.bench.writes), 2)

    def test_contradictory_vision_prevents_promotion(self):
        self.bench.shifted = True
        job, binding = self.pending()
        self.assertEqual(job["manipulation"][binding["path"]]["latest_assessment"]["assessment"], "contradicted")
        self.assertIsNone(promote_report(self.session(), job, binding, "model"))

    def test_short_lift_has_independent_minimum(self):
        result = self.session().run_task(self.task(lift_m=.003, tolerance_m=.005, rise_tolerance_m=.005))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        rise = result.facts["probe_lift"]["measurement"]["rise_check"]
        self.assertEqual(rise["minimum_rise_m"], .0015)
        self.assertEqual(rise["tolerance_m"], .005)

    def test_contradictory_minimum_fails_before_dispatch(self):
        result = self.session().run_task(self.task(minimum_rise_m=.012))
        self.assertIn("minimum_rise_m", result.reason)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width"])

    def test_model_can_acknowledge_an_ambiguous_close_without_a_probe_lift(self):
        self.bench.narrow_on_close = True
        task = dict(self.task(), constraints=dict(allow_image_upload=True))
        first = self.session().run_task(task)
        def review(prompt, payload):
            frame = payload["history"]["failure"]["observation"]["frame_id"]
            return dict(probes=[], visual_grasp="held", frame_id=frame, retry_observation=True)
        model = Mock(side_effect=review)
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "execute once"))
        result = self.session().follow(first.job_id, wait=False, advisor=ModelPlanner(model))
        report = self.log.load(first.job_id)["holding_report"]
        self.assertEqual((report["phase"], report["source"], report["physical_proof"]), ("close", "model", False))
        self.assertEqual(result.actions, first.actions)
        model.assert_called_once()

    def test_first_ambiguous_closure_can_be_remeasured_without_reclosing(self):
        self.bench.narrow_on_close = True
        task = self.task()
        result = self.session().run_task(task)
        self.assertIn("ambiguous_grasp", result.reason)
        job = self.log.load(result.job_id)
        binding = pending_close(self.session(), job)
        self.assertEqual(binding["phase"], "close")
        state = job["grasp_baselines"]["left"]
        self.assertNotIn("candidate", state)
        self.assertIsNone(promote_report(self.session(), job, binding, "operator"))
        old_frames = self.bench.frames
        for command in ("width_tol_m=0.9mm", "confirm settings", "execute once"):
            self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, command))
            result = self.session().follow(result.job_id, wait=False, advisor=None)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        candidate = result.facts["probe_grasp"]
        self.assertTrue(candidate["candidate"], candidate.get("gaps"))
        self.assertIsNone(candidate["held"])
        self.assertEqual(self.bench.frames - old_frames, 2)
        self.assertEqual(len(self.bench.writes), 1)

    def test_confirmed_contact_review_replaces_old_empirical_minimum(self):
        original = dict(width_tol_m=.001, contact_effort_nm=.4, co_motion_tolerance_m=.002,
                        rise_tolerance_m=.003, minimum_rise_m=.001, lift_m=.01)
        review = dict(action_id="lift", contact_effort_nm=.2, operator_confirmed=True)
        limits = review_limits(dict(lift_criteria=original, review_criteria=review), "lift",
                               dict(contact_effort_nm=.5), dict(threshold=.3))
        self.assertEqual(limits["contact_effort_nm"], dict(effective_nm=.2, original_nm=.4))
        edit = dict(close_id="close", contact_effort_nm=.2, operator_confirmed=True)
        self.assertEqual(closure_width(dict(action_id="close", width_review=edit), dict(width_tol_m=.001)), .001)

    def test_first_close_review_uses_confirmed_minimum_without_rewriting_receipt(self):
        self.cell.config["feedback_monitor"]["contact_effort_nm"] = .4
        result = self.session().run_task(self.task())
        self.assertIn("insufficient_gripper_effort", result.reason)
        original = result.actions
        for text in ("contact_effort_nm=0.2Nm", "confirm settings", "execute once"):
            self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, text))
            result = self.session().follow(result.job_id, wait=False, advisor=None)
        self.assertEqual(result.actions, original)
        self.assertEqual(len(self.bench.writes), 1)
        candidate = result.facts["probe_grasp"]
        self.assertTrue(candidate["candidate"])
        self.assertEqual(candidate["measurement"]["contact_check"]["contact_effort_nm"], .2)
        self.assertEqual(self.cell.config["feedback_monitor"]["contact_effort_nm"], .4)

    def test_piper_target_window_uses_one_consistent_receipt_rule(self):
        for paired, residual in ((True, .001), (False, .001), (True, 0.)):
            with self.subTest(paired=paired, residual=residual):
                bench = PiPERWindowBench()
                self.cell = Workcell(*read_cell("piper"), backend=bench)
                bench.attach(self.cell)
                bench.paired, bench.residual = paired, residual
                self.args.update(tolerance_m=.003, grasp_offset_m=[0., 0., .025])
                task = self.task()
                task["steps"][0]["args"] = dict(self.args, contact_effort_nm=.2, width_tol_m=.0009)
                result = self.session().run_task(task)
                self.assertEqual(result.actions[0]["details"]["feedback"]["closure"], "target_reached")
                if residual:
                    self.assertEqual(result.status, "SUCCEEDED", result.reason)
                    self.assertTrue(result.facts["probe_lift"]["held"])
                    self.assertEqual(len(bench.writes), 2)
                else:
                    self.assertNotEqual(result.status, "SUCCEEDED")
                    self.assertEqual(len(bench.writes), 1)
