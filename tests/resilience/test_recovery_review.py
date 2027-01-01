"""Observation review across objects, sensor permissions and operator scopes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from examples.pick_place_offline import Bench
from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.planning import ModelPlanner
from tests.resilience.test_recovery import FaultBench, jaw_steps
from tests.resilience.test_supervision import measurement


class GreenFixture(Bench):
    """Only the camera is biased. Green and blue channels are unrelated to the gripper."""

    def __init__(self):
        super().__init__()
        self.tcp[2, 3] = .4
        self.distorted = 3

    def call(self, device, operation, **kwargs):
        result = super().call(device, operation, **kwargs)
        if operation == "capture":
            result["rgb"] = result["rgb"][:, :, [1, 0, 2]]
            if len(self.writes) == 2 and self.distorted:
                self.distorted -= 1
                result["depth"][result["depth"] > 0] += .0042
        return result


class RecoveryReviewTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.library = Path(folder.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.config = read_cell("sim")

    def session(self, bench):
        return ToolSession(Workcell(*self.config, backend=bench), journal=self.log, library=self.library)

    def recover(self, upload):
        bench = GreenFixture()
        self.config[0]["reference_frame"] = "rear_base"
        args = dict(target=dict(lower=[0, 200, 0], upper=[50, 255, 50]), arm="rear",
                    camera="fixed", tolerance_m=.010)
        task = dict(goal="Lift the green sample and check the jaw opening",
                    constraints=dict(allow_image_upload=upload), budget=dict(calls=140),
                    verification=dict(id="all", rules=[
                        dict(id="grasp", value="$probe_lift", target=args["target"], arm="rear"),
                        dict(id="equals", value="$reading.width_m", target=.02)]),
                    steps=[dict(tool="probe_grasp", args=args),
                           dict(tool="probe_lift", args=dict(args, lift_m=.012, save=True,
                                                            co_motion_tolerance_m=.003)),
                           dict(tool="get_gripper_feedback", args=dict(arm="rear"), **{"as": "reading"})])
        first = self.session(bench).run_task(task)
        self.assertIn("Co-motion error 4.200 mm, tolerance 3 mm", first.reason)
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "execute"))
        model = Mock(return_value=dict(probes=[], advice="Check the depth reading again.", retry_observation=True,
                                       steps=[dict(tool="move_l")], held=False))
        session = self.session(bench)
        result = session.follow(first.job_id, advisor=ModelPlanner(model), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.actions, first.actions)
        self.assertEqual([op for op, _ in bench.writes], ["set_gripper_width", "move_l"])
        self.assertTrue(result.facts["probe_lift"]["held"])
        self.assertEqual(result.facts["probe_lift"]["target"], args["target"])
        self.assertTrue(result.facts["probe_lift"]["measurement"]["revalidated"])
        self.assertEqual(bench.frames, 8)
        self.assertFalse(session.recovery_frames)
        self.assertEqual(self.log.load(result.job_id)["request_counts"]["repair"], 1)
        model.assert_called_once()
        history = model.call_args.args[1]["history"]
        self.assertEqual(history["image_upload_allowed"], upload)
        self.assertEqual(history["failure"]["observation"]["follow_check"]["tolerance_m"], .003)
        self.assertEqual(history["before_lift"][0]["position_check"]["tolerance_m"], .010)
        self.assertEqual(history["actions"][0]["id"], first.actions[1]["id"])
        return history["images"]

    def test_distinct_target_recovers_then_continues_with_approved_images(self):
        frames = self.recover(True)
        self.assertEqual([item["phase"] for item in frames], ["before_lift", "initial", "latest"])
        self.assertEqual(len(set(item["id"] for item in frames)), 3)
        self.assertTrue(all("rgb" in item and "depth" not in item for item in frames))

    def test_disabled_image_upload_keeps_measurements_available(self):
        self.assertEqual(self.recover(False), [])

    def test_summary_after_lift_gets_live_evidence_from_the_same_trial(self):
        bench = GreenFixture()
        bench.distorted = 0
        args = dict(target=dict(lower=[0, 200, 0], upper=[50, 255, 50]),
                    arm="left", camera="fixed", tolerance_m=.003)
        task = dict(goal="Lift the green sample", budget=dict(calls=130),
                    verification=dict(id="grasp", arm="left", target=args["target"]),
                    steps=[dict(tool="probe_grasp", args=args),
                           dict(tool="probe_lift", args=dict(args, lift_m=.012)),
                           dict(tool="get_gripper_feedback", args=dict(arm="left")),
                           dict(tool="verify_grasp", args=dict(feedback="$get_gripper_feedback"))])
        advisor = Mock(spec=["plan"])
        result = self.session(bench).run(task, advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertTrue(result.facts["verify_grasp"]["held"])
        self.assertEqual(bench.frames, 5)
        self.assertEqual(len(result.actions), 2)
        advisor.plan.assert_not_called()

    def test_extend_resumes_review_without_replaying_operator_command(self):
        bench = FaultBench(*self.config)
        self.addCleanup(bench.close)
        bench.bad_frames = 3
        session = self.session(bench)
        first = session.run_task(dict(measurement(), budget=dict(requests=0)))
        reviewer = Mock(spec=["plan"])
        reviewer.plan.return_value = dict(probes=[], retry_observation=True)
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "execute once"))
        limited = session.follow(first.job_id, advisor=reviewer, wait=False)
        self.assertIn("requests budget exhausted", limited.reason)
        self.assertEqual(len(bench.reads), 3)
        reviewer.plan.assert_not_called()
        self.assertTrue(self.log.advise(first.job_id, limited.version, limited.question_id, "/extend"))
        result = self.session(bench).follow(first.job_id, advisor=reviewer, wait=False)
        reviewer.plan.assert_called_once()
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(bench.reads), 4)

    def test_failed_final_predicate_after_once_cannot_authorize_an_extra_command(self):
        bench = FaultBench(*self.config)
        self.addCleanup(bench.close)
        bench.unavailable.add("left")
        first = self.session(bench).run_task(dict(goal="Set one jaw width", steps=jaw_steps("left", .02)[:1],
            verification=dict(id="equals", value="$command.state", target="unmet")))
        self.assertEqual(first.actions[0]["state"], "NOT_SENT")
        bench.unavailable.clear()
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "execute once"))
        reviewer = Mock(spec=["plan"])
        reviewer.plan.return_value = dict(probes=[], steps=jaw_steps("rear", .03), retry_observation=True)
        result = self.session(bench).follow(first.job_id, advisor=reviewer, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual([arm for arm, _, _ in bench.writes], ["left"])
        reviewer.plan.assert_called_once()
        self.assertFalse(reviewer.plan.call_args.args[-1]["recovery_review"]["can_retry_observation"])
