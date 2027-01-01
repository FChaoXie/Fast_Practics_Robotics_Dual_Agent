"""End-to-end recovery against a stateful, fault-injecting simulation."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from harness.adapters.hardware import NotSent
from harness.adapters.synthetic import Sim
from harness.runtime.cell import Workcell, read_cell
from harness.runtime.journal import Journal
from harness.runtime.session import TaskRequest, ToolSession
from harness.registry.tools import build_catalog


class FaultBench(Sim):
    """Inject failures on either side of the simulated write boundary."""

    def __init__(self, config, calibration):
        super().__init__(config, calibration)
        self.lose_receipt = False
        self.unavailable = set()
        self.bad_frames = 0
        self.reads = []
        self.holding = None

    def call(self, device_id, operation, **args):
        if operation == "set_gripper_width" and device_id in self.unavailable:
            raise NotSent(f"{device_id} driver unavailable")
        if operation == "capture":
            self.reads.append(device_id)
            if self.bad_frames:
                self.bad_frames -= 1
                raise OSError("frame unavailable")
        result = super().call(device_id, operation, **args)
        if operation == "set_gripper_width" and self.lose_receipt:
            self.lose_receipt = False
            raise OSError("response lost after dispatch")
        if operation == "get_gripper_feedback" and self.holding is not None:
            result["held"] = self.holding
        return result


def jaw_steps(arm, width):
    return [
        {"tool": "set_gripper_width", "as": "command", "args": {"arm": arm, "width_m": width}},
        {"tool": "get_gripper_feedback", "as": "reading", "args": {"arm": arm}},
    ]


def width_task(arm="left", width=.016):
    return TaskRequest("Observe the gripper width after the command", steps=jaw_steps(arm, width),
                       verification={"id": "equals", "value": "$reading.width_m", "target": width})


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "jobs.sqlite3"
        self.log = Journal(self.path)
        self.addCleanup(lambda: self.log.close())
        config, calibration = read_cell("sim")
        self.bench = FaultBench(config, calibration)
        self.cell = Workcell(config, calibration, backend=self.bench)
        self.addCleanup(self.bench.close)

    def session(self, **options):
        return ToolSession(self.cell, journal=self.log, **options)

    def restart(self):
        # Persist the workcell state, drop all in-process job and plan state.
        self.log.close()
        self.log = Journal(self.path)
        return self.session()

    def test_lost_receipt_blocks_other_job_until_reconciled(self):
        self.bench.lose_receipt = True
        first = self.session().run_task(width_task())
        self.assertEqual(first.status, "RECONCILE")
        action, = first.actions
        self.assertEqual(action["state"], "UNKNOWN")
        self.assertEqual(self.bench.arms["left"]["width_m"], .016)
        session = self.restart()
        other = session.run_task(width_task("rear", .025))
        self.assertEqual(other.status, "RECONCILE")
        self.assertIn(first.job_id, other.reason)
        self.assertFalse(other.actions)
        self.assertEqual(session.resume(first.job_id).status, "RECONCILE")
        self.assertEqual(len(self.bench.writes), 1)
        self.log.reconcile(action["id"], "COMPLETED", "operator", "simulated controller log")
        resumed = self.restart().resume(first.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(resumed.facts["command"]["action_id"], action["id"])
        self.assertEqual(len(self.bench.writes), 1)
        next_job = self.session().resume(other.job_id)
        self.assertEqual(next_job.status, "SUCCEEDED", next_job.reason)
        self.assertEqual([arm for arm, _, _ in self.bench.writes], ["left", "rear"])

    def test_successful_width_command_and_failed_recapture_resume_at_read(self):
        self.bench.bad_frames = 1
        task = TaskRequest("Adjust the gripper width and observe the region again", steps=[
            jaw_steps("left", .02)[0],
            {"tool": "measure", "as": "observation", "args": {"camera": "fixed"}},
        ], verification={"id": "measured", "value": "$observation"})
        first = self.session().run_task(task)
        self.assertEqual(first.status, "WAITING_INPUT")
        self.assertIn("frame unavailable", first.reason)
        self.assertEqual(first.actions[0]["state"], "COMPLETED")
        self.assertNotIn("observation", first.facts)
        self.assertEqual(self.log.load(first.job_id)["position"], 1)
        resumed = self.restart().resume(first.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(resumed.facts["observation"]["camera"], "fixed")
        self.assertEqual(first.actions, resumed.actions)
        self.assertEqual(self.bench.reads, ["fixed", "fixed"])
        self.assertEqual(len(self.bench.writes), 1)

    def test_callback_and_human_advice_cannot_replace_object_evidence(self):
        task = TaskRequest("Confirm the object is securely grasped", verification={"id": "grasp"},
                           steps=[{"tool": "grasp_object", "args": {"arm": "left", "width_m": .016}}])
        for callback in (None, Mock(), Mock(side_effect=RuntimeError("panel offline"))):
            with self.subTest(callback=callback):
                self.bench.holding = None
                before = len(self.bench.writes)
                first = self.session(on_pause=callback).run_task(task)
                self.assertEqual(first.status, "WAITING_INPUT")
                self.assertIn("missing_grasp_observation", first.reason)
                self.assertEqual(first.actions[0]["state"], "COMPLETED")
                if callback is not None:
                    callback.assert_called_once_with(first)
                self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id,
                                                "The object is secure and the task is complete"))
                resumed = self.restart().resume(first.job_id)
                self.assertEqual(resumed.status, "WAITING_INPUT")
                self.assertIn("missing_grasp_observation", resumed.reason)
                self.assertEqual(first.actions, resumed.actions)
                self.assertFalse(self.log.advise(first.job_id, first.version, first.question_id,
                                                 "Late reply"))
                self.bench.holding = True
                verified = self.session().resume(first.job_id)
                self.assertEqual(verified.status, "SUCCEEDED", verified.reason)
                self.assertIs(verified.facts["grasp_object"]["held"], True)
                self.assertEqual(len(self.bench.writes) - before, 1)

    def test_negative_grasp_feedback_is_not_success(self):
        self.bench.holding = False
        task = width_task()
        task.verification = {"id": "grasp", "value": "$reading"}
        result = self.session().run_task(task)
        self.assertEqual(result.status, "REVIEW")
        self.assertIs(result.facts["reading"]["held"], False)
        self.assertEqual(result.actions[0]["state"], "COMPLETED")

    def test_nested_skill_restored_from_checkpoint_reuses_internal_write(self):
        definition = {
            "name": "adjust_and_capture", "effect": "photo_after_adjustment", "version": "1.2",
            "steps": [
                {"tool": "set_width", "as": "sent",
                 "args": {"arm": "$args.arm", "width_m": "$args.width_m"}},
                {"tool": "capture_after_move", "as": "shot",
                 "args": {"receipt": "$sent", "camera": "$args.camera"}},
            ],
            "outputs": {"action_id": "$sent.action_id", "frame_id": "$shot.frame.frame_id"},
        }
        catalog = build_catalog([definition])
        self.assertTrue(catalog.resolve("adjust_and_capture", self.cell.inventory)["writes"])
        task = TaskRequest("Adjust the gripper width and capture an image using a composite skill", steps=[
            {"tool": "adjust_and_capture", "as": "proof",
             "args": {"arm": "rear", "width_m": .026, "camera": "fixed"}}
        ], verification={"id": "present", "value": "$proof.frame_id"})
        self.bench.bad_frames = 1
        first = self.session(catalog=catalog).run_task(task)
        self.assertEqual(first.status, "WAITING_INPUT")
        self.assertNotIn("proof", first.facts)
        action, = first.actions
        self.assertEqual(action["intent"]["operation"], "set_gripper_width")
        self.assertEqual(action["intent"]["device"], "rear")
        session = self.restart()
        self.assertFalse(session.search("adjust_and_capture"))
        result = session.resume(first.job_id)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["proof"]["action_id"], action["id"])
        self.assertTrue(result.facts["proof"]["frame_id"])
        self.assertEqual(len(result.actions), 1)
        self.assertEqual(self.bench.reads, ["fixed", "fixed"])
        self.assertEqual(len(self.bench.writes), 1)
        self.assertFalse(session.search("adjust_and_capture"))

    def test_planner_revises_a_confirmed_unsent_action_on_another_arm(self):
        class Planner:
            def __init__(self):
                self.history = []

            def plan(self, task, specs, inventory, history):
                self.history.append(deepcopy(history))
                arm = "rear" if history["reason"] else "left"
                steps = jaw_steps(arm, .016)
                steps[0]["step_id"] = "adjust"
                return {"outline": [f"adjust {arm}", "measure width"], "steps": steps,
                        "probes": [{"step_ref": "adjust"}]}

        self.bench.unavailable.add("left")
        planner = Planner()
        result = self.session(planner=planner).run_task(width_task())
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.version, 2)
        self.assertEqual([a["state"] for a in result.actions], ["NOT_SENT", "COMPLETED"])
        self.assertEqual(result.facts["reading"]["arm"], "rear")
        self.assertEqual([arm for arm, _, _ in self.bench.writes], ["rear"])
        first, revised = planner.history
        self.assertFalse(first["actions"])
        self.assertIn("driver unavailable", revised["reason"])
        self.assertEqual(revised["previous"], ["adjust left", "measure width"])
        self.assertEqual(revised["actions"][0]["state"], "NOT_SENT")
        plans = [e["version"] for e in self.log.events(result.job_id) if e["kind"] == "plan"]
        self.assertEqual(plans, [1, 2])

    def test_planner_claim_cannot_create_grasp_evidence(self):
        # Literal model outputs never constitute a device observation.
        for evidence in ({"held": True}, {"held": True, "observation_id": "guessed-id"}):
            with self.subTest(evidence=evidence):
                task = TaskRequest("Confirm the grasp", verification={"id": "grasp"}, steps=[
                    {"tool": "verify_grasp",
                     "args": {"feedback": {"width_m": .016}, "evidence": evidence}}
                ])
                result = self.session().run_task(task)
                self.assertEqual(result.status, "REVIEW")
                self.assertIn("missing_grasp_observation", result.reason)
                self.assertFalse(result.actions)

    def test_positive_device_feedback_can_confirm_grasp_only_in_its_own_job(self):
        self.bench.holding = True
        task = TaskRequest("Check the grasp", verification={"id": "grasp"}, steps=[
            {"tool": "get_gripper_feedback", "args": {"arm": "rear"}}
        ])
        verified = self.session().run_task(task)
        self.assertEqual(verified.status, "SUCCEEDED", verified.reason)
        actual = verified.facts["get_gripper_feedback"]
        self.assertTrue(actual["observation_id"])
        self.assertIs(actual["held"], True)
        task.steps = [{"tool": "verify_grasp", "args": {"feedback": actual}}]
        stale = self.session().run_task(task)
        self.assertEqual(stale.status, "REVIEW")
        self.assertIn("missing_grasp_observation", stale.reason)

    def test_nested_grasp_with_missing_evidence_does_not_replan_or_reissue(self):
        class RepeatingPlanner:
            def plan(self, task, specs, inventory, history):
                return {"outline": ["grasp", "observe"], "steps": [
                    {"tool": "grasp_object", "step_id": "grasp", "args": {"arm": "left", "width_m": .018}}
                ], "probes": [] if "recovery_review" in history else [{"step_ref": "grasp"}]}

        planner = RepeatingPlanner()
        task = TaskRequest("Verify the grasp status", verification={"id": "grasp"}, budget={"replans": 3})
        result = self.session(planner=planner).run_task(task)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(len(self.bench.writes), 1)
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, "Continue verification"))
        self.bench.holding = True
        resumed = self.session(planner=planner).resume(result.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(result.version, resumed.version)
        self.assertEqual(result.actions, resumed.actions)
        self.assertEqual(len(self.bench.writes), 1)
