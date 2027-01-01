"""Completion and acquisition barriers on one in-memory simulation and journal."""
import unittest
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.cell import ROOT, read_json
from harness.validation.completion import prerequisites
from harness.planner.planning import ModelPlanner


def motion(arm, dx=.001):
    return dict(tool="move_relative", args=dict(arm=arm, delta_m=[dx, 0, 0]))


def jaw(width):
    return dict(tool="set_gripper_width", args=dict(arm="operator", width_m=width))


class CompletionLineageTests(unittest.TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        config, calibration = read_cell("sim")
        config["aliases"] = dict(operator="rear", observer="left")
        self.cell = Workcell(config, calibration)
        self.addCleanup(self.cell.backend.close)
        self.task = read_json(ROOT / "examples" / "install_ram_slot4.json")

    def assess(self, task, sequence, *, same_frame=False):
        # An optimistic reviewer cannot manufacture the missing receipts or
        # increase the number of actual exposures by mentioning an alias.
        commands = [dict(step, step_id=f"operation-{i}") for i, step in enumerate(sequence)]
        steps = [*commands, {"tool": "capture", "as": "a"},
                 {"tool": "inspect_image", "as": "first", "args": {"image": "$a"}}]
        if not same_frame:
            steps.append({"tool": "capture", "as": "b"})
        steps.append({"tool": "inspect_image", "as": "last_image",
                      "args": {"image": "$a" if same_frame else "$b"}})

        def reply(prompt, context):
            review = context["history"]["completion"]
            if not review["review_only"]:
                return dict(probes=[dict(step_ref=row["step_id"]) for row in commands], steps=steps)
            return dict(probes=[], assessment=dict(success=True, checks=[
                dict(criterion=i, satisfied=True, evidence=["$first", "$last_image"], reason="Visible.")
                for i in range(len(review["criteria"]))]))

        model = ModelPlanner(Mock(side_effect=reply), require_plan=False)
        return ToolSession(self.cell, journal=self.db, planner=model).run_task(task)

    def test_observer_cannot_complete_assembly_even_with_positive_visual_review(self):
        for task in (dict(goal=self.task["goal"]), self.task):
            result = self.assess(task, [motion("observer")], same_frame=True)
            self.assertEqual(result.status, "REVIEW", result.reason)
            self.assertIn("missing_required_action", result.reason)
            self.assertEqual(result.actions[0]["intent"]["device"], "left")

    def test_task_requires_separate_effects_on_the_right_actor_in_order(self):
        for sequence in ([jaw(.01), motion("operator"), jaw(.04), motion("operator")],
                         [jaw(.01), motion("operator"), motion("observer"), jaw(.04), motion("operator")],
                         [jaw(.01), motion("operator"), motion("operator"), jaw(.005), motion("operator")]):
            result = self.assess(self.task, sequence)
            self.assertEqual(result.status, "REVIEW", result.reason)
            self.assertIn("missing_required_action", result.reason)

    def test_completed_action_sequence_still_needs_distinct_final_exposures(self):
        sequence = [jaw(.01), motion("operator"), motion("operator"), jaw(.04), motion("operator")]
        duplicate = self.assess(self.task, sequence, same_frame=True)
        self.assertEqual(duplicate.status, "REVIEW", duplicate.reason)
        self.assertIn("insufficient_final_images:1/2", duplicate.reason)
        result = self.assess(self.task, sequence)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        trace = self.db.load(result.job_id)["process_evidence"]
        self.assertEqual([row["action_id"] for row in trace], [row["id"] for row in result.actions])

    def test_other_tasks_can_use_explicit_actors_and_custom_operations(self):
        task = dict(goal="Record the sample.", constraints=dict(required_actions=[
            dict(arm="fixture", operation="sample")]))
        job = dict(task=task)
        record = dict(id="sample1", intent=dict(device="fixture", operation="sample"))
        for state in ("IN_FLIGHT", "PARTIAL", "NOT_SENT", "UNKNOWN"):
            self.assertIn("missing_required_action", prerequisites(job, [dict(record, state=state)])[0])
        self.assertEqual(prerequisites(job, [dict(record, state="COMPLETED")]), [])
        task["constraints"]["required_actions"][0]["typo"] = True
        self.assertIn("invalid_required_action", prerequisites(job, [dict(record, state="COMPLETED")])[0])

    def _intervene(self):
        ToolSession(self.cell, journal=self.db).call_tool("set_gripper_width", arm="left", width_m=.02)

    def _read(self):
        return ToolSession(self.cell, journal=self.db).run_task(dict(
            goal="Read the current width.",
            steps=[{"tool": "get_gripper_feedback", "as": "jaw", "args": {"arm": "left"}}],
            verification=dict(id="near", value="$jaw.width_m", target=.04, atol=.001)))

    def test_cross_job_write_while_observation_is_being_read(self):
        original = self.cell.backend.call

        def interleaved(device, operation, **args):
            sample = original(device, operation, **args)
            if operation == "get_gripper_feedback":
                self._intervene()
            return sample

        with patch.object(self.cell.backend, "call", side_effect=interleaved):
            result = self._read()
        self.assertIn("stale_observation", result.reason)
        self.assertNotIn("jaw", result.facts)
        self.assertEqual(self.cell.backend.arms["left"]["width_m"], .02)

    def test_cross_job_write_after_observation_before_fact_publication(self):
        original = self.db.event

        def interleaved(job, kind, **fields):
            if kind == "tool" and fields.get("name") == "get_gripper_feedback":
                self._intervene()
            return original(job, kind, **fields)

        with patch.object(self.db, "event", side_effect=interleaved):
            result = self._read()
        self.assertIn("stale_final_observation", result.reason)
        saved = self.db.load(result.job_id)
        self.assertIsNone(saved["fact_nodes"]["jaw"]["epoch"])
        self.assertNotIn("jaw", saved["observation_sources"])
