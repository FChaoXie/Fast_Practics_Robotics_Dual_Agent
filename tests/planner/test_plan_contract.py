"""R planning contract and round accounting without network or device I/O."""
from tests.replies import human_choice
from contextlib import closing
from unittest import TestCase
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.cell import Inventory
from harness.planner.planning import InvalidPlan, JsonModel, LocalPlanner, ModelPlanner, model_review
from harness.planner.progress import BudgetSpent, charge, estimate, extend, limits, reasoning


class PlanningContract(TestCase):
    def setUp(self):
        self.inventory = Inventory(*read_cell("sim"))
        self.specs = [{"name": "measure"}, {"name": "get_joints"}]
        self.outline = ["Use get_joints to read joint state", "Use measure to check for a valid depth reading on the target"]
        self.first = dict(probes=[], outline=self.outline, estimated_rounds=3,
                          steps=[{"tool": "get_joints"}, {"tool": "replan"}])

    def test_english_output_contract_covers_planning_recovery_assessment_and_reviews(self):
        from harness.review import _PROMPT
        task = {"goal": "Check the slot."}
        model = Mock(return_value=human_choice("Which slot?"))
        planner = ModelPlanner(model)
        for history in ({}, {"failure": {"step": {"target_id": "slot_A"}}},
                        {"completion": {"review_only": True}}):
            planner.plan(task, self.specs, self.inventory, history)
        model_review(model, {}, self.specs)
        self.assertEqual(model.call_count, 4)
        prompts = [call.args[0] for call in model.call_args_list]
        for prompt in [*prompts, _PROMPT]:
            self.assertEqual(prompt.count("English only"), 1)
            self.assertIn("question", prompt)
            self.assertIn("target_id", prompt)
        self.assertIn("same top-level target_id", prompts[1])
        self.assertEqual(model.call_args_list[1].args[1]["history"]["failure"]["step"]["target_id"], "slot_A")

    def test_first_executable_response_requires_tools_purposes_and_estimate(self):
        self.assertTrue(ModelPlanner(JsonModel()).require_plan)
        self.assertTrue(ModelPlanner(Mock()).require_plan)
        for change in ({"outline": []}, {"outline": ["Observe the part"]}, {"outline": ["Call measure"]},
                       {"outline": ["Use measure"]}, {"outline": ["Use measure_fake to obtain an observation"]},
                       {"outline": ["measure", "get_joints"]}, {"outline": ["Use unregistered for observations"]},
                       {"outline": [None]}, {"estimated_rounds": None},
                       {"estimated_rounds": 0}, {"estimated_rounds": True}):
            with self.subTest(change=change), self.assertRaises(InvalidPlan):
                planner = ModelPlanner(Mock(return_value={**self.first, **change}), require_plan=True)
                planner.plan({}, self.specs, self.inventory, {})

    def test_outline_can_reference_user_defined_unicode_tools(self):
        reply = dict(probes=[], estimated_rounds=1, outline=["Use measure_Δ to verify the dimensions"], steps=[{"tool": "measure_Δ"}])
        planner = ModelPlanner(Mock(return_value=reply), require_plan=True)
        self.assertEqual(planner.plan({}, [{"name": "measure_Δ"}], self.inventory, {}), reply)

    def test_question_and_local_recovery_are_not_new_global_plans(self):
        model = Mock(side_effect=[human_choice("Which part is the target?"),
                                  {"probes": [], "verification": {"id": "measured"}},
                                  {"probes": [], "steps": [{"tool": "measure"}]}])
        planner = ModelPlanner(model, require_plan=True)
        self.assertIn("question", planner.plan({}, self.specs, self.inventory, {}))
        history = {"completed": [{"tool": "get_joints"}], "previous": ["Local plan"]}
        self.assertIn("verification", planner.plan({}, self.specs, self.inventory, history))
        self.assertEqual(planner.plan({}, self.specs, self.inventory, history)["outline"], ["Local plan"])

    def test_poor_optional_outline_keeps_reference_and_revised_steps(self):
        reply = dict(probes=[], outline=["Retry"], steps=[{"tool": "measure"}])
        planner = ModelPlanner(Mock(return_value=reply))
        plan = planner.plan({}, self.specs, self.inventory, {"reference_outline": self.outline})
        self.assertEqual(plan["outline"], self.outline)
        self.assertEqual(plan["steps"], reply["steps"])

    def test_invalid_first_response_does_not_waive_estimate_during_repair(self):
        model = Mock(side_effect=[dict(probes=[], outline=self.outline, steps=[{"tool": "measure"}]), self.first])
        planner = ModelPlanner(model, require_plan=True)
        job = {"requests": 3, "task": {}}
        history = {"progress": reasoning(job)}
        with self.assertRaisesRegex(InvalidPlan, "estimated_rounds"):
            planner.plan({}, self.specs, self.inventory, history)
        estimate(job, planner.plan({}, self.specs, self.inventory, history))
        self.assertEqual(job["expected_rounds"], 3)
        self.assertTrue(reasoning(job)["estimate_locked"])

    def test_second_round_adjustment_is_bounded_without_dropping_steps(self):
        for prior, proposed, expected in ((1, 2, 2), (10, 8, 8), (11, 14, 14),
                                          (11, 15, 11), (11, 7, 11), (11, False, 11)):
            with self.subTest(prior=prior, proposed=proposed):
                job = {"requests": 2, "task": {}, "expected_rounds": prior}
                history = {"progress": reasoning(job), "reference_outline": self.outline}
                reply = dict(probes=[], estimated_rounds=proposed, steps=[{"tool": "measure"}])
                planner = ModelPlanner(Mock(return_value=reply), require_plan=True)
                plan = planner.plan({}, self.specs, self.inventory, history)
                self.assertEqual(plan["steps"], reply["steps"])
                self.assertEqual(plan.get("estimated_rounds", prior), expected)
                estimate(job, reply)
                self.assertEqual(job["expected_rounds"], expected)

    def test_first_outline_available_after_revision_and_round_three_estimate_frozen(self):
        model = Mock(side_effect=[
            self.first,
            dict(probes=[], outline=["Use get_end_pose to get the missing arm pose"], estimated_rounds=4,
                 steps=[{"tool": "get_end_pose"}, {"tool": "replan"}]),
            dict(probes=[], steps=[{"tool": "measure"}], estimated_rounds=9),
        ])
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=db, planner=ModelPlanner(model, require_plan=True))
            result = session.run_task(dict(goal="Check the joints and end effector, then measure the target depth.", verification={"id": "measured"}))
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            job = db.load(result.job_id)
            self.assertEqual(job["expected_rounds"], 4)
            self.assertEqual(job["estimated_at"], 2)
            self.assertEqual(job["reference_outline"], self.outline)
            for i, (prompt, context) in enumerate(call.args for call in model.call_args_list):
                self.assertIn("reference only", prompt)
                self.assertIn("geometric priors", prompt)
                self.assertIn("$seg.masks.0", prompt)
                history = context["history"]
                if i:
                    self.assertEqual(history["reference_outline"], self.outline)
                self.assertIn("adapt to evidence", history["progress"]["round_instruction"])
                self.assertEqual(history["progress"]["estimate_locked"], i == 2)
            plans = [e["plan"] for e in db.events(result.job_id) if e["kind"] == "plan"]
            self.assertNotIn("estimated_rounds", plans[-1])

    def test_no_dispatch_when_first_plan_is_incomplete(self):
        bad_plan = dict(probes=[dict(step_ref="move")], steps=[dict(step_id="move", tool="set_gripper_width", args={"width_m": .01})])
        with closing(Journal(":memory:")) as db, Workcell(*read_cell("sim")) as cell:
            planner = ModelPlanner(Mock(return_value=bad_plan), require_plan=True)
            session = ToolSession(cell, journal=db, planner=planner)
            result = session.run(dict(goal="Adjust the gripper"), wait=False)
            self.assertEqual(result.status, "WAITING_INPUT")
            self.assertFalse(result.actions)
            self.assertFalse(cell.backend.writes)

    def test_effect_resolution_ignores_unbound_preferences(self):
        task = dict(required_effects=["measure"], advice={"prefer": ["absent"]})
        specs = [dict(name="absent", effect="measure", bound=False),
                 dict(name="available", effect="measure", bound=True)]
        plan = LocalPlanner().plan(task, specs, self.inventory, {})
        self.assertEqual(plan["steps"][0]["tool"], "available")

    def test_legacy_effect_alias_is_scoped_to_its_provider(self):
        task = dict(required_effects=["probe_sim"], inputs={"probe_sim": {"arm": "left"}})
        specs = [dict(name="probe_contact", effect="contact_probe"),
                 dict(name="probe_sim", effect="contact_probe", effect_aliases=("probe_sim",))]
        plan = LocalPlanner().plan(task, specs, self.inventory, {})
        self.assertEqual(plan["steps"][0]["tool"], "probe_sim")
        self.assertEqual(plan["steps"][0]["args"], {"arm": "left"})
        specs[1]["bound"] = False
        self.assertFalse(LocalPlanner().plan(task, specs, self.inventory, {})["steps"])

    def test_overdue_estimate_escalates_without_creating_a_hard_round_cap(self):
        job = {"task": {"budget": {"requests": 15}}, "requests": 1}
        estimate(job, {"estimated_rounds": 2})
        for n, expected in ((1, "normal"), (2, "strict"), (5, "strict"), (15, "strict")):
            job["requests"] = n
            self.assertEqual(reasoning(job)["severity"], expected)
        job.update(expected_rounds=15, limits={"requests": None})
        for n, expected in ((5, "normal"), (6, "normal"), (15, "strict")):
            job["requests"] = n
            self.assertEqual(reasoning(job)["severity"], expected)

    def test_legacy_checkpoint_and_per_dimension_extension(self):
        job = {"task": {"budget": {"human": 0}}, "limits": {"requests": 7, "calls": 99}}
        with self.assertRaises(BudgetSpent):
            charge(job, "human")
        job["exhausted"] = "requests"
        extend(job, "human")
        self.assertEqual(job["exhausted"], "requests")
        charge(job, "human")
        self.assertEqual(limits(job), {"requests": 7, "calls": 99, "captures": None, "human": 1})

    def test_transport_respects_single_attempt_policy(self):
        model = JsonModel(api_key="offline-test", allow_transport_retry=False)
        with patch("harness.planning.urlopen", side_effect=TimeoutError) as send:
            with self.assertRaises(RuntimeError):
                model("offline", {})
            self.assertEqual(send.call_count, 1)
