"""Task budget edits use local simulation and transient journals only."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.operator.operator_limits import apply_limits, is_budget
from harness.planner.progress import BudgetSpent, charge, charge_request, extend, limits, reasoning
from harness.resilience.recovery import repair_caps, repair_state, reserve_revision
from harness.review import _review_allowance


class OperatorLimits(unittest.TestCase):
    def save(self, job, **values):
        before = deepcopy(job)
        proposal = apply_limits(job, values, "auto", None)
        self.assertEqual(job, before)
        self.assertEqual((proposal["decision"], proposal["scope"]), ("confirm", "task"))
        result = apply_limits(job, values, "task", proposal)
        self.assertNotIn("decision", result)
        self.assertEqual(result["values"], values)

    def test_invalid_and_mixed_edits_never_apply_in_part(self):
        job = {"task": {}}
        self.assertTrue(is_budget({"threshold": .3, "recovery_tool": 6}))
        self.assertFalse(is_budget({"threshold": .3}))
        for value in (True, -1, 1.5, "3", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                apply_limits(job, {"max_rounds": 7, "max_tool_calls": value})
        for scope in ("once", "stage", "workcell", "step"):
            with self.assertRaises(ValueError):
                apply_limits(job, {"max_tool_calls": 8}, scope)
        with self.assertRaises(ValueError):
            apply_limits(job, {"max_rounds": 8, "threshold": .7})
        self.assertEqual(job, {"task": {}})

    def test_usage_or_price_change_invalidates_proposal(self):
        job = {"task": {}, "human": 1}
        values = {"max_human_requests": 3, "max_tool_calls": 90}
        proposed = apply_limits(job, values)
        charge(job, "calls")
        before = deepcopy(job)
        with self.assertRaisesRegex(ValueError, "changed"):
            apply_limits(job, values, confirmation=proposed)
        with self.assertRaisesRegex(ValueError, "changed"):
            apply_limits(job, dict(values, max_tool_calls=99), confirmation=apply_limits(job, values))
        self.assertEqual(job, before)
        with self.assertRaisesRegex(ValueError, "already used"):
            apply_limits(job, {"max_human_requests": 0})

    def test_main_rounds_stay_separate_from_explicit_paid_cap_and_repairs(self):
        job = {"task": {"budget": {"rounds": 2, "requests": 8}}}
        charge_request(job, "main")
        charge_request(job, "diagnosis")
        self.save(job, max_rounds=1)
        self.assertEqual(limits(job)["requests"], 8)
        with self.assertRaises(BudgetSpent) as error:
            charge_request(job, "main")
        self.assertEqual(error.exception.key, "rounds")
        charge_request(job, "repair")
        self.save(job, max_model_requests=4)
        self.assertEqual((limits(job)["rounds"], _review_allowance(job)), (1, 1))
        charge_request(job, "review")
        self.assertEqual((job["requests"], job["main_rounds"], _review_allowance(job)), (4, 1, 0))
        with self.assertRaises(BudgetSpent):
            charge_request(job, "repair")
        for key, value in (("max_rounds", 0), ("max_model_requests", 3)):
            with self.assertRaisesRegex(ValueError, "already used"):
                apply_limits(job, {key: value})

    def test_turning_implicit_credit_into_paid_cap_keeps_existing_counts(self):
        job = {"task": {}}
        charge_request(job, "repair")
        self.assertEqual(job["repair_credit"], 1)
        self.save(job, max_model_requests=2)
        self.assertEqual((job["repair_credit"], reasoning(job)["requests_limit"]), (1, 2))
        self.assertIsNone(reasoning(job)["rounds_limit"])
        charge_request(job, "repair")
        with self.assertRaises(BudgetSpent):
            charge_request(job, "repair")
        self.assertEqual((limits(job)["requests"], job["request_counts"]["repair"]), (2, 2))

    def test_category_limits_preserve_explicit_constraints_and_stage_balances(self):
        job = dict(task=dict(budget=dict(max_recoveries=7, recovery_limits=dict(vision=2))),
                   repairs=dict(geometry=dict(local=1, model=2)), image_delivery=dict(retries=2))
        for values in (dict(recovery_vision=3), dict(recovery_geometry=8),
                       dict(recovery_geometry=2), dict(recovery_tool=1)):
            with self.assertRaises(ValueError):
                apply_limits(job, values)
        self.save(job, recovery_vision=0, recovery_geometry=6, recovery_tool=2)
        self.assertEqual([repair_caps(job, stage)["total"] for stage in ("vision", "geometry", "tool")],
                         [0, 6, 2])
        self.assertEqual(job["repairs"]["geometry"], dict(local=1, model=2))
        self.assertEqual(job["image_delivery"]["retries"], 2)

    def test_confirmed_repair_allowance_is_not_recapped_by_the_default(self):
        job = dict(task=dict(budget=dict(rounds=1)))
        self.save(job, recovery_vision=7)
        for _ in range(17):
            charge_request(job, "repair")
        with self.assertRaises(BudgetSpent):
            charge_request(job, "repair")
        self.assertEqual(job["main_rounds"], 0)
        charge_request(job, "main")
        self.assertEqual(job["main_rounds"], 1)

    def test_unrelated_budget_edits_retain_extension_and_pending_repair(self):
        job = dict(task=dict(budget=dict(requests=4, calls=3)), exhausted="requests", pending_revision=True)
        extend(job, "calls")
        self.save(job, max_human_requests=2)
        self.assertEqual((limits(job)["calls"], job["exhausted"]), (11, "requests"))
        self.save(job, max_model_requests=6)
        self.assertNotIn("exhausted", job)
        self.assertTrue(job["pending_revision"])
        self.assertEqual(limits(job)["calls"], 11)


class OperatorLimitJournal(unittest.TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.log)

    def reply(self, result, text):
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, text))
        return ToolSession(self.cell, journal=self.log).follow(result.job_id, advisor=None, wait=False)

    def test_changed_stage_cap_survives_restart_without_refunding_an_older_incident(self):
        job = self.session._create(dict(goal="Inspect"))
        job["failure"] = dict(recovery_stage="tool", incident_id="older")
        for _ in range(5):
            self.assertTrue(reserve_revision(job, self.session.catalog))
        self.assertFalse(reserve_revision(job, self.session.catalog))
        repair_state(job, self.session.catalog, dict(recovery_stage="tool", incident_id="latest"))
        with self.assertRaisesRegex(ValueError, "already used"):
            apply_limits(job, {"recovery_tool": 4})
        values = {"recovery_tool": 7}
        proposal = apply_limits(job, values)
        self.log.save(job)
        job = self.log.load(job["id"])
        apply_limits(job, values, confirmation=proposal)
        self.log.save(job)
        job = self.log.load(job["id"])
        self.assertTrue(reserve_revision(job, self.session.catalog))
        self.assertTrue(reserve_revision(job, self.session.catalog))
        self.assertFalse(reserve_revision(job, self.session.catalog))
        self.assertEqual(job["recovery_incidents"]["older"]["used"]["model"], 7)
        self.assertEqual(job["recovery_incidents"]["latest"]["used"]["model"], 0)
        self.assertEqual(repair_caps(job, "vision")["total"], 5)

    def test_absolute_settings_still_require_explicit_confirmation_without_charging_human(self):
        result = self.session.run(dict(goal="Observe", steps=[dict(tool="measure")],
                                       verification={"id": "measured"}, budget=dict(human=0, calls=0)),
                                  advisor=None, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        original = self.log.load(result.job_id)
        self.assertTrue(original["budget_wait"])
        prompt = self.reply(result, "scope=task max_human_requests=2")
        self.assertEqual(self.log.load(result.job_id)["limits"], original["limits"])
        restored = self.reply(prompt, "confirm settings")
        self.assertIn("Settings saved", restored.reason)
        task = self.log.load(result.job_id)
        self.assertEqual((task.get("human", 0), task["limits"]["human"], task["limits"]["calls"]), (0, 2, 0))
        pending = self.reply(restored, "max_tool_calls=10")
        saved = self.reply(pending, "confirm settings")
        task = self.log.load(result.job_id)
        self.assertEqual((task.get("human", 0), task["limits"]["calls"], task.get("calls", 0)), (0, 10, 0))
        self.assertEqual(saved.status, "WAITING_INPUT")
        done = self.reply(saved, "/retry")
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertFalse(self.cell.backend.writes)

    def test_pause_while_held_preserves_human_budget_proposal_and_original_question(self):
        result = self.session.run(dict(goal="Observe", steps=[dict(tool="measure")],
                                       budget=dict(human=0, calls=20)), advisor=None, wait=False)
        original = self.log.load(result.job_id)
        proposal = self.reply(result, "max_human_requests=1")
        with patch("harness.supervision.Supervisor._input", return_value="/pause"):
            paused = self.session.follow(result.job_id, advisor=None, wait_for_reply=True)
        self.assertEqual(paused.status, "PAUSED")
        again = self.session.follow(result.job_id, advisor=None, wait=False, wait_for_reply=True)
        self.assertEqual(again, proposal)
        self.assertEqual(self.log.load(result.job_id).get("human", 0), 0)
        restored = self.reply(again, "confirm settings")
        self.assertEqual(restored.reason, original["deferred_question"])
        self.assertEqual(self.log.load(result.job_id)["human"], 1)
        self.assertFalse(self.cell.backend.writes)
