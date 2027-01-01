"""Chronological operator advice and budget-scoped read-only windows."""
from copy import deepcopy
from unittest import TestCase

from harness import Journal
from harness.planner.advice import active_advice, clauses, reconcile_advice
from harness.planner.instruction_budget import evaluate, hydrate


READ_ONLY = ("Please use the remaining 8 calls to perform useful read-only operations, such as "
             "target localization, visual inspection, depth measurement, and robot state verification.")
STATIONARY = "Keep both arms stationary during this process."
EXTEND = "Once the tool-call budget is exhausted, I will extend it so you can continue the task."


class BudgetInstructions(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.job = dict(id="task", cell="sim", version=29, question="q", status="WAITING_INPUT",
                        task=dict(goal="Move a sample"), calls=492, limits=dict(calls=500, human=5, requests=40),
                        fact_versions={"camera": 3}, grasp_baselines=dict(left=dict(action_id="closure")))
        self.row = dict(id="q", version=29, text=" ".join([READ_ONLY, STATIONARY, EXTEND]))

    def test_matching_advice_snapshots_the_scene_and_cursor_in_the_same_version(self):
        self.log.create(self.job)
        for job, state in (("task", "COMPLETED"), ("task", "NOT_SENT"), ("other", "COMPLETED")):
            with self.log.db:
                self.log.db.execute("INSERT INTO actions(id,cell,job,path,state,intent,details) "
                                    "VALUES(?,?,?,?,?,'{}','{}')", (job + state, "sim", job, state, state))
        self.assertFalse(self.log.advise("task", 28, "q", READ_ONLY))
        self.assertTrue(self.log.advise("task", 29, "q", self.row["text"]))
        rejected, matched = self.log.events("task")
        self.assertNotIn("issued", rejected)
        issued = matched["issued"]
        self.assertEqual(issued["epoch"], "otherCOMPLETED")
        self.assertEqual(issued["action_count"], 2)
        self.assertEqual(issued["version"], 29)
        self.assertEqual(issued["calls"], 492)
        self.assertEqual(issued["limits"]["calls"], 500)
        self.assertEqual(issued["fact_versions"], {"camera": 3})
        self.assertEqual(issued["grasps"], {"left": "closure"})
        self.assertEqual(self.log.load("task")["human_advice"][0]["issued"], issued)

    def test_reconcile_retires_only_the_matching_budget_and_keeps_independent_restrictions(self):
        self.log.create(self.job)
        original = self.row["text"] + " Do not move the left arm."
        self.assertTrue(self.log.advise("task", 29, "q", original))
        job = self.log.load("task")
        job.pop("advice")
        job.update(question="limit", version=30, calls=500, exhausted="calls")
        self.log.save(job)
        self.assertTrue(self.log.advise("task", 30, "limit", "/extend human=2"))
        job = self.log.load("task")
        reconcile_advice(job, [])
        self.assertEqual(active_advice(job)[0]["text"], EXTEND + " Do not move the left arm.")
        self.log.save(job)
        self.assertTrue(self.log.advise("task", 30, "limit", "/extend calls=100"))
        job = self.log.load("task")
        reconcile_advice(job, [])
        self.assertEqual(active_advice(job)[0]["text"], "Do not move the left arm.")
        self.assertNotIn("issued", active_advice(job)[0])
        self.assertEqual(job["human_advice"][0]["text"], original)
        self.assertEqual(job["instruction_state"]["q/1"]["status"], "expired")
        self.assertEqual(job["instruction_state"]["q/2"]["status"], "completed")

    def test_window_is_independent_of_rounds_and_other_budgets(self):
        self.row["issued"] = dict(calls=492, limits=dict(calls=500))
        self.job.update(version=61, calls=499, limits=dict(calls=500, requests=100, human=40))
        for part in clauses(self.row["text"]):
            self.assertEqual(evaluate(self.job, self.row, part)["status"], "active")
        self.job.update(calls=500)
        for part in (READ_ONLY, STATIONARY):
            result = evaluate(self.job, self.row, part)
            self.assertEqual(result["status"], "expired")
            self.assertEqual(result["receipt"]["end"], 500)
        self.assertEqual(evaluate(self.job, self.row, EXTEND)["status"], "active")
        self.job["limits"]["calls"] = 1000
        extension = evaluate(self.job, self.row, EXTEND)
        self.assertEqual(extension["status"], "completed")
        self.assertEqual(extension["receipt"]["previous"], 500)

    def test_only_bound_clauses_retire(self):
        self.job.update(calls=1001, limits=dict(calls=1500))
        for text in ("Keep both arms stationary.", "Do not move the left arm.",
                     "Use the remaining 8 calls for read-only work and never release.",
                     "I authorize you to extend the model request budget.",
                     "Do not release until I extend the tool-call budget."):
            self.assertIsNone(evaluate(self.job, self.row, text))
        self.assertIsNone(evaluate(self.job, dict(text="Check alignment. " + STATIONARY), STATIONARY))
        self.assertEqual(evaluate(self.job, self.row, READ_ONLY)["status"], "active")
        self.assertEqual(evaluate(self.job, self.row, EXTEND)["status"], "active")
        self.row["issued"] = dict(limits=dict(calls=1000), calls=992)
        self.assertEqual(evaluate(self.job, self.row, "剩余8次工具调用只做只读检查。")["status"], "expired")
        self.assertEqual(evaluate(self.job, self.row, "I authorize you to extend the tool-call budget.")["status"],
                         "completed")

    def test_replay_uses_only_matched_events_before_the_instruction(self):
        self.job.update(human_advice=[self.row], calls=1232, limits=dict(calls=1500))
        self.log.event("task", "extend", limits=dict(calls=500))
        self.log.event("task", "progress", calls=492)
        self.log.event("other", "extend", limits=dict(calls=2000))
        self.log.event("task", "advice", question="q", version=29, matched=False, text=self.row["text"])
        self.log.event("task", "advice", question="q", version=29, matched=True, text="Different instruction")
        self.log.event("task", "advice", question="q", version=28, matched=True, text=self.row["text"])
        hydrate(self.log, self.job)
        self.assertNotIn("issued", self.row)
        self.log.event("task", "advice", question="q", version=29, matched=True, text=self.row["text"])
        self.log.event("task", "progress", calls=500)
        self.log.event("task", "extend", limits=dict(human=10, calls=500))
        self.log.event("task", "extend", limits=dict(human=10, calls=1000))
        writes = self.log.db.total_changes
        hydrate(self.log, self.job)
        self.assertEqual(self.row["issued"]["limits"], dict(calls=500))
        self.assertEqual(self.row["issued"]["calls"], 492)
        self.assertEqual(self.log.db.total_changes, writes)
        frozen = deepcopy(self.job)
        hydrate(None, self.job)
        self.assertEqual(self.job, frozen)
