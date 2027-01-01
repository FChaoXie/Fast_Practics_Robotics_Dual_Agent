"""Offline checkpoint projections, including old journals and resumed commands."""
from copy import deepcopy
import json
from unittest import TestCase

from harness.analysis import critic
from harness.analysis.report import render
from harness.planner.instruction_summary import summary
from harness.review import _context


class InstructionSummaryTests(TestCase):
    def test_bounded_history_keeps_receipts_without_replaying_instructions(self):
        ledger = {f"q/{i}": dict(question="q", text="Close again", scope="trial", status="completed",
                                  target="private target", receipt=dict(device="rear", tool="probe_grasp",
                                                                      receipt_id=f"a-{i}"))
                  for i in range(12)}
        ledger["q/12"] = deepcopy(ledger["q/11"])
        ledger["q/13"] = dict(question="q", scope="grasp", status="expired",
                              receipt=dict(kind="verified_release", device="rear", receipt_id="open",
                                           remaining="Stop before any insertion press."))
        ledger["q/14"] = dict(question="q", scope="task", status="active", text="Keep the policy")
        job = dict(instruction_state=ledger)
        before = deepcopy(job)
        result = summary(job)
        self.assertEqual(job, before)
        self.assertEqual(result["counts"], dict(completed=13, expired=1, active=1))
        self.assertEqual([row["receipt_id"] for row in result["completed"]], ["a-8", "a-9", "a-10", "a-11"])
        self.assertEqual(result["expired"], [dict(scope="grasp", kind="verified_release",
                                                  arm="rear", receipt_id="open")])
        self.assertEqual(result["remaining_clauses"], 1)
        for text in ("Close again", "private target", "Stop before", "Keep the policy"):
            self.assertNotIn(text, json.dumps(result))

    def test_search_and_unknown_effects_keep_their_actual_status(self):
        replies = [dict(id="s", status="unresolved", last_search=dict(gaps=["target_not_found", "RAW TEXT"])),
                   dict(id="t", status="applied"), dict(id="u", status="superseded"), dict(id="v", status="revoked")]
        ledger = {f"{key}/0": dict(scope="search", status="active") for key in ("s", "t", "u")}
        ledger["q/1"] = dict(status="pending", scope="trial", tool="probe_lift")
        ledger["q/2"] = dict(status="uncertain", scope="task")
        result = summary(dict(instruction_state=ledger, human_advice=replies))
        self.assertEqual(result["counts"], dict(unresolved=1, applied=1, superseded=1, revoked=1,
                                                pending=1, uncertain=1))
        self.assertEqual(result["unresolved"][0]["gaps"], ["target_not_found"])
        self.assertEqual(result["unresolved"][1]["tool"], "probe_lift")
        self.assertNotIn("completed", result)
        self.assertEqual(summary({}), {})

    def test_critic_joins_matched_answers_without_reissuing_their_original_text(self):
        original = "Repeat this action. Keep watching."
        job = dict(id="job", version=4, manifest={}, task=dict(goal="Finish"), status="SUCCEEDED",
                   human_advice=[dict(id="q", text=original, status="active")],
                   instruction_state={"q/0": dict(scope="trial", status="completed", text="Repeat this action.",
                                                  receipt=dict(kind="trial", receipt_id="a")),
                                      "q/1": dict(scope="task", status="active", text="Keep watching.")})
        events = [dict(kind="advice", question="q", text=original, matched=True, seq=14),
                  dict(kind="advice", question="q", text="Unmatched", matched=False, seq=15),
                  dict(kind="result", status="SUCCEEDED", seq=16)]
        before = deepcopy((job, events))
        report = critic.analyze(events, checkpoint=job)
        self.assertEqual(report["metrics"]["human_interventions"], 1)
        self.assertEqual(report["failure_chain"][0]["instruction_counts"], {"completed": 1, "active": 1})
        context = _context(job, events, report)
        self.assertEqual(context["report"]["instruction_summary"], summary(job))
        for text in ("Repeat this action", "Unmatched"):
            self.assertNotIn(text, json.dumps(context))
        self.assertIn(original, render(job, events, []))
        self.assertEqual((job, events), before)

    def test_lift_receipt_alone_leaves_visual_verification_unresolved(self):
        from harness.planner.advice import reconcile_advice

        job = dict(version=2, steps=[dict(tool="probe_lift")],
                   human_advice=[dict(id="q", version=1, status="active",
                                      text="Perform a test lift and verify co-motion.")])
        action = dict(id="lift", state="COMPLETED", path="v2/0.lift.1",
                      intent=dict(device="rear", operation="move_l"))
        reconcile_advice(job, [action])
        result = summary(job)
        self.assertEqual(result["counts"], {"uncertain": 1})
        self.assertEqual(result["unresolved"][0]["receipt_id"], "lift")
        self.assertEqual(result["unresolved"][0]["gaps"], ["missing_visual_co_motion"])
        self.assertNotIn("completed", result)

    def test_reused_observations_and_receipts_do_not_imply_extra_commands(self):
        receipt = dict(action_id="lift", path="v1/2", state="COMPLETED")
        output = dict(observation_id="observed", receipt=receipt)
        call = dict(kind="tool", name="probe_lift", root_call_id="call1", output=output)
        events = [dict(kind="action", receipt=receipt),
                  dict(kind="manipulation_evidence", observation_id="observed"), call, call,
                  dict(call, parent_call_id="call1", root_call_id="nested"),
                  dict(call, root_call_id="call2"), dict(call, root_call_id=None),
                  dict(kind="tool", name="probe_lift", output=dict(
                      lift_performed=False, receipt=dict(receipt, action_id="close")))]
        report = critic.analyze(events)
        audit = report["repetitions"]
        self.assertEqual((audit["reused_observation_ids"], audit["reused_receipt_ids"]), (1, 1))
        self.assertEqual([r["root_calls"] for r in audit["reuse_examples"]], [2, 2])
        self.assertEqual(audit["multiple_completion_paths"], 0)
        self.assertEqual(report["metrics"]["completed_actions"], 1)
        self.assertEqual(report["metrics"]["trial_lifts"], 1)
        # Tool outputs alone cannot certify that E actually issued either ID.
        unproven = critic.analyze(events[2:])["repetitions"]
        self.assertEqual((unproven["reused_observation_ids"], unproven["reused_receipt_ids"]), (0, 0))

    def test_multiple_completions_require_distinct_successful_receipts_at_one_path(self):
        def action(identity, state, path="v1/2"):
            return dict(kind="action", receipt=dict(action_id=identity, path=path, state=state))

        events = [action("rejected", "NOT_SENT"), action("approved", "IN_FLIGHT"),
                  dict(kind="motion_feedback", state="COMPLETED", action_id="approved"),
                  dict(kind="reconcile", outcome="COMPLETED", action_id="approved"),
                  action("other", "COMPLETED", "v1/3")]
        self.assertEqual(critic.analyze(events)["repetitions"]["multiple_completion_paths"], 0)
        events.append(action("distinct", "COMPLETED"))
        audit = critic.analyze(events)["repetitions"]
        self.assertEqual(audit["multiple_completion_paths"], 1)
        self.assertEqual(audit["completions"][0]["receipt_ids"], ["approved", "distinct"])
