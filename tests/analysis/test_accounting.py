"""Synthetic Critic regressions. No device work or online transports."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harness import Journal, critic
from harness.analysis.evaluation import trial_from_trace
from harness.review import complete, get_review, process, review_summary, _worker


def event(kind, t, **values):
    return dict(kind=kind, time=t, **values)


class CounterTests(unittest.TestCase):
    def test_usage_is_joined_by_request_id_and_omitted_on_missing_receipt(self):
        rows = [event("reasoning_request", 1, request_id="a", request_kind="main"),
                event("reasoning_request", 2, request_id="b", request_kind="repair"),
                event("reasoning_result", 3, request_id="b", outcome="error", error_type="TimeoutError"),
                event("reasoning_result", 4, request_id="a", usage={"input_tokens": 1, "output_tokens": 8}),
                event("result", 5, status="CANCELLED")]
        rows.insert(1, rows[0].copy())
        self.assertEqual(critic.analyze(rows)["metrics"]["request_failures"], {"TimeoutError": 1})
        self.assertNotIn("input_tokens", trial_from_trace(rows))
        rows[3]["usage"] = {"input_tokens": 4, "output_tokens": 3}
        trial = trial_from_trace(rows)
        self.assertEqual((trial["input_tokens"], trial["output_tokens"], trial["model_requests"]), (5, 11, 2))

    def test_failed_capture_delegation_with_call_ids_counts_one_attempt(self):
        rows = [event("tool", 1, call_id="child", parent_call_id="root", root_call_id="root",
                      name="capture", error="TimeoutError"),
                event("tool", 2, call_id="root", parent_call_id=None, root_call_id="root",
                      name="capture_keyframe", error="TimeoutError")]
        metrics = critic.analyze(rows)["metrics"]
        self.assertEqual((metrics["top_level_calls"], metrics["nested_calls"], metrics["captures"],
                          metrics["valid_exposures"]), (1, 1, 1, 0))

    def test_subcall_timings_partition_the_parent_span(self):
        rows = [event("start", 0),
                event("tool", 1, call_id="capture", parent_call_id="root", name="capture", elapsed_ms=1000),
                event("tool", 2, call_id="read", parent_call_id="root", name="measure", elapsed_ms=1000),
                event("tool", 3, call_id="root", parent_call_id=None, name="inspect", elapsed_ms=3000),
                event("result", 3, status="SUCCEEDED")]
        metrics = critic.analyze(rows)["metrics"]
        self.assertEqual((metrics["capture_ms"], metrics["nested_tool_ms"], metrics["root_tool_ms"],
                          metrics["tools_ms"]), (1000, 1000, 1000, 3000))

    def test_request_versions_parent_charges_and_capture_wrapper_have_distinct_counts(self):
        rows = [event("plan", i, version=i) for i in range(1, 65)]
        kinds = ["main"] * 40 + ["repair"] * 38 + ["diagnosis", "review"]
        rows += [event("reasoning_request", 100+i, request_kind=kind, request_id=str(i))
                 for i, kind in enumerate(kinds)]
        rows += [rows[-1].copy()]  # duplicate delivery record
        rows += [event("human_request", 200+i, count=min(i+1, 25), question=str(i)) for i in range(31)]
        for offset, names in enumerate((("capture", "capture_keyframe"), ("capture_keyframe", "capture"))):
            for child, name in enumerate(names):
                rows.append(event("tool", 250+offset, name=name, path="v1/1" if child else "v1/1.1",
                                  charged=True, operation_id="operation", output=dict(frame_id=str(offset))))
        rows += [event("tool", 253, name="measure", path="v1/2", charged=False, error="BudgetSpent: calls"),
                 event("result", 254, status="PAUSED")]
        metrics = critic.analyze(rows)["metrics"]
        self.assertEqual((metrics["plan_versions"], metrics["planning_rounds"], metrics["reasoning_requests"]),
                         (64, 40, 80))
        self.assertEqual((metrics["human_events"], metrics["human_charges"]), (31, 25))
        self.assertEqual((metrics["tool_events"], metrics["tool_charges"], metrics["top_level_calls"],
                          metrics["nested_calls"], metrics["logical_operations"]), (5, 4, 3, 2, 2))
        self.assertEqual((metrics["captures"], metrics["valid_exposures"]), (2, 2))
        self.assertIsNone(metrics["model_ms"])
        self.assertIsNone(metrics["success"])
        self.assertIsNone(metrics["elapsed_ms"])

    def test_overlapping_spans_and_wait_union_do_not_double_count(self):
        rows = [event("start", 0.), event("reasoning_request", 0., request_id="r", request_kind="main"),
                event("reasoning_result", 1., request_id="r", elapsed_ms=1000),
                event("tool", 2., name="child", elapsed_ms=1000),
                event("tool", 3., name="parent", elapsed_ms=2000),
                event("result", 3., status="WAITING_INPUT"), event("result", 4., status="PAUSED"),
                event("resume", 7.), event("advice", 8., matched=True),
                event("action", 8., receipt=dict(action_id="a", state="IN_FLIGHT", path="v1/2")),
                event("result", 9., status="RECONCILE"),
                event("motion_feedback", 10., state="COMPLETED", action_id="a"),
                event("tool", 11., name="move_l", elapsed_ms=3000),
                event("result", 11., status="SUCCEEDED")]
        metrics = critic.analyze(rows)["metrics"]
        self.assertEqual((metrics["wall_ms"], metrics["paused_ms"], metrics["human_ms"], metrics["active_ms"]),
                         (11000, 3000, 2000, 6000))
        self.assertEqual((metrics["model_ms"], metrics["tools_ms"], metrics["motion_ms"], metrics["reconcile_ms"]),
                         (1000, 3000, 1000, 1000))
        del rows[7]
        self.assertIsNone(critic.analyze(rows)["metrics"]["active_ms"])

    def test_early_rejection_and_later_completion_are_one_step_with_two_distinct_receipts(self):
        rows = [event("action", 1, receipt=dict(action_id="r", state="NOT_SENT", path="v64/2")),
                event("failure", 1.1, error="inter_arm_feedback:rear:moving",
                      origin=dict(path="v64/2", tool="move_l", action_id="r")),
                event("action", 2, receipt=dict(action_id="t", state="IN_FLIGHT", path="v64/2")),
                event("motion_feedback", 2.1, state="IN_FLIGHT", action_id="t", feedback={"gaps": ["moving"]}),
                event("result", 2.2, status="RECONCILE", reason="IN_FLIGHT action t"),
                event("motion_feedback", 3, action_id="t", state="COMPLETED"),
                event("result", 4, status="PAUSED")]
        report = critic.analyze(rows, checkpoint={"calls": 1232})
        self.assertEqual(report["metrics"]["tool_charges"], 1232)
        self.assertEqual(report["metrics"]["reconciliations"], 1)
        self.assertIsNone(report["final_blocker"])
        self.assertEqual(report["unresolved_errors"], [])
        step, = report["action_steps"]
        self.assertEqual(step["state"], "COMPLETED")
        self.assertEqual(step["attempts"], [dict(action_id="r", states=["NOT_SENT"]),
                                            dict(action_id="t", states=["IN_FLIGHT", "RECONCILE", "COMPLETED"])])
        self.assertEqual(report["metrics"]["not_sent"], 1)
        aggregate = critic.compare([rows, [event("result", 10, status="SUCCEEDED")]], [])
        self.assertEqual(aggregate["baseline"]["unfinished"], dict(PAUSED=1))
        self.assertEqual(aggregate["evaluation"]["unfinished"]["baseline"], dict(PAUSED=1))
        self.assertEqual(aggregate["baseline"]["success_rate"], 1)
        self.assertEqual(aggregate["evaluation"]["cohorts"][0]["groups"]["baseline"]["trials"], 1)

    def test_reported_holding_is_never_counted_as_a_measured_lift(self):
        rows = [event("tool", i, name="probe_lift", output=dict(held=True, physical_proof=False,
                receipt=dict(action_id="t", state="COMPLETED"))) for i in range(16)]
        metrics = critic.analyze(rows)["metrics"]
        self.assertEqual((metrics["trial_lifts"], metrics["reported_lifts"], metrics["verified_lifts"]), (1, 1, 0))
        self.assertEqual(review_summary(critic.analyze(rows))["metrics"]["reported_lifts"], 1)


class CriticAccountingTests(unittest.TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.session = SimpleNamespace(log=self.log)
        self.job = dict(id="x", cell="test", task=dict(goal="Read", budget=dict(include_review=True, requests=80)),
                        requests=80, calls=9, status="SUCCEEDED", reason="done", version=64, manifest={})
        self.log.create(self.job)

    def test_terminal_local_review_without_available_budget(self):
        model = Mock()
        complete(self.session, self.job, model)
        result = get_review(self.log, "x")
        model.assert_not_called()
        self.assertEqual(result["reason"], "model_budget_exhausted")
        self.assertEqual((result["all_model_requests"], result["critic_requests"]), (80, 0))
        self.assertEqual(result["local"]["metrics"]["tool_charges"], 9)

    def test_worker_does_not_drain_other_tasks_or_retry_its_own_request(self):
        model = Mock()
        with patch("harness.review.process", return_value=True) as submit:
            _worker(":memory:", "x", model)
        submit.assert_called_once()
        self.assertEqual(submit.call_args.args[1:], ("x", model))

    def test_terminal_online_claim_is_persisted_before_delivery_and_cannot_run_twice(self):
        self.job["requests"] = 79
        self.job["task"]["budget"]["review_requests"] = 1
        self.log.event("x", "failure", error="verification_failed")
        def remote(prompt, context):
            pending = get_review(self.log, "x")
            self.assertEqual(pending["accounting"][0]["outcome"], "delivery_unknown")
            self.assertEqual(pending["all_model_requests"], 80)
            return {"probes": [], "advice": []}
        model = Mock(side_effect=remote)
        complete(self.session, self.job, model)
        self.assertFalse(process(self.log, "x", model, force=True))
        result = get_review(self.log, "x")
        self.assertEqual(result["state"], "DONE")
        self.assertEqual(result["accounting"][0]["outcome"], "accepted")
        self.assertEqual((result["all_model_requests"], result["critic_requests"]), (80, 1))
        self.assertEqual(self.log.events("x")[-1]["kind"], "result")
