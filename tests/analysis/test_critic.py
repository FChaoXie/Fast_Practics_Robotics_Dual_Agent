import json
import sqlite3
import tempfile
import unittest

from harness import critic


def trajectory(status="SUCCEEDED"):
    return [
        {"kind": "plan", "time": 1.0},
        {"kind": "tool", "name": "capture", "version": "1", "output": {"rgb": "RAW"}},
        {"kind": "tool", "name": "measure", "version": "1",
         "output": {"camera": "bad", "gaps": ["missing_depth"]}},
        {"kind": "recovery", "reason": "missing_depth", "camera": "bad"},
        {"kind": "tool", "name": "capture", "version": "1", "output": {"camera": "other"}},
        {"kind": "tool", "name": "measure", "version": "1", "output": {"gaps": []}},
        {"kind": "tool", "name": "check_quality", "version": "1", "output": {"ok": True}},
        {"kind": "result", "status": status, "time": 1.25},
    ]


class AnalysisTests(unittest.TestCase):
    def test_count_legacy_repeats_without_double_counting_their_cache_event(self):
        events = [dict(kind="failure", same_error=1, error="missing"),
                  dict(kind="failure", same_error=2, error="missing"),
                  dict(kind="repeated_failure", name="test", reason="invalid"),
                  dict(kind="failure", same_error=3, error="invalid"),
                  dict(kind="result", status="WAITING_INPUT")]
        metrics = critic.analyze(events)["metrics"]
        self.assertEqual(metrics["repeated_failures"], 2)
        self.assertEqual(metrics["failed_computation_hits"], 1)

    def test_frequent_errors_count_only_failures_and_keep_evidence_indices(self):
        events = [dict(kind="failure", seq=2, incident_id="a", error="inter_arm_feedback:x:moving"),
                  dict(kind="repeated_failure", seq=3, error="inter_arm_feedback:x:moving"),
                  dict(kind="failure", seq=4, incident_id="a", error="inter_arm_feedback:y:moving"),
                  dict(kind="failure", seq=5, error="missing_grasp_baseline")]
        first, last = critic.analyze(events)["frequent_errors"]
        self.assertEqual(first, dict(error="inter_arm_feedback:*:moving", records=2, incident_ids=1,
                                     first_seq=2, last_seq=4, first_index=0))
        self.assertEqual(last["incident_ids"], 0)

    def test_recovered_trace(self):
        report = critic.analyze(trajectory())
        self.assertEqual(report["first_deviation"]["index"], 2)
        self.assertEqual(report["first_deviation"]["reason"], "missing_depth")
        self.assertEqual(report["tool_versions"]["measure@1"], 2)
        self.assertEqual(report["metrics"]["planning_rounds"], 1)
        self.assertEqual(report["metrics"]["captures"], 2)
        self.assertEqual(report["metrics"]["recoveries"], 1)
        self.assertEqual(report["metrics"]["elapsed_ms"], 250)
        self.assertTrue(report["metrics"]["success"])
        self.assertIn("on_insufficient_depth", report["advice"][0])
        self.assertNotIn("RAW", json.dumps(report))
        proposal = report["proposal"]
        self.assertEqual([s["tool"] for s in proposal["steps"]], ["measure", "check_quality"])
        self.assertNotIn("bad", json.dumps(proposal))
        self.assertEqual(proposal["outputs"]["quality"], "$q")

    def test_unrelated_error_and_empty_trace(self):
        report = critic.analyze([{"kind": "tool", "name": "move_j", "error": "private-data"}])
        self.assertEqual(report["first_deviation"]["reason"], "tool_error")
        self.assertNotIn("proposal", report)
        self.assertNotIn("private-data", json.dumps(report))
        self.assertIsNone(critic.analyze([])["metrics"]["status"])
        self.assertIsNone(critic.compare([], [])["candidate"]["success_rate"])

    def test_comparison_does_not_invent_ground_truth(self):
        false_pass = trajectory()
        false_pass[-1]["ground_truth"] = False
        result = critic.compare([trajectory("REVIEW"), false_pass], [trajectory()])
        self.assertEqual(result["baseline"]["success_rate"], .5)
        self.assertEqual(result["baseline"]["false_passes"], 1)
        self.assertEqual(result["baseline"]["labeled_runs"], 1)
        self.assertEqual(result["candidate"]["mean_captures"], 2)
        self.assertIsNone(result["candidate"]["false_passes"])

    def test_refreshes_and_operator_handoffs_do_not_inflate_recovery_count(self):
        events = [
            dict(kind="plan"), dict(kind="recovery", strategy="refresh_input"),
            dict(kind="fact_refresh"), dict(kind="frame_restored"),
            dict(kind="reasoning_request", request_kind="main"),
            dict(kind="recovery", strategy="local_refresh"), dict(kind="recovery", strategy="model_revision"),
            dict(kind="reasoning_request", request_kind="repair"), dict(kind="plan"),
            dict(kind="recovery", strategy="human"), dict(kind="human_request"),
            dict(kind="advice", matched=False), dict(kind="advice", matched=True, text="use a different view"),
        ]
        m = critic.analyze(events)["metrics"]
        self.assertEqual((m["main_rounds"], m["reasoning_requests"], m["plan_revisions"]), (1, 2, 1))
        self.assertEqual((m["upstream_refreshes"], m["frame_restores"]), (2, 1))
        self.assertEqual((m["local_recoveries"], m["model_recoveries"], m["recoveries"]), (1, 1, 2))
        self.assertEqual((m["human_escalations"], m["human_requests"], m["human_interventions"]), (1, 1, 1))
        self.assertIsNone(critic.analyze([dict(kind="reasoning_request")])["metrics"]["main_rounds"])

    def test_structured_motion_cause_survives_timeout_and_cancel_but_not_success(self):
        failure = dict(kind="failure", seq=42, error="controller_not_reached", recovery_stage="motion",
                       origin=dict(tool="move_l", action_id="a", dispatch_state="NOT_SENT"),
                       step=dict(tool="probe_view"))
        events = [failure, dict(kind="controller_wait", report=dict(
            gaps=["feedback_timeout", "controller_not_reached"], stationary=True, controller_reached=False)),
            dict(kind="result", status="CANCELLED", reason="cancel")]
        blocker = critic.analyze(events)["final_blocker"]
        self.assertEqual((blocker["seq"], blocker["tool"], blocker["state"]), (42, "move_l", "NOT_SENT"))
        self.assertIn("feedback_timeout", blocker["wait_result"])
        events[-1]["status"] = "SUCCEEDED"
        self.assertIsNone(critic.analyze(events)["final_blocker"])


class ReleaseTests(unittest.TestCase):
    def test_activation_and_rollback_do_not_change_snapshots(self):
        proposal = critic.analyze(trajectory())["proposal"]
        name = proposal["name"]
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(critic.load(root), [])
            critic.release(root, proposal)
            snapshot = critic.load(root)
            second = dict(proposal, version="1.1.0")
            critic.release(root, second)
            self.assertEqual(critic.load(root), [second])
            self.assertEqual(snapshot, [proposal])
            with self.assertRaises(sqlite3.IntegrityError):
                critic.release(root, dict(second, steps=[]))
            self.assertEqual(critic.load(root), [second])
            self.assertEqual(critic.revert(root, name), proposal)
            self.assertEqual(critic.load(root), [proposal])
            self.assertEqual(critic.revert(root, name, "1.1.0"), second)
            self.assertEqual(critic.load(root), [second])

    def test_rollback_is_scoped_by_name_and_publication_order(self):
        with tempfile.TemporaryDirectory() as root:
            proposal = critic.analyze(trajectory())["proposal"]
            for name, version in [("one","1"), ("two","1"), ("one","10"), ("one","2")]:
                critic.release(root, dict(proposal, name=name, version=version))
            critic.revert(root, "one")
            self.assertEqual([s["version"] for s in critic.load(root)], ["10", "1"])
            critic.revert(root, "one")
            self.assertEqual([s["version"] for s in critic.load(root)], ["1", "1"])
            with self.assertRaises(LookupError):
                critic.revert(root, "two")


if __name__ == "__main__":
    unittest.main()
