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
