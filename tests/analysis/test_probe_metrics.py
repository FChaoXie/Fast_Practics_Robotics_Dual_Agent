"""Synthetic trial feedback only. No workcell, journal or external model."""
import json
import unittest

from harness.analysis import critic
from harness.review import _context, review_summary


def trial(path, gain, **fields):
    feedback = dict(kind="probe_feedback", path=path, candidate_id="same_id", probe="probe_view",
                    execution_success=True, evidence_progress=gain, target_id="private_target")
    return dict(feedback, **fields)


class ProbeMetricsTests(unittest.TestCase):
    def test_selection_and_execution_are_not_evidence(self):
        events = [dict(kind="probe_selected", path="v1/probe-1", candidate_id="same_id"),
                  dict(kind="probe_feedback", probe="probe_view", observation={"ok": True}),
                  trial("v1/probe-2", None, elapsed_ms=0),
                  trial("v1/probe-3", None, execution_success=False, error="missing_depth")]
        report = critic.analyze(events)
        metrics = report["metrics"]
        self.assertEqual(metrics["probe_selections"], 1)
        self.assertEqual(metrics["probe_trials"], 2)
        self.assertEqual(metrics["probe_execution_successes"], 1)
        self.assertEqual(metrics["probe_evidence_assessed"], 0)
        self.assertIsNone(metrics["probe_evidence_rate"])
        self.assertEqual(report["probe_outcomes"][0]["failures"], {"missing_depth": 1})
        self.assertEqual(report["probe_outcomes"][0]["elapsed_ms"], 0)
        self.assertNotIn("probe_advice", review_summary(report))

    def test_attribution_uses_step_path_and_preserves_unknown_outcomes(self):
        events = []
        for revision, gain in enumerate((True, False, None), 1):
            path = f"v{revision}/probe-1"
            events.append(dict(kind="probe_selected", path=path, candidate_id="same_id",
                               phase="observe", feature="edge", camera="wrist",
                               decision=dict(key=f"private_pose_{revision}", relative_change=True)))
            events.append(trial(path, gain, elapsed_ms=revision * 10))
        events.extend([events[-1].copy(), dict(kind="result", status="SUCCEEDED")])
        report = critic.analyze(events, checkpoint=dict(execution_profile=dict(platform="sim")))
        row, = report["probe_outcomes"]
        self.assertEqual((row["samples"], row["evidence_assessed"], row["evidence_gains"]), (3, 2, 1))
        self.assertEqual((row["elapsed_ms"], row["p50_ms"], row["distinct_views"]), (60, 20, 3))
        self.assertEqual(report["metrics"]["probe_evidence_rate"], .5)
        self.assertEqual(critic.compare([], [events])["candidate"]["mean_probe_evidence_rate"], .5)
        compact = review_summary(report)
        self.assertNotIn("probe_outcomes", compact)
        self.assertNotIn("private_", json.dumps(compact))
        self.assertEqual(compact["probe_advice"], [
            dict(method="probe_view", samples=3, evidence_assessed=2, evidence_gains=1,
                 preconditions=dict(phase="observe", feature="edge", platform="sim", camera="wrist"),
                 main_failure="no_evidence_progress")])

    def test_only_matching_conditions_are_combined_and_advice_is_bounded(self):
        base = dict(phase="survey", feature="edge", capability="mounted", camera="cam")
        variants = [{}, dict(feature="orientation"), dict(phase="verify"), dict(camera="other"),
                    dict(capability="fixed"), dict(probe="probe_alignment"), dict(feature="center")]
        events = [trial(str(n), False, error="missing_depth:private_exception", **{**base, **variant})
                  for n, variant in enumerate(variants)]
        events.extend([trial("x", False, **base), trial("y", False, error="missing_depth", **base)])
        report = critic.analyze(events)
        self.assertEqual(len(report["probe_outcomes"]), 7)
        first = report["probe_outcomes"][0]
        self.assertIsNone(first["elapsed_ms"])
        self.assertEqual(first["failures"], {"missing_depth": 2, "no_evidence_progress": 1})
        context = _context(dict(id="review", task={"goal": "check"}, version=1, manifest={}), events, report)
        self.assertNotIn("private_", json.dumps(context))
        advice = context["report"]["probe_advice"]
        self.assertEqual(len(advice), 6)
        self.assertEqual(advice[0]["main_failure"], "missing_depth")
        self.assertEqual(advice[0]["preconditions"], base)
