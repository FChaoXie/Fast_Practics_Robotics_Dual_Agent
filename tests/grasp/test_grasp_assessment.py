"""Synthetic post-lift readings only. No robot, model, camera or job database."""
from copy import deepcopy
import json
from unittest import TestCase

from harness.grasp.grasp_assessment import assess_grasp


def frame(index):
    item = dict(arm="worker", camera="fixed", target={"instance_id": "fixture"},
                calibration_version="cal", last_action_id="move", frame_id=f"f{index}",
                camera_stream_id="stream", color_device_frame_id=index, depth_device_frame_id=index,
                feedback=dict(sdk_timestamp=float(index), enabled=True, faults=[], width_m=.0011, effort_nm=-.34),
                position_check=dict(error_m=.006, tolerance_m=.01, baseline_error_m=.005, baseline_tolerance_m=.01),
                follow_check=dict(error_m=index * .001, tolerance_m=.003, method="features"),
                rise_check=dict(rise_m=.012, minimum_rise_m=.003, error_m=0., tolerance_m=.003),
                tracking_features={"data": "private"}, gaps=[])
    if index > 1:
        item["stationary_check"] = dict(error_m=.0001, tolerance_m=.003)
    return item


class GraspAssessmentTests(TestCase):
    def setUp(self):
        self.samples = [frame(i) for i in (1, 2, 3)]
        self.receipt = dict(action_id="move", state="COMPLETED")

    def assess(self, *gaps):
        return assess_grasp(self.samples, gaps, self.receipt)

    def test_supported_is_a_summary_without_proof_or_patches(self):
        original = deepcopy(self.samples)
        report = self.assess()
        self.assertEqual(report["assessment"], "supported")
        self.assertIs(report["visual_support"], True)
        self.assertEqual(report["contact"], "consistent")
        self.assertEqual(report["frame_ids"], ["f1", "f2", "f3"])
        self.assertEqual(report["max_error_m"]["follow"], .003)
        self.assertEqual(report["samples"], 3)
        self.assertEqual(report["arm"], "worker")
        self.assertEqual(report["camera"], "fixed")
        self.assertEqual(self.samples, original)
        self.assertNotIn("private", json.dumps(report, allow_nan=False))
        for key in ("held", "observation_id", "candidate"):
            self.assertNotIn(key, report)

    def test_one_ambiguous_reading_keeps_positive_visual_support_distinct(self):
        self.samples[1]["gaps"] = ["ambiguous_grasp"]
        self.samples[1]["feedback"]["width_m"] = .001
        report = self.assess()
        self.assertEqual(report["assessment"], "visual_only")
        self.assertTrue(report["visual_support"])
        self.assertEqual(report["contact"], "ambiguous")

    def test_visual_disagreement_survives_other_following_samples_and_positive_opinions(self):
        for key in ("position_check", "follow_check", "rise_check", "stationary_check"):
            with self.subTest(key=key):
                self.samples[1] = frame(2)
                self.samples[1][key]["error_m"] = .015
                self.samples[1].update(held=True, operator_confirmed=True, model_opinion="held")
                report = self.assess("ambiguous_grasp")
                self.assertEqual(report["assessment"], "contradicted")
                self.assertIs(report["visual_support"], False)
                self.assertEqual(report["contact"], "ambiguous")

    def test_zero_rise_or_original_offset_can_contradict_contact(self):
        self.samples[1]["rise_check"].update(rise_m=.003, tolerance_m=.02)
        self.assertEqual(self.assess()["assessment"], "contradicted")
        self.samples[1] = frame(2)
        self.samples[1]["position_check"]["baseline_error_m"] = .0101
        self.assertEqual(self.assess()["assessment"], "contradicted")

    def test_missing_frames_or_checks_do_not_turn_contact_into_visual_proof(self):
        for count in (0, 1):
            report = assess_grasp(self.samples[:count], [], self.receipt)
            self.assertIsNone(report["visual_support"])
            self.assertEqual(report["assessment"], "inconclusive")
        self.samples[2].pop("stationary_check")
        self.assertIsNone(self.assess()["visual_support"])
        self.samples[2] = frame(3)
        self.samples[2]["follow_check"]["error_m"] = float("nan")
        report = self.assess()
        self.assertIsNone(report["visual_support"])
        json.dumps(report, allow_nan=False)

    def test_receipt_and_exposure_are_bound_to_one_complete_trial(self):
        for key, value in (("frame_id", "f1"), ("depth_device_frame_id", 1), ("camera_stream_id", "changed"),
                           ("arm", "other"), ("target", {"instance_id": "another"}), ("camera", "other"),
                           ("calibration_version", "other"), ("last_action_id", "changed")):
            with self.subTest(key=key):
                self.samples[2] = dict(frame(3), **{key: value})
                self.assertIsNone(self.assess()["visual_support"])
        self.samples[2] = frame(3)
        self.receipt["state"] = "IN_FLIGHT"
        self.assertIsNone(self.assess()["visual_support"])

    def test_hard_evidence_survives_missing_last_frame_and_other_conflicts(self):
        for gap, expected in (("lost_closing_load", "lost"), ("not_held", "lost"),
                              ("empty_closure", "lost"), ("gripper_fault", "fault")):
            report = self.assess(gap, "ambiguous_grasp", "object_did_not_follow")
            self.assertEqual(report["assessment"], expected)
            self.assertEqual(report["contact"], expected)
        self.samples[1]["feedback"].update(held=False)
        self.assertEqual(self.assess()["assessment"], "lost")
        self.samples[1]["feedback"].update(enabled=False)
        self.assertEqual(self.assess()["assessment"], "fault")

    def test_missing_or_stale_feedback_cannot_support_combined_assessment(self):
        self.samples[1]["feedback"]["sdk_timestamp"] = 1.
        self.assertEqual(self.assess()["contact"], "unknown")
        self.assertNotEqual(self.assess()["assessment"], "supported")
        self.samples[1].pop("feedback")
        self.assertNotEqual(self.assess()["assessment"], "supported")
        self.assertEqual(self.assess("missing_new_frame")["assessment"], "inconclusive")
