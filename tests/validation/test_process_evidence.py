"""Historical, current and reported evidence use disjoint channels."""
import unittest
from types import SimpleNamespace

from harness import Journal, ToolSession, Workcell, read_cell
from harness.validation import completion
from harness.validation.verification import verify


def assessment(*evidence):
    return {"success": True, "checks": [
        dict(criterion=i, satisfied=True, reason="Check the cited item.", evidence=[ref])
        for i, ref in enumerate(evidence)]}


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.session = SimpleNamespace(log=self.log, cell=SimpleNamespace(revision="cal"))
        self.job = dict(id="demo", cell="cell", task=dict(goal="Inspect the sample."),
                        camera_ids=["wrist", "other"], facts={"result": {"median_m": 1.}},
                        execution_profile=dict(roles={"operator": "rear", "observer": "left"}))
        self.job["observation_sources"] = self.sources = {
            "result": {"kind": "visual", "tool": "measure", "after_action": None, "calibration": "cal"}}
        self.actions = [dict(id="lift", state="COMPLETED", intent=dict(device="rear", operation="move_l"))]
        self.pair = dict(held=True, previous_frame_id="pre", frame_id="post", arm="rear",
                         camera="wrist", lift_m=.005, observation_id="token", target="sample",
                         calibration_version="cal", action_id="lift")

    def refresh(self):
        return completion.progress_context(self.session, self.job, self.actions)

    def gaps(self, *refs):
        return completion.assessment_gaps(self.job, assessment(*refs), self.sources)

    def test_process_is_immutable_but_only_for_exact_historical_criteria(self):
        completion.set_criteria(self.job, ["A wrist image is the first observation.", "Verify visual co-motion."])
        self.log.event("demo", "tool", name="capture", output=dict(camera="other", gaps=["offline"]))
        self.log.event("demo", "tool", name="capture_keyframe", output=dict(camera="wrist", frame_id="first"))
        self.log.event("demo", "manipulation_evidence", **self.pair)
        self.log.event("demo", "tool", name="capture", output=dict(camera="other", frame_id="second"))
        ctx = self.refresh()
        self.assertEqual(ctx["process"]["@first_observation"]["frame_id"], "first")
        self.assertFalse(self.gaps("$result", "@first_observation", "@lift_lift"))
        self.assertNotIn("@lift_lift", self.job["facts"])
        self.assertIn("incomplete_goal_coverage", self.gaps("$result"))
        self.assertEqual([row["status"] for row in self.job["criterion_status"][1:]], ["verified", "verified"])
        self.assertEqual(self.job["pending_criteria"], [self.job["task"]["goal"]])
        self.assertIn("invalid_or_stale_evidence:0", self.gaps("@first_observation", "@first_observation", "@lift_lift"))
        self.assertIn("invalid_or_stale_evidence:1", self.gaps("$result", "@lift_lift", "@lift_lift"))
        self.assertIn("missing_process_evidence:2", self.gaps("$result", "@first_observation", "$result"))
        self.assertEqual(self.refresh()["process"], ctx["process"])

    def test_first_view_from_wrong_camera_and_reused_exposure_are_not_proof(self):
        completion.set_criteria(self.job, ["A wrist image is the first observation.", "Verify visual co-motion."])
        for i, camera in enumerate(["other", "wrist"]):
            self.log.event("demo", "tool", name="capture", output=dict(camera=camera, frame_id=str(i)))
        self.log.event("demo", "manipulation_evidence", **dict(self.pair, frame_id="pre"))
        self.assertNotIn("@lift_lift", self.refresh()["process"])
        self.assertIn("invalid_or_stale_evidence:1", self.gaps("$result", "@first_observation", "@lift_lift"))

    def test_accepted_decision_and_completed_motion_do_not_create_physical_lift_proof(self):
        completion.set_criteria(self.job, ["Verify visual co-motion."])
        self.job.update(holding_decisions={"rear": {"accepted": True, "physical_proof": False, "source": "operator",
                                                     "action_id": "lift", "close_id": "close"}},
                        grasp_baselines={"rear": {"action_id": "close"}})
        self.actions.append(dict(self.actions[0], id="transport"))
        self.assertFalse(self.refresh()["process"])
        self.assertEqual(self.job["observed_effects"]["rear_transport_motion"], "completed")
        self.assertIn("missing_process_evidence:1", self.gaps("$result", "$result"))
        self.log.event("demo", "manipulation_evidence", **self.pair)
        self.assertIn("@lift_lift", self.refresh()["process"])

    def test_report_cannot_be_relabelled_as_device_measurement(self):
        completion.set_criteria(self.job, ["Verify visual co-motion."])
        report = dict(self.pair, physical_proof=False, holding_source="operator")
        self.log.event("demo", "manipulation_evidence", **report)
        self.assertEqual(self.refresh()["process"], {})
        for unsupported in (report, dict(held=True, holding_source="operator")):
            self.assertEqual(verify(dict(id="grasp"), {}, {"observation_id": "x"}, {"x": unsupported}),
                             ["missing_grasp_observation"])
        self.log.event("demo", "manipulation_evidence", **self.pair)
        self.job["grasp_baselines"] = dict(rear=dict(target="different"))
        self.assertIn("@lift_lift", self.refresh()["process"])
        self.assertIn("invalid_or_stale_evidence:1", self.gaps("$result", "@lift_lift"))

    def test_identification_is_separate_from_final_pose_and_assembly(self):
        self.job["task"].update(goal="Install the part", intent="assembly")
        completion.set_criteria(self.job, [f"Observe feature {k}" for k in range(11)])
        completion.require_assembly_criteria(self.job)
        self.job["facts"]["part"] = {"selected_index": 1, "objects": ["module", "slot"]}
        self.sources["part"] = dict(self.sources["result"], kind="visual", tool="segment")
        invalid = self.gaps(*(["$result"]*12 + ["$part.selected_index", "$result", "$result"]))
        self.assertIn("invalid_or_stale_evidence:12", invalid)
        gaps = self.gaps(*(["$result"]*12 + ["$part.objects", "$result", "$result"]))
        self.assertEqual(self.job["criterion_status"][12]["status"], "verified")
        self.assertIn("missing_object_outcome_observation:14", gaps)
        self.assertNotIn("missing_object_outcome_observation:12", gaps)
        self.assertNotIn(self.job["assembly_criteria"][0], self.job["pending_criteria"])

    def test_recompute_only_dependent_status_without_reusing_old_verdict(self):
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        session = ToolSession(cell, journal=self.log)
        j = self.job
        self.sources["result"]["calibration"] = cell.revision
        completion.set_criteria(j, ["Read the depth.", "Read another value."])
        self.assertTrue(self.gaps("$result", "$result", "$result.missing"))
        j["facts"]["other"] = {"median_m": 2.0}
        completion.record(session, j, "other", {"args": {}}, "measure", j["facts"]["other"])
        self.assertNotIn("Read the depth.", j["pending_criteria"])
        self.assertIn("Read another value.", j["pending_criteria"])
        j["facts"].pop("result")
        completion.record(session, j, "result", {"args": {}}, "remember", None)
        self.assertEqual(j["criterion_status"][1]["status"], "stale")
        self.assertIn("Read the depth.", j["pending_criteria"])
        self.assertIn("incomplete_goal_coverage", self.gaps("$other"))
