"""End-to-end evidence and instance tracking on a generated RGB-D scene."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from unittest.mock import patch

from examples.pick_place_offline import Bench, RED, example_task
from harness import Journal, ToolSession, Workcell, build_catalog, read_cell
from harness.perception.models.learned_vision import register
from harness.validation.verification import generated_source_gaps, verify


class ManipulationContracts(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, HARNESS_SAVE_SAM3="0")
        env.start()
        self.addCleanup(env.stop)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.bench = Bench()
        self.bench.tcp[2, 3] = .4
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.boxes = []

        def predict(op, frame, target=None, threshold=None):
            if op == "depth":
                return frame["depth"]
            self.boxes.append((frame["frame_id"], frame.get("sam3_box_xyxy")))
            return [frame["rgb"][:, :, 0] == 255], [.95]

        self.session = ToolSession(self.cell, journal=self.log, library=Path(tmp.name)/"library",
                                   catalog=build_catalog(vision_predict=predict))
        self.call = self.session.call_tool
        self.args = dict(arm="left", camera="fixed", tolerance_m=.001, target=RED)
        self.dest = [.015, .006, .4]
        self.box = [90, 30, 105, 44]

    def test_plain_vision_registration_does_not_override_injected_predictors(self):
        with self.assertRaisesRegex(ValueError, "Duplicate tool registration"):
            register(self.session.catalog)

    def test_candidate_alone_cannot_trigger_transfer_or_alignment(self):
        self.assertTrue(self.call("probe_grasp", **self.args)["candidate"])
        self.assertIsNone(self.call("check_holding", **self.args)["held"])
        place = self.call("place_object", **self.args, destination=self.dest, approach_m=.04)
        align = self.call("align_objects", **self.args, destination=self.dest)
        for result in (place, align):
            self.assertIn("missing_confirmed_holding", result["gaps"])
        self.assertEqual([name for name, _ in self.bench.writes], ["set_gripper_width"])

    def test_empty_gripper_cannot_use_free_object_as_a_rigid_tool(self):
        result = self.call("align_objects", **self.args, destination=self.dest)
        self.assertTrue(result["gaps"])
        self.assertFalse(result["aligned"])
        self.assertFalse(self.bench.writes)

    def test_loose_placement_tolerance_does_not_hide_a_slip_after_lift(self):
        self.assertTrue(self.call("probe_grasp", **self.args)["candidate"])
        self.assertTrue(self.call("probe_lift", **self.args, lift_m=.02)["held"])
        self.bench.point[0] += .008
        result = self.call("place_object", **dict(self.args, tolerance_m=.02),
                           destination=self.dest, approach_m=.04)
        self.assertIn("missing_confirmed_holding", result["gaps"])
        self.assertEqual(len(self.bench.writes), 2)

    def test_preloaded_device_requires_fresh_target_specific_feedback(self):
        self.cell.inventory.devices["left"]["held_target_feedback"] = True
        self.cell.config["feedback_monitor"] = {"max_age_s": 1.}
        self.bench.attached = True
        self.bench.width = .02
        original = self.bench.call
        identity, age = RED, 10.

        def report(device, operation, **kw):
            result = original(device, operation, **kw)
            if operation == "get_gripper_feedback":
                result.update(held=True, held_target=identity, sdk_timestamp=time() - age)
            return result

        self.bench.call = report
        for identity, age in ((RED, 10.), ("other", 0.)):
            failed = self.call("align_objects", **self.args, destination=self.dest)
            self.assertIn("missing_confirmed_holding", failed["gaps"])
            self.assertFalse(self.bench.writes)
        identity, age = RED, 0.
        self.assertEqual(self.call("check_holding", **self.args)["holding_source"], "device_target")
        result = self.call("align_objects", **self.args, destination=self.dest)
        self.assertTrue(result["aligned"], result["gaps"])
        self.assertEqual([name for name, _ in self.bench.writes], ["move_l"])

    def test_piper_legacy_grasp_does_not_close_blindly(self):
        cell = Workcell(*read_cell("piper"), backend=self.bench)
        session = ToolSession(cell, journal=self.log, library=self.session.library)
        result = session.call_tool("grasp_object", width_m=0.)
        self.assertFalse(result["dispatched"])
        self.assertIn("missing_direct_held_feedback", result["gaps"])
        self.assertFalse(self.bench.writes)

    def test_placement_rechecks_requested_destination_and_tolerance(self):
        task = example_task()
        task["verification"].update(destination_m=[0., 0., .4], tolerance_m=.001)
        result = self.session.run_task(task)
        self.assertEqual(result.status, "REVIEW", result.reason)
        value = result.facts["pick_and_place"]
        self.assertTrue(value["placed"])
        evidence = self.log.load(result.job_id)["evidence"]
        proof = evidence[value["observation_id"]]
        rule = dict(id="placed", destination_m=self.dest, tolerance_m=.001)
        self.assertEqual(verify(rule, {}, value, evidence), [])
        self.assertEqual(verify(dict(rule, destination=[0., 0., .4]), {}, value, evidence),
                         ["wrong_destination"])
        self.assertEqual(verify(dict(rule, tolerance_m=1e-7), {}, dict(value, error_m=0), evidence),
                         ["object_outside_destination"])
        proof["measured_positions_m"][0] = [0., 0., .4]
        self.assertEqual(verify(rule, {}, value, evidence), ["object_outside_destination"])
        proof["previous_frame_id"] = proof["frame_id"]
        self.assertEqual(verify(rule, {}, value, evidence), ["missing_placement_evidence"])

    def test_camera_command_is_not_independent_evidence(self):
        job = dict(last="result", fact_tools={"result": "aim_camera"})
        self.assertIn("verification_requires_independent_observation",
                      generated_source_gaps(dict(id="measured"), job, True))

    def test_generated_grasp_rules_cannot_sign_a_reported_flag(self):
        for name in ("verify_grasp", "check_holding"):
            job = dict(last="result", fact_tools={"result": name})
            self.assertIn("verification_requires_grasp", generated_source_gaps(
                dict(id="equals", value="$result.held", target=True), job, True))

    def test_placement_cannot_change_the_requested_landmark_by_an_undeclared_offset(self):
        task = example_task()
        offset = [.005, 0., 0.]
        task["steps"][0]["args"]["place_offset_m"] = offset
        task["verification"].update(destination=self.dest)
        result = self.session.run_task(task)
        self.assertIn("wrong_place_offset_m", result.reason)
        evidence = self.log.load(result.job_id)["evidence"]
        rule = dict(task["verification"], place_offset_m=offset)
        self.assertEqual(verify(rule, {}, result.facts["pick_and_place"], evidence), [])

    def boxed_task(self):
        ref = "$selected.instance_ref"
        common = dict(self.args, target=ref)
        steps = [
            {"tool": "capture", "as": "photo", "args": dict(camera="fixed")},
            {"tool": "segment", "as": "selected",
             "args": dict(frame="$photo", target="red block", box_xyxy=self.box)},
            dict(tool="probe_grasp", args=common),
            dict(tool="probe_lift", args=dict(common, lift_m=.02)),
            dict(tool="place_object", args=dict(common, destination=self.dest, approach_m=.04)),
        ]
        return dict(goal="Move the selected block", budget={"calls": 120}, steps=steps,
                    verification=dict(id="placed", target=ref, arm="left", destination_m=self.dest))

    def test_boxed_instance_follows_tcp_then_stays_at_release(self):
        result = self.session.run_task(self.boxed_task())
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(self.log.load(result.job_id)["visual_instances"]), 1)
        self.assertEqual(self.boxes[0][1], tuple(self.box))
        self.assertEqual(len(self.boxes), len({frame for frame, _ in self.boxes}))
        self.assertGreater(self.boxes[-1][1][0], self.box[2])
        self.assertFalse(self.bench.attached)

    def test_resume_with_instance_ref_does_not_replay_old_box(self):
        self.bench.fault = "pending_close"
        first = self.session.run_task(self.boxed_task())
        self.assertEqual(first.status, "RECONCILE", first.reason)
        self.bench.fault = ""
        self.log.reconcile(first.actions[-1]["id"], "COMPLETED", "test", "fixture only")
        self.session._fact_cache.clear()
        result = self.session.resume(first.job_id)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(sum(box == tuple(self.box) for _, box in self.boxes), 1)
        self.assertEqual(sum(kw.get("width_m") == 0 for _, kw in self.bench.writes), 1)

    def test_check_holding_relocalizes_after_motion(self):
        task = self.boxed_task()
        task["goal"] = "Grip the selected block"
        task["steps"][-1] = dict(tool="check_holding", args=dict(self.args, target="$selected.instance_ref"))
        task["verification"] = dict(id="grasp", target="$selected.instance_ref")
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)

    def test_locate_association_cannot_be_forged_or_follow_an_unrelated_object(self):
        frame = self.call("capture", camera="fixed")
        selected = self.call("locate", frame=frame, target="red block", box_xyxy=self.box)
        ref = selected["instance_ref"]
        with self.assertRaisesRegex(ValueError, "instance_ref"):
            self.call("find_object", target=dict(ref, target="different"), camera="fixed")
        with self.assertRaisesRegex(ValueError, "instance_ref"):
            self.call("find_object", target=dict(box_xyxy=self.box, target="red block"), camera="fixed")
        self.bench.point[0] += .02
        result = self.call("find_object", target=ref, camera="fixed")
        self.assertIn("outside_prompt_box", result["gaps"])
        self.assertFalse(self.bench.writes)

    def test_supplied_pose_or_repeated_sensor_sample_cannot_guide_motion(self):
        frame = self.call("capture", camera="fixed")
        args = dict(target="red block", box_xyxy=self.box)
        supplied = self.call("segment", frame=dict(frame, pose_source="supplied_snapshot"), **args)
        self.assertNotIn("instance_ref", supplied)
        selected = self.call("segment", frame=frame, **args)
        self.bench.frames = 0  # Different frame UUID, same device exposure.
        attempt = self.call("probe_grasp", **dict(self.args, target=selected["instance_ref"]))
        self.assertIn("instance_relocalization_required", attempt["gaps"])
        self.assertFalse(self.bench.writes)
