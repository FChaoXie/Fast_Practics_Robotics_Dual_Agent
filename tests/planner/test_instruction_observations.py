"""Observation request lifecycle with synthetic executor records and no devices."""
from copy import deepcopy
from unittest import TestCase

from harness.planner.instruction_observations import evaluate


class ObservationRequests(TestCase):
    def setUp(self):
        self.job = dict(instruction_epoch="e", facts={}, fact_nodes={}, observation_sources={}, fact_versions={},
                        execution_profile=dict(roles=dict(operator="rear", observer="left"), calibration="v"))
        self.row = dict(version=3, issued=dict(version=3, fact_versions={}, epoch="e"))

    def read(self, key, tool, kind, value, *, frames=(), version=1, path="v3/1"):
        self.job["facts"][key] = value
        self.job["fact_versions"][key] = version
        self.job["fact_nodes"][key] = dict(version=version, path=path, tool=tool, status="valid", deps={},
                                           observation_derived=True, epoch="e", calibration="v", frames=list(frames))
        self.job["observation_sources"][key] = dict(kind=kind, tool=tool, after_action="e", calibration="v",
                                                    version=version, dependencies={}, frames=list(frames))

    def status(self, text):
        return evaluate(self.job, self.row, text)["status"]

    def arm(self, device, **extra):
        result = dict(arm=device, stationary=True, controller_reached=True, stable=True, dispatch_ready=True,
                      online=True, phase="controller_wait", gaps=[])
        self.read(device, "check_arm_status", "feedback", dict(result, **extra))

    def frame(self, key="f", camera="fixed", **extra):
        self.read(key, "capture_keyframe", "frame", dict(camera=camera, frame_id=key), frames=[key], **extra)

    def test_both_arms_must_have_matching_ready_feedback(self):
        line = "1. First, perform fresh read-only status checks on both arms using check_arm_status with wait_for_reached=true."
        self.arm("rear")
        self.assertEqual(self.status(line), "pending")
        for change in (dict(phase="status"), dict(online=False), dict(gaps=["fault"]), dict(stationary=False)):
            self.arm("left", **change)
            self.assertEqual(self.status(line), "pending")
        self.arm("left")
        value = evaluate(self.job, self.row, line)
        self.assertEqual(value["receipt"]["facts"], {"left": 1, "rear": 1})
        self.assertEqual(self.status("请检查双臂状态。"), "completed")
        part = evaluate(self.job, self.row, "Check both arms and refresh the alignment measurements.")
        self.assertEqual(part["remaining"], "Refresh the alignment measurements.")
        self.assertEqual(self.status("Call check_arm_status with arm=operator."), "completed")
        self.assertEqual(self.status("Call check_arm_status with arm=other."), "pending")

    def test_combined_arms_and_images_waits_for_all_observations(self):
        line = "First, check both arms' current status and obtain fresh visual observations."
        self.arm("rear")
        self.arm("left")
        self.frame()
        self.assertEqual(self.status(line), "pending")
        self.frame("g", "rear_wrist")
        self.assertEqual(self.status(line), "completed")
        self.assertEqual(self.status("Capture fresh visual observations."), "completed")
        self.job["instruction_epoch"] = "changed"
        self.assertEqual(self.status(line), "pending")

    def test_one_arm_checks_follow_the_actual_assigned_role(self):
        self.arm("rear")
        self.assertEqual(self.status("Check the rear arm status."), "completed")
        self.assertEqual(self.status("请检查执行臂状态。"), "completed")
        self.assertEqual(self.status("请检查观察臂状态。"), "pending")
        self.assertEqual(self.status("Use check_arm_status with wait_for_reached=true."), "completed")
        self.arm("rear", phase="status")
        self.assertEqual(self.status("Run check_arm_status with wait_for_reached=true."), "pending")

    def test_issue_snapshot_covers_same_plan_version_and_older_jobs_use_newer_paths(self):
        line = "Capture a fresh image."
        self.frame()
        self.row["issued"]["fact_versions"]["f"] = 1
        self.assertEqual(self.status(line), "pending")
        self.frame(version=2)
        self.assertEqual(self.status(line), "completed")
        self.row.pop("issued")
        self.assertEqual(self.status(line), "pending")
        self.frame(path="v4/probe-2")
        self.assertEqual(self.status(line), "completed")

    def test_specific_camera_and_tool_are_both_required(self):
        self.job["camera_ids"] = ["fixed", "left_wrist", "rear_wrist"]
        self.frame()
        self.assertEqual(self.status("Capture a fresh image from each camera."), "pending")
        self.assertEqual(self.status("使用固定相机重新拍照。"), "completed")
        self.assertEqual(self.status("Capture a fresh image from the left wrist camera."), "pending")
        self.assertEqual(self.status("Run capture with camera=fixed."), "pending")
        self.assertEqual(self.status("Run capture_keyframe with camera=fixed."), "completed")
        self.read("pair", "capture_multi", "frame",
                  {"left_wrist": dict(frame_id="L", camera="left_wrist"),
                   "rear_wrist": dict(frame_id="R", camera="rear_wrist")}, frames=["L", "R"])
        self.assertEqual(self.status("Capture a fresh left_wrist image."), "completed")
        self.assertEqual(self.status("使用后腕相机采集图像。"), "completed")
        self.assertEqual(self.status("Capture fresh images from all cameras."), "completed")
        self.assertEqual(self.status("Capture fresh images from the fixed camera."), "pending")

    def test_after_lifting_requires_the_correct_receipt_and_post_motion_frames(self):
        line = "4. After lifting, capture fresh observations."
        self.frame()
        self.frame("g")
        self.assertEqual(self.status(line), "pending")
        self.row["closed_clauses"] = {"1": dict(kind="transport", receipt_id="other")}
        self.assertEqual(self.status(line), "pending")
        self.row["closed_clauses"]["1"]["receipt_id"] = "e"
        self.assertEqual(self.status(line), "completed")

    def test_stale_untrusted_or_superseded_reads_do_not_retire_a_request(self):
        self.frame()
        job = deepcopy(self.job)
        for changed in (dict(alias=True), dict(status="invalid"), dict(stale_input=True), dict(calibration="old"),
                        dict(version=2), dict(frames=[]), dict(epoch="old"), dict(observation_derived=False)):
            self.job = deepcopy(job)
            self.job["fact_nodes"]["f"].update(changed)
            self.assertEqual(self.status("Capture a fresh image."), "pending")
        self.job = job
        self.job["observation_sources"].clear()
        self.assertEqual(self.status("Capture a fresh image."), "pending")

    def test_named_read_requires_the_selected_target_and_valid_result(self):
        self.read("part", "find_object", "visual", dict(point_base_m=[1, 2, 3]))
        node = self.job["fact_nodes"]["part"]
        line = "Run find_object with target_id=part."
        node["target_id"] = "other"
        self.assertEqual(self.status(line), "pending")
        node["target_id"] = "part"
        self.assertEqual(self.status(line), "completed")
        self.job["facts"]["part"]["quality"] = dict(ok=False)
        self.assertEqual(self.status(line), "pending")

    def test_acceptance_replaces_earlier_revalidation_only_for_matching_closure(self):
        line = 'Use check_holding with arm="rear" and camera="fixed" to revalidate the original grasp.'
        self.row["issued"]["grasps"] = {"rear": "c"}
        self.job["grasp_baselines"] = dict(rear=dict(target="part", action_id="c", calibration="v"))
        decision = dict(target="part", action_id="a", path="v4/1", accepted=True, physical_proof=False,
                        close_id="c", calibration="v")
        self.job["holding_decisions"] = dict(rear=decision)
        self.assertEqual(self.status(line), "expired")
        self.assertEqual(self.status("Call check_holding."), "pending")
        self.assertIsNone(evaluate(self.job, self.row, "Verify the part moves together with the gripper."))
        for change in (dict(path="v2/1"), dict(close_id="other"), dict(target="other"), dict(accepted=False),
                       dict(status="revoked"), dict(calibration="other")):
            self.job["holding_decisions"]["rear"] = dict(decision, **change)
            self.assertEqual(self.status(line), "pending")

    def test_positive_holding_check_needs_a_matching_real_observation(self):
        line = 'Use check_holding with arm="rear" and camera="fixed" to revalidate the original grasp.'
        self.row["gripper_binding"] = dict(arm="rear", close_id="c")
        self.job["grasp_baselines"] = dict(rear=dict(target="part", action_id="c", calibration="v"))
        self.read("review", "check_holding", "skill", dict(observation_id="x"), frames=["frame"])
        self.assertEqual(self.status(line), "pending")
        proof = dict(arm="rear", target="part", action_id="e", candidate=True, frame_id="frame", camera="other")
        self.job["evidence"] = dict(x=proof)
        self.assertEqual(self.status(line), "pending")
        proof["camera"] = "fixed"
        self.assertEqual(self.status(line), "completed")
        proof["physical_proof"] = False
        self.assertEqual(self.status(line), "pending")

    def test_policies_outcomes_and_motions_remain_outside_observation_scope(self):
        for line in ("Always capture fresh images.", "Do not perform a separate check_holding.", "Use check_holding.",
                     "Use segment with box prompts.", "Check both arms and grasp the part.",
                     "Run probe_lift.", "Call move_l.", "Capture a fresh image and then insert the part.",
                     "Do not move the left arm.", "禁止复查抓取。"):
            self.assertIsNone(evaluate(self.job, self.row, line), line)
