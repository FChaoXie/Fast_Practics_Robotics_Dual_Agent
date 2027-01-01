"""Synthetic snapshots and in-memory events. No controller, camera or model is opened."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.perception.active_view import relative_view_change
from harness.planner.exploration import (evaluate_candidate, feature_state, needs_revision, observe,
                                        schedule, schedule_requested)


def estimate(name="fit_plane", **fields):
    return dict(tool=name, target_id="part", feature="asymmetric_edge", **fields)


def view(name="proposal"):
    return dict(tool="probe_view", target_id="part", feature="asymmetric_edge", candidate_id=name,
                args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist()))


class FeatureProgressTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.session = ToolSession(self.cell, journal=self.db, library=Path(root.name),
                                   experience_mode="off")
        self.job = self.session._create(dict(intent="assembly", goal="Align the part", probes=[]))
        self.job.update(version=1, phase="orientation", plan_source="model")

    def stalled(self):
        for exposure, camera in (("a", "fixed"), ("b", "left_wrist")):
            observe(self.job, estimate(), dict(frame_id=exposure, camera=camera, center=[0, 0, .3]), "")
        self.assertTrue(needs_revision(self.job, estimate(), self.session))
        self.assertIsNone(schedule(self.job, estimate(), 0, session=self.session))
        return self.job["viewpoint_request"]

    def test_two_views_have_one_request_even_if_a_plane_fit_succeeds(self):
        first = self.stalled()
        self.assertEqual(self.job["pose_attempts"]["count"], 1)
        self.assertEqual(feature_state(self.job, estimate())["count"], 2)
        self.assertEqual(first["missing_features"], ["asymmetric_edge"])
        self.assertTrue(first["located"])
        self.assertEqual(set(first["failed_views"]), {"fixed", "left_wrist"})
        self.assertIsNone(schedule(self.job, estimate(), 0, session=self.session))
        self.assertEqual(len([e for e in self.db.events(self.job["id"]) if e["kind"] == "viewpoint_request"]), 1)
        self.assertFalse(self.job["steps"])
        self.assertFalse(self.cell.backend.writes)
        self.job["human_advice"] = [dict(id="new", status="active")]
        schedule(self.job, estimate(), 0, session=self.session)
        self.assertNotEqual(first["request_id"], self.job["viewpoint_request"]["request_id"])

    def test_cross_epoch_persistence_single_exposure_and_named_evidence(self):
        job = self.job
        for method in ("segment", "fit_plane", "deproject", "cloud_stats"):
            observe(job, estimate(method), dict(frame_id="one", center=[0., 0., 1.]), "")
        self.assertEqual(feature_state(job, estimate())["count"], 1)
        observe(job, dict(tool="probe_view"), None, "", writes=True, epoch="move")
        observe(job, estimate(), dict(frame_id="two", point_base_m=[0., 0., .3]), "", epoch="move")
        self.assertEqual(feature_state(job, estimate())["count"], 2)
        observe(job, estimate(), dict(frame_id="three", asymmetric_edge=[.1, .2, .3]), "", epoch="move")
        state = feature_state(job, estimate())
        self.assertTrue(state["satisfied"])
        self.assertEqual(state["count"], 0)
        self.assertEqual(feature_state(job, dict(estimate(), target_id="other")), {})

    def test_instance_aliases_share_a_goal_but_an_old_exposure_cannot_close_it(self):
        job = self.job
        job["facts"] = dict(first=dict(instance_id="one"), renamed=dict(instance_id="one"))
        step = dict(tool="find_object", feature="asymmetric_edge", args=dict(target="$first"))
        observe(job, step, dict(frame_id="f", camera="left_wrist", arm="left",
                                T_base_camera=np.eye(4).tolist()), "")
        other = dict(step, args=dict(target="$renamed"))
        observe(job, other, dict(frame_id="g", camera="fixed"), "")
        self.assertEqual(feature_state(job, step)["count"], 2)
        self.assertIn("T_base_camera", feature_state(job, step)["views"]["left_wrist"])
        observe(job, other, dict(frame_id="g", last_action_id="old", asymmetric_edge=[0, 1]), "", epoch="new")
        self.assertTrue(feature_state(job, step)["invalid"])
        self.assertFalse(feature_state(job, step)["satisfied"])
        self.assertFalse(needs_revision(job, step, self.session))

    def test_missing_depth_and_stale_inputs_are_distinct(self):
        for i in (1, 2):
            observe(self.job, estimate(), dict(frame_id=str(i)), "LookupError: missing_depth")
        schedule(self.job, estimate(), 0, session=self.session)
        self.assertEqual(self.job["viewpoint_request"]["original_error"], "LookupError: missing_depth")
        self.assertTrue(self.job["probe_guidance"]["view_recoverable"])
        observe(self.job, estimate(), None, "ValueError: stale_frame")
        self.assertEqual(feature_state(self.job, estimate())["count"], 2)
        self.assertNotIn("viewpoint_request", self.job)
        self.assertEqual(evaluate_candidate(self.session, self.job, self.job["stagnation"], view())["status"],
                         "needs_input")

    def test_exhausted_real_view_can_request_immediately_but_unframed_math_cannot(self):
        for _ in range(3):
            observe(self.job, estimate("deproject"), [0., 0., 1.], "")
        self.assertEqual(feature_state(self.job, estimate())["count"], 0)
        self.assertIsNone(schedule(self.job, estimate(), 0, session=self.session))
        self.assertNotIn("viewpoint_request", self.job)
        step = estimate("find_object")
        observe(self.job, step, dict(camera="fixed", frame_id="f", occluded=True,
                                    target_visible=False), "target_occluded")
        schedule(self.job, step, 0, session=self.session)
        self.assertEqual(self.job["viewpoint_request"]["count"], 1)
        self.assertFalse(self.cell.backend.writes)

    def test_phase_excludes_grasp_but_allows_a_matching_read(self):
        self.job["phase_contract"] = dict(phase="orientation", action_scope="observe_only",
                                          target_id="part", feature="asymmetric_edge")
        state = dict(epoch=None, target_id="part", feature="asymmetric_edge", located=True)
        trial = dict(view(), tool="probe_grasp", args=dict(arm="rear", camera="left_wrist",
                                                          target="part", tolerance_m=.01))
        result = evaluate_candidate(self.session, self.job, state, trial)
        self.assertTrue(result["reason"].startswith("phase_scope"), result)
        self.assertEqual(evaluate_candidate(self.session, self.job, state, view())["status"], "eligible")
        self.assertFalse(self.cell.backend.writes)

    def test_fresh_crop_gets_one_review_without_renaming_escape(self):
        self.stalled()
        header = dict(tool="capture_keyframe", frames=["b"])
        self.job["fact_nodes"] = dict(image=header, alias=header)
        crop = estimate("inspect_image", args=dict(image="$image", crop_xyxy=[0, 0, 20, 30]))
        self.assertFalse(needs_revision(self.job, crop, self.session))
        observe(self.job, crop, dict(id="reviewed"), "")
        crop["args"].update(image="$alias", scale=2)
        self.assertTrue(needs_revision(self.job, crop, self.session))
        crop["args"]["crop_xyxy"] = [0, 0, 40, 30]
        self.assertFalse(needs_revision(self.job, crop, self.session))
        self.session.pending_images[self.job["id"]] = [dict(id="reviewed")]
        self.job["probes"] = [view()]
        self.assertIsNone(schedule(self.job, crop, 0, session=self.session))
        self.assertFalse(self.job["steps"])

    def test_deferred_symbolic_view_and_step_reference_never_duplicate(self):
        request = self.stalled()
        job = self.job
        candidate = view()
        candidate["args"]["T_base_camera"] = "$pose"
        job.update(steps=[dict(tool="replan")], probes=[candidate])
        self.assertIsNone(schedule_requested(self.session, job, request, 0))
        self.assertEqual(job["probe_guidance"]["rejections"][0]["status"], "needs_input")
        job["facts"]["pose"] = np.eye(4).tolist()
        event = schedule_requested(self.session, job, request, 0)
        self.assertEqual(event["candidate_id"], "proposal")
        self.assertEqual([s["tool"] for s in job["steps"]], ["probe_view", "replan"])
        self.assertEqual(job["steps"][0]["args"]["T_base_camera"], "$pose")
        self.assertNotIn("viewpoint_request", job)
        job["probes"] = [dict(step_ref="original")]
        self.assertIsNone(schedule_requested(self.session, job, request, 1))
        self.assertEqual(job["probe_guidance"]["rejections"][0]["reason"], "original_step_only")
        self.assertFalse(self.cell.backend.writes)

    def test_held_camera_and_object_do_not_gain_a_relative_view(self):
        eye = np.eye(4)
        target = eye.copy()
        target[2, 3] = .15
        shift = eye.copy()
        shift[1, 3] = .05
        self.assertFalse(relative_view_change(eye, shift, target, shift @ target)["changed"])
        self.assertTrue(relative_view_change(eye, shift, target, target)["changed"])
        self.stalled()
        candidate = view()
        candidate["args"]["target"] = dict(instance_id="same", target="part")
        self.job["grasp_baselines"] = dict(left=dict(target=candidate["args"]["target"], lift=dict(held=True)))
        result = evaluate_candidate(self.session, self.job, self.job["stagnation"], candidate)
        self.assertEqual(result["reason"], "co_moving_camera")
        self.assertFalse(self.cell.backend.writes)

    def test_resumed_request_needs_live_pose_but_not_visible_target(self):
        job = self.job
        request = dict(self.stalled(), refresh_required=True, located=False)
        job.update(steps=[dict(tool="replan")], probes=[view()])
        self.assertIsNone(schedule_requested(self.session, job, request, 0))
        self.assertEqual(job["probe_guidance"]["rejections"][0]["reason"], "refresh_camera_pose")
        arm = dict(arm="left", base_T_tcp=np.eye(4).tolist())
        self.cell.frames.static["left_tcp", "left_wrist"] = np.eye(4)
        job["fact_versions"] = {"arm": 1}
        job["fact_nodes"] = dict(arm=dict(tool="get_robot_state", epoch=None, run_epoch=-1,
                calibration=self.cell.revision, status="valid", version=1, deps={}))
        job["facts"]["arm"] = arm
        self.assertIsNone(schedule_requested(self.session, job, request, 0))
        self.assertEqual(job["probe_guidance"]["rejections"][0]["reason"], "refresh_camera_pose")
        job["fact_nodes"]["arm"]["run_epoch"] = job["run_epoch"]
        self.assertIsNone(schedule_requested(self.session, job, request, 0))
        self.assertEqual(job["probe_guidance"]["rejections"][0]["reason"], "unchanged_view")
        job["probes"][0]["args"]["T_base_camera"][0][3] = .01
        self.assertEqual(schedule_requested(self.session, job, request, 0)["probe"], "probe_view")
        self.assertFalse(self.cell.backend.writes)

    def test_preview_with_missing_peer_then_failure_then_valid_alternative(self):
        request = self.stalled()
        job = self.job
        inv = self.cell.inventory
        inv._config["motion_checks"] = dict(enabled=True, inter_arm=dict(model=dict(available=True)))
        for arm in ("left", "rear"):
            inv.devices[arm]["kinematics"] = dict(mocked=True)
        self.cell.frames.static["left_wrist", "left_tcp"] = np.eye(4)
        job["fact_versions"], job["fact_nodes"] = {}, {}
        for arm in ("left", "rear"):
            job["fact_versions"][arm] = 1
            job["fact_nodes"][arm] = dict(tool="get_joints", epoch=None, run_epoch=job["run_epoch"],
                calibration=self.cell.revision, status="valid", version=1, deps={})
            job["facts"][arm] = dict(arm=arm, q_rad=[0.] * 6)
            if arm == "left":
                result = evaluate_candidate(self.session, job, job["stagnation"], view())
                self.assertEqual(result["need_joints"], ["rear"])
        other = view("second")
        other["args"]["T_base_camera"][0][3] = .04
        job["probes"] = [view(), other]
        failure = dict(reachable=False, gaps=["no_feasible_candidate"],
                       candidates=[dict(gaps=["ik_solution_not_found"], failed_sample=44)])
        feasible = dict(reachable=True, gaps=[], collision_checked=True)
        with patch("harness.motion.motion_planner.check_motion", side_effect=[failure, feasible]) as preview:
            event = schedule_requested(self.session, job, request, 0)
        self.assertEqual(preview.call_args.kwargs["peer_q_rad"], [0.] * 6)
        self.assertEqual(event["candidate_id"], "second")
        self.assertEqual(event["alternatives"][0]["failed_sample"], 44)
        self.assertFalse(self.cell.backend.writes)

    def _run_requested(self, deferred):
        from unittest.mock import Mock
        from harness.planner.planning import ModelPlanner
        read = estimate("measure", args=dict(camera="fixed"))
        initial = dict(steps=[read, read, dict(tool="replan")], probes=[],
                       blocker=dict(kind="evidence", reason="The part needs a fresh observation",
                                    missing=["asymmetric_edge"]))
        candidate = dict(view(), expected_gain="Observe the edge from another perspective",
                         verify="Measure the part in the new exposure")
        candidate["args"]["T_base_camera"][0][3] = .01
        reply = dict(probes=[candidate])
        if deferred:
            candidate["args"]["T_base_camera"] = "$optical"
            reply["steps"] = [{"tool": "propose_view", "as": "optical",
                               "args": dict(eye_m=[.01, 0, 0], target_m=[.01, 0, .4], up=[0, -1, 0])},
                              dict(tool="replan")]
        else:
            reply["question"] = "Will a later operation require assistance?"
        model = Mock(side_effect=[initial, reply])
        self.session.planner = ModelPlanner(model, require_plan=False)
        result = self.session.run_task(dict(goal="Move the wrist camera for a new measurement", intent="action",
                                            verification=dict(id="measured", value="$last_probe")))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(model.call_count, 2)
        history = model.call_args.args[1]["history"]
        self.assertEqual(history["viewpoint_request"]["missing_features"], ["asymmetric_edge"])
        self.assertEqual(len(result.actions), 1)
        self.assertAlmostEqual(result.actions[0]["intent"]["args"]["T_base_tcp"][0][3], .01)
        events = self.db.events(result.job_id)
        selected = [e for e in events if e["kind"] == "probe_selected"]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["candidate_id"], "proposal")
        feedback = next(e for e in events if e["kind"] == "probe_feedback")
        self.assertTrue(feedback["execution_success"])
        self.assertIs(feedback["evidence_progress"], False)
        self.assertFalse(any(e["kind"] == "human_request" for e in events))
        self.assertEqual("optical" in result.facts, deferred)
        self.assertNotIn("pending_probe_request", self.db.load(result.job_id))

    def test_probe_only_reply_with_question_selects_one_view(self):
        self._run_requested(deferred=False)

    def test_view_computed_by_r_plan_is_selected_at_replan(self):
        self._run_requested(deferred=True)
