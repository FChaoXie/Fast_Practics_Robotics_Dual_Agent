"""Exercise a real boxed-instance workflow on an offline RGB-D bench."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from harness.perception.models.learned_vision import register
from harness.planner.planning import ModelPlanner
from tests.grasp import test_manipulation_contracts as contracts


class InstanceContinuity(TestCase):
    boxed_task = contracts.ManipulationContracts.boxed_task

    def setUp(self):
        contracts.ManipulationContracts.setUp(self)
        self.hide_after_lift = False
        self.empty_prediction = False
        capture = self.bench.call

        def scene(device, operation, **kwargs):
            result = capture(device, operation, **kwargs)
            if operation == "move_l" and self.bench.fault == "stuck":
                # Keep the block in view but leave it at its original depth.
                self.bench.point[0] = 0.
            if operation == "capture":
                # Give the point fixture a surface, a silhouette and a measured background.
                rgb, depth = result["rgb"], result["depth"]
                y, x = np.argwhere(depth > 0)[0]
                region = np.s_[y-4:y+5, x-5:x+6]
                z = depth[y, x]
                depth[:] = .56
                rgb[region] = [255, 0, 0]
                depth[region] = z
                if self.hide_after_lift and len(self.bench.writes) >= 2:
                    depth[:] = 0
            return result

        def predict(op, frame, target=None, threshold=None):
            if op == "depth":
                return frame["depth"]
            self.boxes.append((frame["frame_id"], frame.get("sam3_box_xyxy")))
            if len(self.boxes) == 1:
                return [frame["rgb"][:, :, 0] == 255], [.95]
            if self.empty_prediction:
                return [], []
            raise RuntimeError("SAM3 unavailable")

        self.bench.call = scene
        register(self.session.catalog, predictor=predict)

    def assert_placed_once(self, result):
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([a["path"].split(".")[-2] for a in result.actions],
                         ["close", "lift", "transport", "lower", "release", "withdraw"])
        self.assertEqual(len(self.bench.writes), 6)
        self.assertFalse(self.bench.attached)
        self.assertGreater(len(self.boxes), 1)
        self.assertEqual(self.boxes[0][1], tuple(self.box))
        selected = result.facts["selected"]["instance_ref"]
        job = self.log.load(result.job_id)
        self.assertEqual(list(job["visual_instances"]), [selected["instance_id"]])
        lift = result.facts["probe_lift"]
        self.assertTrue(lift["held"])
        self.assertEqual(lift["target"], selected)
        self.assertNotEqual(lift["frame_id"], lift["previous_frame_id"])
        self.assertAlmostEqual(lift["measurement"]["rise_check"]["rise_m"], .02)
        self.assertTrue(result.facts["place_object"]["placed"])
        self.assertEqual(result.facts["place_object"]["target"], selected)

    def test_outage_after_initial_box_keeps_one_instance_through_placement(self):
        result = self.session.run_task(self.boxed_task())
        self.assert_placed_once(result)
        self.assertEqual(len({f for f, _ in self.boxes}), len(self.boxes))
        self.assertEqual(self.log.load(result.job_id).get("requests", 0), 0)
        self.assertEqual(result.facts["probe_lift"]["measurement"]["selection"]["reason"], "local")
        self.assertNotIn(result.job_id, self.session.search_failures)

    def test_empty_segmentation_also_uses_local_geometry(self):
        self.empty_prediction = True
        self.assert_placed_once(self.session.run_task(self.boxed_task()))

    def test_measured_failure_to_rise_still_stops_transport(self):
        self.bench.fault = "stuck"
        result = self.session.run_task(self.boxed_task())
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertIn("object_did_not_follow", result.reason)
        self.assertEqual([name for name, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        self.assertNotIn("lift", self.log.load(result.job_id)["grasp_baselines"]["left"])

    def pending(self, *, upload=True):
        self.hide_after_lift = True
        task = self.boxed_task()
        task["constraints"] = dict(allow_image_upload=upload)
        first = self.session.run_task(task)
        self.assertEqual(first.status, "WAITING_INPUT", first.reason)
        self.assertEqual([name for name, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        self.assertNotIn("probe_lift", first.facts)
        self.session._fact_cache.clear()
        return first

    def test_recheck_and_continue_reuses_receipts_after_depth_recovers(self):
        first = self.pending()
        self.hide_after_lift = False
        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "recheck and continue"))
        resumed = self.session.follow(first.job_id, advisor=None, wait=False)
        self.assert_placed_once(resumed)
        self.assertEqual(resumed.actions[:2], first.actions)

    def test_explicit_segment_requirement_cannot_be_overridden_by_fallback(self):
        task = self.boxed_task()
        task["constraints"] = dict(tool_policy=dict(required_tools=dict(semantic_masks="segment")))
        result = self.session.run_task(task)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertGreater(len(self.boxes), 1)
        self.assertFalse(self.bench.writes)

    def review_legacy(self, *, stale=False, upload=True):
        first = self.pending(upload=upload)
        self.hide_after_lift = False
        # Old tasks store a measured footprint but no appearance descriptor.
        job = self.log.load(first.job_id)
        selected = first.facts["selected"]["instance_ref"]
        reference = job["visual_instances"][selected["instance_id"]]
        reference.pop("appearances", None)
        self.log.save(job)
        reviews = []

        def model(_, payload):
            history = payload["history"]
            if "instance_review" not in history:
                return dict(probes=[], advice="Keep the original receipt.", retry_observation=False)
            request = history["instance_review"]
            reviews.append(history)
            frame_id = request["frame_id"] if not stale else first.facts["selected"]["frame_id"]
            return dict(probes=[], same_instance=True, instance_id=selected["instance_id"], frame_id=frame_id,
                        box_xyxy=[91, 31, 102, 40])

        self.assertTrue(self.log.advise(first.job_id, first.version, first.question_id, "recheck only"))
        with patch.object(self.log, "submit", side_effect=AssertionError("unexpected dispatch")) as dispatch:
            reviewed = self.session.follow(first.job_id, advisor=ModelPlanner(model), wait=False)
        dispatch.assert_not_called()
        self.assertEqual(reviewed.actions, first.actions)
        self.assertEqual(reviewed.status, "WAITING_INPUT", reviewed.reason)
        self.assertNotIn("place_object", reviewed.facts)
        for history in reviews:
            request = history["instance_review"]
            self.assertEqual(request["instance_id"], selected["instance_id"])
            self.assertEqual(request["frame_id"], history["images"][0]["frame_id"])
            self.assertEqual(request["regions"]["frame_id"], request["frame_id"])
            self.assertNotIn("depth", history["images"][0])
        return reviewed, reviews

    def test_r_selects_pixels_for_existing_instance_and_e_measures_the_lift(self):
        result, reviews = self.review_legacy()
        self.assertTrue(reviews, result.reason)
        self.assertIn("probe_lift", result.facts, result.reason)
        proof = result.facts["probe_lift"]
        self.assertTrue(proof["held"])
        self.assertEqual(proof["target"], result.facts["selected"]["instance_ref"])
        self.assertTrue(proof["measurement"]["revalidated"])
        self.assertAlmostEqual(proof["measurement"]["rise_check"]["rise_m"], .02)

    def test_stale_r_choice_does_not_create_evidence(self):
        result, reviews = self.review_legacy(stale=True)
        self.assertTrue(reviews)
        self.assertNotIn("probe_lift", result.facts)

    def test_upload_opt_out_prevents_instance_image_review(self):
        result, reviews = self.review_legacy(upload=False)
        self.assertFalse(reviews)
        self.assertNotIn("probe_lift", result.facts)

    def location_task(self, *extra, evidence=("spot",), **options):
        from examples.pick_place_offline import RED
        task = self.boxed_task()
        steps = task["steps"][:2]
        steps[1]["target_id"] = "part"
        steps += [
            {"tool": "capture_keyframe", "as": "current", "args": dict(camera="fixed", arm="left", save=False)},
            {"tool": "measure_region", "as": "spot", "target_id": "part", "args": dict(frame="$current", **RED)},
            *extra,
            {"tool": "find_object", "target_id": "part", "args": dict(
                target="$selected.instance_ref", frame="$current", evidence=list(evidence), **options)},
        ]
        return dict(goal="Locate the selected object", budget={"calls": 40}, steps=steps,
                    constraints=dict(allow_image_upload=True), verification=dict(id="measured"))

    def test_region_centre_reuses_measurement_and_records_true_input_dependencies(self):
        result = self.session.run_task(self.location_task())
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        result_point = result.facts["find_object"]
        self.assertEqual(result_point["instance_ref"], result.facts["selected"]["instance_ref"])
        self.assertEqual(result_point["point_base_m"], result.facts["spot"]["point_camera_m"])
        self.assertEqual(result_point["frame_id"], result.facts["current"]["frame_id"])
        self.assertNotIn("instance_points_camera", result_point)
        self.assertNotIn("held", result_point)
        self.assertEqual(len(self.boxes), 1)
        self.assertEqual(self.bench.frames, 2)
        self.assertFalse(self.bench.writes)
        job = self.log.load(result.job_id)
        self.assertIn("spot", job["fact_nodes"]["find_object"]["deps"])
        from harness.runtime.fact_store import FactStore
        store = FactStore(self.session, job)
        store.invalidate("spot")
        self.assertNotIn("find_object", job["facts"])
        self.assertIn("selected", job["facts"])

    def test_one_cloud_multiple_fits_counts_once_and_preserves_unsigned_axis(self):
        from examples.pick_place_offline import RED
        task = self.location_task(
            {"tool": "color_mask", "as": "colors", "args": dict(image="$current.rgb", **RED)},
            {"tool": "cloud", "as": "points", "args": dict(frame="$current", mask="$colors")},
            {"tool": "estimate_obb", "as": "obb", "target_id": "part", "args": dict(cloud="$points")},
            {"tool": "cloud_stats", "as": "stats", "target_id": "part", "args": dict(cloud="$points")},
            evidence=("spot", "obb", "stats"))
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["independent_sources"], 1)
        self.assertEqual(len(point["selection"]["distances"]), 3)
        self.assertFalse(point["directed"])
        self.assertEqual(point["axis_evidence"], "obb")
        self.assertEqual(len(self.boxes), 1)

    def test_calibrated_cloud_transform_keeps_one_source_and_rejects_literal_pose(self):
        from examples.pick_place_offline import RED
        task = self.location_task(
            {"tool": "color_mask", "as": "colors", "args": dict(image="$current.rgb", **RED)},
            {"tool": "point_cloud", "as": "points", "args": dict(frame="$current", mask="$colors")},
            {"tool": "transform_points", "as": "base", "args": dict(
                points="$points", matrix="$current.T_base_camera")},
            {"tool": "fit_line", "as": "axis", "target_id": "part", "args": dict(cloud="$base")},
            {"tool": "transform_points", "as": "manual", "args": dict(
                points="$points", matrix=np.eye(4).tolist())},
            {"tool": "estimate_obb", "as": "guess", "target_id": "part", "args": dict(cloud="$manual")},
            evidence=())
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertCountEqual(point["measurement_inputs"], ["spot", "axis"])
        self.assertEqual(point["selection"]["independent_sources"], 1)
        self.assertEqual(point["axis_evidence"], "axis")
        self.assertFalse(point["directed"])
        self.assertFalse(result.actions)

    def test_missing_projection_r_picks_current_3d_not_a_new_segmentation(self):
        requests = []
        def select(prompt, payload):
            review = payload["history"]["instance_review"]
            requests.append(review)
            return dict(probes=[], same_instance=True, instance_id=review["instance_id"],
                        frame_id=review["frame_id"], evidence_id="spot",
                        point_camera_m=[123., 123., 123.])
        with patch("harness.perception.active_view._project_instance", return_value=None):
            result = self.session.run(self.location_task(), advisor=ModelPlanner(select), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["candidates"]["spot"]["point_camera_m"], [0., 0., .4])
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["reason"], "reviewed_measurement")
        self.assertEqual(point["point_base_m"], [0., 0., .4])
        self.assertEqual(len(self.boxes), 1)
        self.assertFalse(result.actions)

    def test_rejects_stale_frame_even_with_valid_facts(self):
        result = self.session.run_task(self.location_task(
            {"tool": "capture_keyframe", "as": "newer", "args": dict(camera="fixed", arm="left", save=False)}))
        self.assertNotIn("find_object", result.facts)
        self.assertIn("stale_frame", result.reason)
        self.assertFalse(result.actions)

    def test_different_feature_cannot_supply_current_centre(self):
        task = self.location_task()
        task["steps"][3]["feature"] = "endpoint"
        result = self.session.run_task(task)
        self.assertNotIn("find_object", result.facts)
        self.assertIn("instance_relocalization_required", result.reason)
        self.assertFalse(result.actions)

    def test_tool_requirement_survives_a_valid_alternative(self):
        task = self.location_task()
        task["constraints"]["tool_policy"] = dict(required_tools=dict(semantic_masks="segment"))
        result = self.session.run_task(task)
        self.assertNotIn("find_object", result.facts)
        self.assertGreater(len(self.boxes), 1)
        self.assertFalse(result.actions)

    def test_disabling_segment_keeps_identity_without_replaying_the_original_image(self):
        from harness.runtime.fact_store import FactStore
        from harness.operator.directives import invalidate_conflicts
        result = self.session.run_task(self.location_task())
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        job = self.log.load(result.job_id)
        job["advice"] = "disable segment"
        job["task"]["constraints"]["tool_policy"] = dict(disabled_tools=["segment"])
        store = FactStore(self.session, job)
        invalidate_conflicts(store)
        self.assertEqual(set(job["facts"]["selected"]), {"instance_ref"})
        self.assertEqual(set(job["facts"]["find_object"]), {"instance_ref"})
        step = store.prepare(job["steps"][-1])
        found, error = self.session._run_step(job, step, store.facts, "disabled")
        self.assertFalse(error)
        self.assertEqual(found["instance_ref"], result.facts["selected"]["instance_ref"])
        self.assertEqual(found["selection"]["evidence_id"], "spot")
        self.assertEqual(len(self.boxes), 1)

    def test_region_and_stereo_agree_without_model_review(self):
        capture = self.bench.call
        def stereo(device, operation, **kwargs):
            data = capture(device, operation, **kwargs)
            if operation == "capture" and device == "left_wrist":
                # A 10 mm baseline at 0.4 m depth and f=1000 produces 25 px disparity.
                for key in ("rgb", "depth"):
                    data[key] = np.roll(data[key], -25, axis=1)
                data["T_world_camera"][0, 3] = .01
            return data
        self.bench.call = stereo
        task = self.location_task(
            {"tool": "capture_keyframe", "as": "other", "args": dict(camera="left_wrist", arm="left", save=False)},
            {"tool": "triangulate", "as": "stereo", "target_id": "part", "args": dict(
                frame_a="$current", frame_b="$other", pixel_a=[96, 35], pixel_b=[71, 35], static_scene=True)},
            evidence=("spot", "stereo"), evidence_limits=dict(max_error_px=.1, max_ray_gap_m=.00001, agreement_m=.001))
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        selection = result.facts["find_object"]["selection"]
        self.assertEqual(selection["independent_sources"], 2)
        self.assertAlmostEqual(selection["distances"][0]["dz_m"], 0)
        self.assertAlmostEqual(selection["distances"][0]["xy_m"], 0)
        self.assertFalse(result.actions)
        self.assertEqual(self.log.load(result.job_id).get("requests", 0), 0)

    def test_competing_measurements_require_an_explicit_current_choice(self):
        requests = []
        def select(prompt, payload):
            request = payload["history"]["instance_review"]
            requests.append(request)
            return dict(probes=[], same_instance=True, instance_id=request["instance_id"],
                        frame_id=request["frame_id"], evidence_id="spot")
        task = self.location_task(
            {"tool": "measure_region", "as": "other", "target_id": "part",
             "args": dict(frame="$current", roi=[10, 10, 6, 4])}, evidence=("spot", "other"))
        result = self.session.run(task, advisor=ModelPlanner(select), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["diagnostic"]["independent_sources"], 1)
        self.assertAlmostEqual(requests[0]["diagnostic"]["distances"][0]["dz_m"], .16)
        self.assertEqual(result.facts["find_object"]["point_camera_m"], [0., 0., .4])
        self.assertFalse(result.actions)

    def test_one_measured_cloud_with_local_identity_needs_no_region_fact_or_model(self):
        from examples.pick_place_offline import RED
        task = self.location_task(
            {"tool": "color_mask", "as": "colors", "args": dict(image="$current.rgb", **RED)},
            {"tool": "point_cloud", "as": "points", "args": dict(frame="$current", mask="$colors")},
            {"tool": "estimate_obb", "as": "obb", "target_id": "part", "args": dict(cloud="$points")},
            evidence=("obb",))
        del task["steps"][3]
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["evidence_id"], "obb")
        self.assertEqual(point["quality"]["depth_metric"], "point_camera_z")
        self.assertNotIn("median_m", point)
        self.assertNotIn("instance_points_camera", point)
        self.assertEqual(len(self.boxes), 1)

    def test_missing_projection_can_use_reviewed_depth_surface_only(self):
        task = self.location_task(evidence=())
        del task["steps"][3]
        reviewed = []
        def select(prompt, payload):
            request = payload["history"]["instance_review"]
            reviewed.append(request)
            return dict(probes=[], same_instance=True, instance_id=request["instance_id"],
                        frame_id=request["frame_id"], evidence_id="surface_0")
        with patch("harness.perception.active_view._project_instance", return_value=None):
            result = self.session.run(task, advisor=ModelPlanner(select), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["reason"], "reviewed_surface")
        self.assertEqual(point["point_camera_m"], reviewed[0]["candidates"]["surface_0"]["point_camera_m"])
        self.assertEqual(point["instance_ref"], result.facts["selected"]["instance_ref"])
        self.assertEqual(len(self.boxes), 1)
        self.assertFalse(result.actions)

    def test_repeated_box_new_wording_preserves_exact_instance_with_one_pixel_change(self):
        def segment(op, frame, text, threshold):
            return [frame["rgb"][:, :, 0] == 255], [.95]
        register(self.session.catalog, predictor=segment)
        task = self.location_task()
        first = task["steps"][1]
        task["steps"] = task["steps"][:2] + [
            {**first, "as": "again", "args": {**first["args"], "target": "red object",
                                              "box_xyxy": [90, 29, 105, 44]}},
            {**first, "as": "different", "target_id": "another_part"}]
        task["verification"] = dict(id="present")
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        original = result.facts["selected"]["instance_ref"]
        self.assertEqual(original, result.facts["again"]["instance_ref"])
        self.assertEqual(result.facts["again"]["instance_version"], 2)
        self.assertNotEqual(original, result.facts["different"]["instance_ref"])
        self.assertEqual(len(self.log.load(result.job_id)["visual_instances"]), 2)

    def test_overlapping_prompt_boxes_cannot_merge_disjoint_measured_instances(self):
        def segment(op, frame, text, threshold):
            mask = frame["rgb"][:, :, 0] == 255
            if text == "right":
                mask[:, :96] = False
            else:
                mask[:, 96:] = False
            return [mask], [.99]
        register(self.session.catalog, predictor=segment)
        task = self.location_task()
        first = task["steps"][1]
        task["steps"] = task["steps"][:2] + [
            {**first, "as": "other", "args": {**first["args"], "target": "right"}}]
        task["verification"] = dict(id="present")
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertNotEqual(result.facts["selected"]["instance_ref"], result.facts["other"]["instance_ref"])

    def test_save_existing_evidence_without_recapture(self):
        from pathlib import Path
        task = self.location_task(save=True)
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["evidence_id"], "spot")
        self.assertTrue(Path(point["keyframe_path"]).exists())
        self.assertEqual(self.bench.frames, 2)
        self.assertEqual(len(self.boxes), 1)

    def cross_view_task(self, *, arm="left", **limits):
        from examples.pick_place_offline import RED
        capture = self.bench.call

        def stereo(device, operation, **kwargs):
            data = capture(device, operation, **kwargs)
            if operation == "capture" and device == "left_wrist":
                for key in ("rgb", "depth"):
                    data[key] = np.roll(data[key], -25, axis=1)
                data["T_world_camera"][0, 3] = .01
            return data

        self.bench.call = stereo
        return self.location_task(
            {"tool": "capture_keyframe", "as": "side", "args": dict(camera="left_wrist", arm=arm, save=False)},
            {"tool": "measure_region", "as": "side_spot", "target_id": "part", "args": dict(frame="$side", **RED)},
            evidence=("side_spot", "spot"), evidence_limits=dict(agreement_m=.001, **limits))

    def test_independent_cameras_agree_only_after_translation_into_shared_base(self):
        result = self.session.run_task(self.cross_view_task(max_time_delta_s=1))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["independent_sources"], 2)
        self.assertAlmostEqual(point["selection"]["distances"][0]["xy_m"], 0)
        self.assertAlmostEqual(result.facts["side_spot"]["point_camera_m"][0], -.01)
        self.assertEqual(point["camera"], "fixed")
        self.assertAlmostEqual(point["point_base_m"][0], 0)
        self.assertCountEqual(point["frame_ids"], [result.facts[k]["frame_id"] for k in ("side", "current")])
        self.assertEqual(self.log.load(result.job_id).get("requests", 0), 0)
        self.assertFalse(result.actions)

    def test_cross_view_time_mismatch_rejects_requested_measurement(self):
        result = self.session.run_task(self.cross_view_task(max_time_delta_s=.5))
        self.assertIn("instance_relocalization_required", result.reason)
        self.assertNotIn("find_object", result.facts)
        self.assertFalse(result.actions)

    def test_cross_view_requires_time_correspondence(self):
        result = self.session.run_task(self.cross_view_task())
        self.assertIn("instance_relocalization_required", result.reason)
        self.assertFalse(result.actions)

    def test_cross_view_accepts_explicit_static_scene(self):
        result = self.session.run_task(self.cross_view_task(static_scene=True))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["find_object"]["selection"]["independent_sources"], 2)
        self.assertFalse(result.actions)

    def test_static_scene_does_not_authorize_mismatched_base(self):
        result = self.session.run_task(self.cross_view_task(arm="rear", static_scene=True))
        self.assertIn("instance_relocalization_required", result.reason)
        self.assertNotIn("find_object", result.facts)
        self.assertFalse(result.actions)

    def test_camera_axis_rotates_without_translation_and_base_cloud_is_not_transformed_twice(self):
        from examples.pick_place_offline import RED
        task = self.cross_view_task(static_scene=True)
        capture = self.bench.call

        def rotated(device, operation, **kwargs):
            data = capture(device, operation, **kwargs)
            if operation == "capture" and device == "left_wrist":
                data["T_world_camera"][:2, :] = [[0., -1., 0., 0.], [1., 0., 0., .01]]
            return data

        self.bench.call = rotated
        task["steps"][-1:-1] = [
            dict(tool="color_mask", **{"as": "mask"}, args=dict(image="$side.rgb", **RED)),
            dict(tool="point_cloud", **{"as": "points"},
                 args=dict(frame="$side", mask="$mask", T_reference_camera="$side.T_base_camera")),
            dict(tool="fit_line", **{"as": "edge"}, target_id="part", args=dict(cloud="$points"))]
        task["steps"][-1]["args"]["evidence"].append("edge")
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        point = result.facts["find_object"]
        self.assertEqual(point["selection"]["independent_sources"], 2)
        self.assertEqual(point["axis_evidence"], "edge")
        np.testing.assert_allclose(np.abs(point["axis_base"]), [0., 1., 0.], atol=1.e-7)
        np.testing.assert_allclose(point["point_base_m"], [0., 0., .4], atol=1.e-7)
        self.assertFalse(result.actions)

    def test_v64_channel_axis_review_is_position_only_and_does_not_prove_latches(self):
        """Reconstruct v64/24–31 and /42 (#4552) with synthetic depth, no archived pixels."""
        task = self.location_task(evidence=())
        current = task["steps"][2]
        current["args"]["camera"] = "left_wrist"
        find = task["steps"][-1]
        find["args"].pop("evidence")  # Automatic discovery was used at v64/42.
        task["steps"] = task["steps"][:3] + [
            {"tool": "point_cloud", "as": "base_cloud", "args": dict(
                frame="$current", T_reference_camera="$current.T_base_camera")}]
        for region, lower, upper in (("channel", -.003, .003), ("upper_latch", -.003, -.001),
                                     ("lower_latch", .001, .003)):
            scope = {"target_id": "part"}
            if region != "channel":
                scope["feature"] = region
            task["steps"] += [
                {"tool": "crop_cloud", "as": region, **scope, "args": dict(
                    cloud="$base_cloud", lower=[-.003, lower, .39], upper=[.003, upper, .41])},
                {"tool": "cloud_stats", "as": region+"_support", **scope, "args": dict(cloud="$"+region)}]
            if region == "channel":
                task["steps"].append({"tool": "fit_line", "as": "channel_axis", **scope,
                                      "args": dict(cloud="$channel")})
        task["steps"].append(find)
        reviews = []

        def choose_axis(prompt, payload):
            review = payload["history"]["instance_review"]
            reviews.append(review)
            return dict(probes=[], same_instance=True, instance_id=review["instance_id"], frame_id=review["frame_id"],
                        evidence_id="channel_axis", held=True, directed=True)

        # No trustworthy prediction in the new wrist view. Only measured candidates qualify.
        with patch("harness.perception.active_view._project_instance", return_value=None):
            result = self.session.run(task, advisor=ModelPlanner(choose_axis), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(reviews), 1)
        self.assertCountEqual(reviews[0]["candidates"], ["channel_axis", "channel_support"])
        point = result.facts["find_object"]
        self.assertTrue(point["position_only"])
        self.assertFalse(point["directed"])
        self.assertNotIn("held", point)
        self.assertEqual(point["selection"]["reason"], "reviewed_measurement")
        self.assertEqual(point["selection"]["independent_sources"], 1)
        self.assertEqual(point["selection"]["evidence_id"], "channel_axis")
        self.assertEqual(point["instance_ref"], result.facts["selected"]["instance_ref"])
        self.assertEqual(point["frame_ids"], [result.facts["current"]["frame_id"]])
        self.assertEqual(len(self.boxes), 1)
        self.assertFalse(result.actions)
