"""Two calibrated synthetic wrists, offline planners and an in-memory journal."""
from tests.replies import human_choice
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from examples.pick_place_offline import Bench, RED
from harness import Journal, ToolSession, Workcell, read_cell
from harness.perception.models.learned_vision import register
from harness.resilience.independent import collect_siblings
from harness.resilience.recovery import repair_state
from harness.resilience.viewpoint import missing_observation, view_request


class ViewHandoff(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        config, calibration = read_cell("sim")
        config["devices"].append(dict(id="rear_wrist", kind="camera", mounted_on="rear"))
        base = np.eye(4)
        base[:3, 3] = [.1, .1, .1]
        config["frames"] = [dict(target="world", source="rear_base", matrix=base.tolist())]
        self.bench = Bench()
        self.cell = Workcell(config, calibration, self.bench)
        self.session = ToolSession(self.cell, journal=self.log, library=Path(tmp.name) / "library",
                                   experience_mode="off")
        self.supervisor = SimpleNamespace(session=self.session, advisor=None)
        self.occluded = set()
        self.calls = []
        call = self.bench.call

        def scene(device, operation, **args):
            self.assertIn(operation, {"get_end_pose", "capture"})
            result = call(device, operation, **args)
            if operation == "capture":
                self.calls.append(device)
                if device in self.occluded:
                    result["rgb"][:] = 0
                result["T_world_camera"] = np.array([[0., -1., 0., .5], [1., 0., 0., -.2],
                                                      [0., 0., 1., .2], [0., 0., 0., 1.]])
            return result

        self.bench.call = scene

    def failed(self, camera="left_wrist", *, target=RED, tool="find_object"):
        job = self.session._create(dict(goal="Inspect the part", budget={"calls": 50}))
        step = dict(tool=tool, target_id="part", args=dict(camera=camera, target=target))
        job.update(steps=[step], failure=dict(step=step, error="target_not_found", recovery_stage="vision"))
        self.log.save(job)
        return job

    def test_both_wrist_directions_fixed_source_and_swapped_roles(self):
        cases = (("left", "left_wrist", "rear_wrist"), ("left", "rear_wrist", "left_wrist"),
                 ("rear", "rear_wrist", "left_wrist"), ("rear", "fixed", "left_wrist"))
        for arm, source, alternate in cases:
            with self.subTest(operator=arm, source=source):
                self.occluded = {source}
                self.calls.clear()
                roles = {"operator": arm, "observer": "rear" if arm == "left" else "left"}
                step = dict(tool="find_object", target_id="part", roles=roles,
                            args=dict(target=RED, camera=source, arm=arm))
                advisor = Mock(spec=["plan"])
                advisor.plan.return_value = dict(probes=[], steps=[dict(step, args=dict(step["args"], camera=alternate))])
                task = dict(goal="Inspect the part", steps=[step], verification={"id": "measured"})
                result = self.session.run(task, advisor=advisor, wait=False)
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                advisor.plan.assert_called_once()
                h = advisor.plan.call_args.args[-1]
                handoff = h["failure"]["independent_observations"]["handoff"]
                self.assertIn(handoff["binding"], h["facts"])
                self.assertNotIn("find_object", h["facts"])
                self.assertEqual(handoff["arm"], arm)
                self.assertEqual(handoff["camera"], alternate)
                self.assertEqual(self.calls, [source, alternate])
                value = result.facts["find_object"]
                self.assertEqual(value["frame_id"], handoff["frame_id"])
                self.assertEqual(value["measurement_inputs"], [handoff["binding"]])
                expected = [.5, -.2, .6] if arm == "left" else [.4, -.3, .5]
                np.testing.assert_allclose(value["point_base_m"], expected)
                self.assertFalse(result.actions)
                self.assertEqual(self.log.load(result.job_id).get("human", 0), 0)

    def test_read_only_instance_copy_and_checkpoint_never_replace_outer_state(self):
        target = dict(target="part", instance_id="id")
        job = self.failed(target=target)
        track = dict(arm="left", target="part", calibration=self.cell.revision, points=[])
        job.update(visual_instances=dict(id=deepcopy(track), unrelated={"target": "other"}),
                   search_recovery=dict(saved="outer"))
        self.log.save(job)
        original = self.session.catalog.handlers["find_object"]

        def locate(ctx, **kwargs):
            tracks = ctx.job["visual_instances"]
            self.assertEqual(set(tracks), {"id"})
            tracks["id"]["arm"] = "changed"
            ctx.call("get_end_pose", arm="left")
            snapshot = self.log.load(job["id"])
            self.assertEqual(snapshot["visual_instances"], job["visual_instances"])
            self.assertEqual(snapshot["search_recovery"], job["search_recovery"])
            self.assertEqual(snapshot["calls"], ctx.job["calls"])
            output = original(ctx, **dict(kwargs, target=RED))
            return dict(output, target=target, instance_ref=target, axis_camera=[1., 0., 0.],
                        T_camera_object=np.eye(4).tolist())

        with patch.dict(self.session.catalog.handlers, find_object=locate):
            self.assertIsNone(collect_siblings(self.supervisor, job))
        evidence = job["failure"]["independent_observations"]["handoff"]
        value = job["facts"][evidence["binding"]]
        self.assertEqual(value["instance_ref"], target)
        np.testing.assert_allclose(value["axis_base"], [0, 1, 0])
        np.testing.assert_allclose(value["T_base_object"], value["T_base_camera"])
        self.assertEqual(job["visual_instances"]["id"], track)
        self.assertEqual(job["position"], 0)
        self.assertEqual(job["captures"], 1)
        self.assertFalse(self.log.actions(job["id"]))

    @patch.dict("os.environ", HARNESS_SAVE_SAM3="0")
    def test_boxed_instance_keeps_its_identity_and_reuses_the_new_exposure(self):
        call = self.bench.call

        def object_scene(device, operation, **kwargs):
            result = call(device, operation, **kwargs)
            if operation == "capture":
                result["depth"][:] = .55
                if device == "left_wrist":
                    result["rgb"][:] = 0
                else:
                    result["rgb"][31:40, 91:102] = [255, 0, 0]
                    result["depth"][31:40, 91:102] = .4
            return result

        def segment(frame, target, threshold):
            mask = frame["rgb"][:, :, 0] == 255
            return ([mask], [.99]) if mask.any() else ([], [])

        self.bench.call = object_scene
        register(self.session.catalog, segmenter=segment)
        step = dict(tool="find_object", target_id="clip",
                    args=dict(camera="left_wrist", arm="left", target="$selected.instance_ref"))
        steps = [dict(tool="capture_keyframe", args=dict(camera="fixed", arm="left", save=False)),
                 {"tool": "segment", "as": "selected", "target_id": "clip",
                  "args": dict(frame="$capture_keyframe", target="clip", box_xyxy=[90, 30, 105, 44])}, step]
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = dict(probes=[], steps=[dict(step, args=dict(step["args"], camera="rear_wrist"))])
        task = dict(goal="Check the clip", steps=steps, verification=dict(id="measured"))
        result = self.session.run(task, advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.calls, ["fixed", "left_wrist", "rear_wrist"])
        ref = result.facts["selected"]["instance_ref"]
        self.assertEqual(result.facts["find_object"]["instance_ref"], ref)
        self.assertEqual(list(self.log.load(result.job_id)["visual_instances"]), [ref["instance_id"]])
        self.assertTrue(result.facts["find_object"]["measurement_inputs"])
        self.assertFalse(result.actions)

    def test_unbound_views_recover_locally_or_ask_r_once_when_all_are_occluded(self):
        for visible in (True, False):
            with self.subTest(visible=visible):
                self.calls.clear()
                self.occluded = {"fixed", "left_wrist"}
                if not visible:
                    self.occluded.add("rear_wrist")
                advisor = Mock(spec=["plan"])
                advisor.plan.return_value = human_choice("Can you remove the occluder?")
                step = dict(tool="find_object", args=dict(target=RED), target_id="clip")
                task = dict(goal="Check the clip", steps=[step], verification=dict(id="measured"))
                result = self.session.run(task, advisor=advisor, wait=False)
                self.assertEqual(self.calls, ["fixed", "left_wrist", "rear_wrist"])
                self.assertEqual(result.status, "SUCCEEDED" if visible else "WAITING_INPUT", result.reason)
                self.assertEqual(advisor.plan.call_count, int(not visible))
                self.assertEqual(self.log.load(result.job_id).get("human", 0), int(not visible))
                self.assertFalse(result.actions)

    def test_do_not_publish_when_paused_or_calibration_missing_or_identity_conflicts(self):
        original = self.session.catalog.handlers["find_object"]
        for case in ("pause", "missing", "wrong_target", "wrong_frame", "wrong_point"):
            with self.subTest(case=case):
                job = self.failed()

                def bad_read(ctx, **kwargs):
                    result = original(ctx, **kwargs)
                    if case == "pause":
                        self.log.signal(job["id"], "pause")
                    elif case == "missing":
                        result.pop("T_base_camera")
                    elif case == "wrong_target":
                        result["target"] = "other"
                    elif case == "wrong_frame":
                        result["frame_id"] = "obsolete"
                    else:
                        result["point_base_m"][0] += .01
                    return result

                with patch.dict(self.session.catalog.handlers, find_object=bad_read):
                    status = collect_siblings(self.supervisor, job)
                self.assertEqual(status, "pause" if case == "pause" else None)
                self.assertFalse(job["facts"])
                self.assertFalse(job["failure"]["independent_observations"]["handoff"])

    def test_camera_ban_unknown_human_guidance_and_once_scope(self):
        job = self.failed()
        job["task"]["constraints"] = dict(disabled_cameras=["rear_wrist"])
        self.assertEqual(view_request(self.session, job)["camera"], "fixed")
        job["task"]["constraints"] = dict(allowed_cameras=["left_wrist"])
        self.assertIsNone(view_request(self.session, job))
        job["task"]["constraints"] = {}
        job["operator_scope"] = dict(mode="once")
        self.assertIsNone(view_request(self.session, job))
        job.pop("operator_scope")
        job["human_advice"] = [dict(text="Keep my original viewing constraints.", status="active")]
        self.assertFalse(view_request(self.session, job)["automatic"])
        collect_siblings(self.supervisor, job)
        self.assertFalse(self.calls)

    def test_cannot_assign_grasp_review_to_alternate_wrist(self):
        for tool in ("check_holding", "probe_lift", "verify_grasp", "probe_grasp"):
            job = self.failed(tool=tool)
            job["failure"]["origin"] = dict(tool="segment", camera="left_wrist", target="part")
            self.assertIsNone(view_request(self.session, job))
            self.assertIsNone(collect_siblings(self.supervisor, job))
        self.assertFalse(self.calls)

    def test_nested_motion_skill_only_collects_localization_and_keeps_gate(self):
        job = self.failed(tool="place_object")
        job["failure"]["origin"] = dict(tool="find_object", target=RED, camera="rear_wrist")
        job["steps"].append(dict(tool="capture", args=dict(camera="fixed")))
        job["quality_hold"] = deepcopy(job["steps"][0])
        self.assertIsNone(collect_siblings(self.supervisor, job))
        self.assertEqual(self.calls, ["left_wrist"])
        self.assertTrue(job["failure"]["independent_observations"]["handoff"])
        self.assertEqual(job["quality_hold"], job["steps"][0])
        self.assertEqual(job["position"], 0)
        self.assertFalse(self.log.actions(job["id"]))

    def test_feature_gap_overrules_global_quality_but_never_fabricates_an_axis(self):
        job = self.failed(tool="evaluate_view")
        step = job["steps"][0]
        gaps = missing_observation(self.session, job, step, dict(ok=True, valid_fraction=1.,
                                                                missing_features=["axis"]))
        self.assertEqual(gaps, ["missing_feature:axis"])
        self.assertEqual(missing_observation(self.session, job, dict(step, required_features=["axis_base"]),
                                             dict(ok=True, point_base_m=[.1, .2, .3])),
                         ["missing_feature:axis_base"])
        job["failure"]["error"] = gaps[0]
        self.assertEqual(view_request(self.session, job)["feature"], "axis")
        collect_siblings(self.supervisor, job)
        self.assertFalse(job["facts"])
        self.assertIn("other_wrist_regions", job["failure"]["independent_observations"]["successes"])

    def test_failed_captures_share_attempt_history_and_the_original_allowance(self):
        job = self.failed()
        job["failure"].update(incident_id="search", attempted_reads=[
            dict(tool="find_object", camera="left_wrist", reason="target_not_found")])
        job["steps"].extend([dict(tool="capture", args={"camera": "fixed"}, **{"as": key})
                             for key in ("f1", "f2")])
        used, _ = repair_state(job, self.session.catalog)
        with patch.object(self.cell, "capture", side_effect=OSError("camera offline")) as capture:
            collect_siblings(self.supervisor, job)
        self.assertEqual(capture.call_count, 2)
        attempts = job["failure"]["attempted_reads"]
        self.assertEqual(attempts, job["recovery_incidents"]["search"]["attempted_reads"])
        self.assertIn(dict(tool="capture", camera="fixed", reason="OSError"), attempts)
        self.assertIn(dict(tool="capture_keyframe", camera="rear_wrist", reason="OSError"), attempts)
        self.assertEqual(used, {"local": 1, "model": 0})
        self.assertFalse(job["facts"])

    def test_no_wrist_ping_pong_after_reload_or_reworded_request(self):
        self.occluded = {"rear_wrist", "fixed", "left_wrist"}
        job = self.failed()
        collect_siblings(self.supervisor, job)
        self.assertEqual(self.calls, ["rear_wrist"])
        job = self.log.load(job["id"])
        step = job["steps"][0]
        step["args"]["camera"] = "rear_wrist"
        step["evidence_needed"] = "Search for the same component from another angle"
        job["failure"] = dict(step=step, error="target_occluded", recovery_stage="vision", incident_id="next")
        self.assertEqual(view_request(self.session, job)["camera"], "fixed")
        collect_siblings(self.supervisor, job)
        self.assertEqual(self.calls, ["rear_wrist", "fixed"])
        job["failure"]["step"]["args"]["camera"] = "fixed"
        self.assertIsNone(view_request(self.session, job))
        self.assertFalse(job["facts"])
        self.assertFalse(self.log.actions(job["id"]))
