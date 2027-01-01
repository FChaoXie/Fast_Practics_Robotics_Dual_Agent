"""Counter, scheduling and baseline tests with synthetic pixels and fake feedback only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from examples.pick_place_offline import Bench, RED
from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.planning import ModelPlanner


VIEW = dict(tool="probe_view", args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist()))
MEASURE = dict(tool="measure", args=dict(camera="fixed", selector=RED))
GRASP = dict(tool="probe_grasp", args=dict(camera="fixed", target=RED, tolerance_m=.001))
LIFT = dict(tool="probe_lift", args=dict(camera="fixed", target=RED, tolerance_m=.001, lift_m=.02))


class ExplorationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.s = ToolSession(self.cell, journal=self.log, library=Path(tmp.name))

    def run_steps(self, steps, probes=(VIEW,), rule=None):
        return self.s.run_task(dict(goal="test", steps=steps, probes=list(probes),
                    verification=rule or dict(id="measured", value="$last_probe")))

    def selected(self, result):
        return [e["probe"] for e in self.log.events(result.job_id) if e["kind"] == "probe_selected"]

    def fixture(self):
        self.cell.backend = Bench()
        self.cell.backend.tcp[2, 3] = .4
        return self.cell.backend

    def test_changing_depth_and_captured_frames_do_not_reset_same_target(self):
        call = self.cell.backend.call
        def noisy(device, op, **args):
            value = call(device, op, **args)
            if op == "capture":
                value["depth"] *= 1 + .001 * self.cell.backend.counts[device]
            return value
        with patch.object(self.cell.backend, "call", side_effect=noisy):
            r = self.run_steps([dict(MEASURE, **{"as": "first"}), dict(tool="capture_multi"), MEASURE])
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertNotEqual(r.facts["first"]["median_m"], r.facts["measure"]["median_m"])
        self.assertEqual(self.selected(r), ["probe_view"])

    def test_complementary_estimates_of_one_target_do_not_trigger_a_probe(self):
        poses = [dict(MEASURE, target_id="part"), dict(tool="capture", **{"as": "frame"}),
                 dict(tool="color_mask", args=dict(image="$frame.rgb", **RED)),
                 dict(tool="point_cloud", args=dict(frame="$frame", mask="$color_mask")),
                 dict(tool="estimate_obb", target_id="part", args=dict(cloud="$point_cloud"))]
        poses.insert(-1, dict(tool="cloud_stats", target_id="part", args=dict(cloud="$point_cloud")))
        poses.append(dict(tool="fit_line", target_id="part", args=dict(cloud="$point_cloud")))
        r = self.run_steps(poses, rule=dict(id="present"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertFalse(self.selected(r))
        self.assertIn("fit_line", r.facts)
        poses[-1]["target_id"] = "different"
        self.assertFalse(self.run_steps(poses, rule=dict(id="present")).actions)

    def test_candidate_selection_uses_the_default_execution_roles(self):
        self.fixture()
        probe = dict(GRASP, args=dict(GRASP["args"], arm="$roles.operator"))
        r = self.run_steps([MEASURE, MEASURE], [probe])
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_grasp"])
        self.assertEqual(r.actions[0]["intent"]["device"], "left")

    def test_view_precedes_trial_grasp_after_two_redundant_estimates(self):
        r = self.run_steps([MEASURE, MEASURE], [GRASP, VIEW])
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_view"])
        self.assertEqual(len(r.actions), 1)

    def test_view_policy_uses_mount_and_prefers_the_observer(self):
        from harness.planner.exploration import observe, schedule
        self.cell.inventory.devices["rear_wrist"] = dict(kind="camera", mounted_on="rear")
        rear = dict(VIEW, args=dict(VIEW["args"], camera="rear_wrist"))
        for forbidden, selected in [(None, rear), ("rear", VIEW)]:
            job = dict(task=dict(probes=[VIEW, rear]), steps=[], version=1, facts={})
            for _ in range(2):
                observe(job, MEASURE, dict(point_base_m=[0., 0., .4]), "")
            def policy(catalog, job, name, *, args, **kw):
                if name == "probe_view" and args["arm"] == forbidden:
                    return "operator_policy"
            with patch("harness.operator.directives.conflict", side_effect=policy):
                self.assertIsNotNone(schedule(job, MEASURE, 0, session=self.s))
            self.assertEqual(job["steps"][0]["args"], selected["args"])
            self.assertNotIn("arm", job["steps"][0]["args"])
            self.assertFalse(self.cell.backend.writes)

    def test_human_ban_and_incomplete_motion_checks_veto_selection(self):
        task = dict(goal="test", steps=[MEASURE, MEASURE], probes=[VIEW],
                    constraints=dict(tool_policy=dict(disabled_tools=["probe_view"])),
                    verification=dict(id="present"))
        self.assertFalse(self.selected(self.s.run_task(task)))
        with patch.object(self.cell.inventory, "dispatch_configuration_gap", return_value="inter_arm_configuration"):
            self.assertFalse(self.selected(self.run_steps([MEASURE, MEASURE], rule=dict(id="present"))))
        self.assertFalse(self.cell.backend.writes)

    def test_authorized_bounded_xy_alignment_remeasures_without_changing_height(self):
        bench = self.fixture()
        bench.attached = True
        self.cell.inventory.devices["left"]["rigid_markers"] = [RED]
        args = dict(GRASP["args"], destination=[.002, 0., .24], axes="xy", max_translation_m=.002)
        alignment = dict(tool="probe_alignment", args=args)
        larger = dict(alignment, args=dict(args, max_translation_m=.006))
        r = self.run_steps([MEASURE, MEASURE], [GRASP, VIEW, larger, alignment], dict(id="present"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_alignment"])
        self.assertEqual(len(r.actions), 1)
        self.assertTrue(r.facts["last_probe"]["aligned"])
        self.assertEqual(self.log.load(r.job_id)["steps"][-1]["args"]["max_translation_m"], .002)
        np.testing.assert_allclose(bench.tcp[:3, 3], [.002, 0., .4])

    def test_view_replaces_unconfirmed_or_rotating_alignment(self):
        args = dict(GRASP["args"], destination=[0., 0., .24], axes="xy", max_translation_m=.002)
        for markers in (False, True):
            if markers:
                self.cell.inventory.devices["left"]["rigid_markers"] = [RED]
                args.update(target_markers=["corner"], destination_markers=["edge"],
                            max_rotation_rad=.1, rotation_tolerance_rad=.01)
            r = self.run_steps([MEASURE, MEASURE], [dict(tool="probe_alignment", args=args), VIEW])
            self.assertEqual(self.selected(r), ["probe_view"])

    def test_filtered_candidates_do_not_hide_eligible_wrist(self):
        step = dict(MEASURE, target_id="slot", feature="axis", scene="socket")
        wrong = dict(VIEW, args=dict(VIEW["args"], T_base_camera=np.diag([-1., -1., 1., 1.]).tolist()))
        probes = [dict(wrong, target_id="peg"), dict(wrong, feature="height"), dict(wrong, scene="table"),
                  dict(wrong, args=dict(wrong["args"], target="peg")),
                  dict(wrong, when_true="$missing.ok"), dict(wrong, args=dict(wrong["args"], extra=1)),
                  dict(VIEW, target_id="slot", feature="axis", scene="socket")]
        r = self.run_steps([step, step], probes)
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_view"])
        self.assertEqual(self.log.load(r.job_id)["steps"][-1]["args"], VIEW["args"])

    def test_same_physical_view_does_not_repeat_through_an_alias(self):
        alias = dict(VIEW, args=dict(VIEW["args"], camera="$roles.wrist", save=True),
                     roles={"wrist": "left_wrist"})
        r = self.run_steps([MEASURE] * 4, [VIEW, alias], dict(id="present"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_view"])
        self.assertEqual(len(r.actions), 1)

    def test_safety_read_and_withdrawn_local_authorization_take_priority(self):
        for tail in ([dict(MEASURE, probes=[])], [MEASURE, dict(tool="get_robot_state")]):
            r = self.run_steps([MEASURE, *tail], [VIEW], dict(id="present"))
            self.assertEqual(r.status, "SUCCEEDED", r.reason)
            self.assertFalse(self.selected(r))
            self.assertFalse(r.actions)

    def test_duplicate_read_before_a_planned_view_never_produces_two_commands(self):
        r = self.run_steps([MEASURE, MEASURE, MEASURE, VIEW], [VIEW], dict(id="present"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertFalse(self.selected(r))
        self.assertEqual(len(r.actions), 1)

    def test_changed_action_epoch_invalidates_stale_probe_selection(self):
        from harness.planner.exploration import observe, schedule
        job = dict(task=dict(probes=[VIEW]), steps=[], version=1, facts={})
        for _ in range(2):
            observe(job, MEASURE, dict(point_base_m=[0., 0., .4]), "", epoch="earlier")
        self.assertIsNone(schedule(job, MEASURE, 0, session=self.s))
        self.assertFalse(job["steps"])
        self.assertIn("Refresh", job["probe_guidance"]["instruction"])

    def test_new_input_version_is_new_evidence(self):
        from harness.planner.exploration import observe
        job = dict(task={}, fact_versions={"points": 1})
        estimate = dict(tool="estimate_obb", target_id="slot", args=dict(cloud="$points"))
        for version, expected in [(1, 1), (2, 1), (2, 2)]:
            job["fact_versions"]["points"] = version
            observe(job, estimate, {"center": [0, 0, .3]}, "")
            self.assertEqual(job["pose_attempts"]["count"], expected)

    def test_locate_and_assembly_count_estimates_only(self):
        for name, args, output in (
            ("locate", {"target": "peg"}, {"objects": [{"point_camera_m": [0, 0, .3]}]}),
            ("measure_assembly", {"part": "peg"}, {"pick_xy": [.1, .2]}),
            ("check_ram_edges", {}, {"left_m": .04, "right_m": .041}),
        ):
            with self.subTest(tool=name), patch.dict(self.s.catalog.handlers, {name: Mock(return_value=output)}):
                step = dict(tool=name, args=args)
                r = self.run_steps([step, step])
                self.assertEqual(r.status, "SUCCEEDED", r.reason)
                self.assertEqual(self.selected(r), ["probe_view"])

    def test_unlocalized_or_ambiguous_target_does_not_trigger_automatic_motion(self):
        for objects in ([], [dict(point_camera_m=[0, 0, .3])] * 2):
            with patch.dict(self.s.catalog.handlers, locate=Mock(return_value=dict(objects=objects))):
                step = dict(tool="locate", args=dict(target="peg"))
                r = self.run_steps([step, step], [GRASP, VIEW], rule=dict(id="present"))
                self.assertFalse(r.actions)
                self.assertFalse(self.log.load(r.job_id)["probe_guidance"]["located"])

    def hide_until_motion(self):
        original = self.cell.backend.call

        def occluded(arm, op, **args):
            frame = original(arm, op, **args)
            if op == "capture" and not self.cell.backend.writes:
                frame["rgb"][:] = 0
            return frame

        return patch.object(self.cell.backend, "call", side_effect=occluded)

    def test_two_occluded_reads_can_reacquire_by_authorized_view_without_contact(self):
        step = dict(MEASURE, target_id="part")
        view = dict(VIEW, target_id="part", args=dict(VIEW["args"], target=RED))
        probes = [dict(GRASP, target_id="part"), dict(LIFT, target_id="part"),
                  dict(VIEW, target_id="other"), VIEW, view]
        task = dict(goal="Locate the part", steps=[step], probes=probes, verification=dict(id="measured"))
        with self.hide_until_motion():
            result = self.s.run(task, advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.selected(result), ["probe_view"])
        self.assertEqual([a["intent"]["operation"] for a in result.actions], ["move_l"])
        events = self.log.events(result.job_id)
        event = next(e for e in events if e["kind"] == "probe_selected")
        self.assertEqual(event["attempts"], 2)
        self.assertTrue(event["retry_original"])
        self.assertEqual(sum(e["kind"] == "tool" and e["name"] == "measure" for e in events), 3)
        self.assertFalse(any(e["kind"] == "human_request" for e in events))
        self.assertEqual(self.log.load(result.job_id)["steps"][0]["args"], view["args"])

    def test_revision_can_authorize_a_new_view_for_the_exhausted_read(self):
        step = dict(MEASURE, target_id="part")
        view = dict(VIEW, target_id="part", feature="center", args=dict(VIEW["args"], target=RED),
                    expected_gain="Expose the hidden part", verify="Measure the part on a fresh frame")
        model = Mock(return_value=dict(steps=[step], probes=[view]))
        task = dict(goal="Locate the part", steps=[step], verification=dict(id="measured"))
        with self.hide_until_motion():
            result = self.s.run(task, advisor=ModelPlanner(model, require_plan=False), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        model.assert_called_once()
        self.assertEqual(self.selected(result), ["probe_view"])
        self.assertEqual(len(result.actions), 1)
        self.assertFalse(self.log.load(result.job_id).get("human"))

    def test_named_view_does_not_repair_invalid_inputs_or_overrule_restrictions(self):
        from harness.planner.exploration import observe, schedule
        step = dict(MEASURE, target_id="part")
        view = dict(VIEW, target_id="part")
        for error, probes in (("missing_extrinsics", [view]), ("stale_frame", [view]),
                              ("target_occluded, missing_intrinsics", [view]),
                              ("target_not_found", [VIEW, dict(view, target_id="fixture")]),
                              ("target_not_found", [dict(view, when_true="$invalid.visible")]),
                              ("target_not_found", [dict(GRASP, target_id="part"), dict(LIFT, target_id="part")])):
            with self.subTest(error=error, probes=probes):
                job = dict(task=dict(probes=probes), steps=[], version=1, facts={})
                for _ in range(2):
                    observe(job, step, {"camera": "fixed"}, error)
                self.assertIsNone(schedule(job, step, 0, session=self.s))
                self.assertFalse(job["steps"])
        self.assertFalse(self.cell.backend.writes)

    def test_new_inspection_quality_is_progress_before_a_probe(self):
        inspection = dict(MEASURE, tool="inspect", args=dict(MEASURE["args"], criteria=dict(min_pixels=1)))
        result = self.run_steps([MEASURE, MEASURE, inspection], [VIEW], dict(id="present"))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertFalse(result.actions)
        self.assertTrue(result.facts["inspect"]["quality"]["ok"])
        self.assertIn("quality_passed", self.log.load(result.job_id)["pose_attempts"]["features"])

    def test_view_does_not_preempt_image_delivery_or_use_stale_geometry(self):
        from harness.planner.exploration import observe, schedule
        view = dict(VIEW, target_id="part")
        self.s.pending_images["review"] = [dict(id="queued")]
        for name, row in (("inspect_image", dict(id="queued")),
                          ("measure", dict(point_camera_m=[0., 0., .4], stale=True))):
            step = dict(tool=name, target_id="part")
            job = dict(id="review", task=dict(probes=[view]), steps=[], version=1, facts={})
            for _ in range(2):
                observe(job, step, row, "")
            self.assertIsNone(schedule(job, step, 0, session=self.s))
            self.assertFalse(job["steps"])

    def test_full_frame_depth_is_not_a_target_for_a_trial_close(self):
        self.fixture()
        measurement = dict(tool="measure", args=dict(camera="fixed"))
        r = self.run_steps([measurement, measurement], [GRASP], dict(id="measured"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertFalse(r.actions)

    def test_distinct_target_scene_motion_and_explicit_next_action(self):
        other = dict(MEASURE, args=dict(camera="fixed", selector={"lower": [0, 0, 200]}))
        for steps in ([MEASURE, other], [MEASURE, dict(MEASURE, scene="elsewhere")],
                      [MEASURE, VIEW, MEASURE], [MEASURE, MEASURE, VIEW],
                      [dict(tool="capture"), dict(tool="capture")]):
            with self.subTest(steps=steps):
                r = self.run_steps(steps, rule=dict(id="present"))
                self.assertEqual(r.status, "SUCCEEDED", r.reason)
                self.assertFalse(self.selected(r))

    def test_read_only_composite_counts_once_per_feature(self):
        for i in (1, 2):
            name = "reading_" + str(i)
            self.s.create_skill(name=name, effect="observation", steps=[MEASURE] * i)
            r = self.run_steps([dict(tool=name)], rule=dict(id="present"))
            self.assertEqual(r.status, "SUCCEEDED", r.reason)
            self.assertFalse(self.selected(r))
            self.assertEqual(self.log.load(r.job_id)["pose_attempts"]["count"], 1)

    def test_only_physical_planning_interrupts_another_duplicate(self):
        for physical in (False, True):
            with self.subTest(physical=physical):
                outline = ["Estimate the target position with measure"]
                if physical:
                    outline.append("Use probe_view to change the viewpoint and check the target")
                plan = Mock(side_effect=[dict(probes=[], outline=outline, estimated_rounds=2, steps=[MEASURE]*3),
                                         dict(probes=[dict(step_ref="view")], steps=[dict(VIEW, step_id="view")])])
                self.s.planner = ModelPlanner(plan)
                r = self.s.run_task(dict(goal="test", verification=dict(id="measured")))
                self.assertEqual(r.status, "SUCCEEDED", r.reason)
                self.assertEqual(plan.call_count, 1 + physical)
                events = self.log.events(r.job_id)
                self.assertEqual(sum(e.get("name") == "measure" for e in events), 3-int(physical))
                if physical:
                    self.assertEqual(plan.call_args.args[1]["history"]["probe_guidance"]["count"], 2)

    def test_unbounded_correction_or_insertion_is_not_an_automatic_probe(self):
        args = dict(target=RED, destination=[0, 0, .4], tolerance_m=.001)
        probes = [dict(tool="probe_alignment", args=args),
                  dict(tool="probe_alignment", args=dict(args, axes="xyz", max_translation_m=.001)),
                  dict(tool="probe_contact"), dict(tool="probe_sim"), dict(tool="move_l"), VIEW]
        r = self.run_steps([MEASURE, MEASURE], probes)
        self.assertEqual(self.selected(r), ["probe_view"])

    def test_accept_probe_added_by_r_before_third_repeat(self):
        read = dict(MEASURE, target_id="part")
        view = dict(VIEW, target_id="part", feature="center",
                    expected_gain="Change projection", verify="Measure at the new view")
        plan = Mock(side_effect=[
            dict(probes=[], outline=["Estimate the target position with measure", "Use probe_view to change the viewpoint and check the target"],
                 estimated_rounds=2, steps=[read, read, dict(tool="replan")]),
            dict(steps=[dict(read, **{"as": "reviewed"})], probes=[view])])
        self.s.planner = ModelPlanner(plan)
        r = self.s.run_task(dict(goal="test", verification=dict(id="measured")))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_view"])
        self.assertEqual(plan.call_count, 2)
        self.assertIn("reviewed", r.facts)

    def test_quality_gate_runs_before_candidate_then_retests_after_view(self):
        call = self.cell.backend.call
        def inaccurate(device, op, **args):
            value = call(device, op, **args)
            if op == "capture" and not self.cell.backend.writes:
                value["depth"][:] = .5
            return value
        quality = dict(tool="check_quality", args=dict(measurement="$measure",
                       criteria=dict(reference_m=.4, max_error_m=.001)))
        with patch.object(self.cell.backend, "call", side_effect=inaccurate):
            r = self.run_steps([MEASURE, MEASURE, quality], [GRASP, VIEW], dict(id="present"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_view"])
        checks = [e for e in self.log.events(r.job_id) if e.get("name") == "check_quality"]
        self.assertEqual([e["output"]["ok"] for e in checks], [False, True])

    def test_bad_wrist_or_bad_pose_do_not_hide_usable_view(self):
        invalid = [dict(tool="probe_view", args=dict(camera="left_wrist", T_base_camera=[[0]])),
                   dict(tool="probe_view", args=dict(VIEW["args"], camera="fixed"))]
        r = self.run_steps([MEASURE, MEASURE], [*invalid, VIEW])
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(len(r.actions), 1)

    def test_pending_other_job_never_queues_probe(self):
        other = self.s._create({"goal": "pending"})
        self.log.submit(self.cell.id, other["id"], "test", {"operation": "move_l"},
                        lambda: dict(state="IN_FLIGHT"))
        r = self.run_steps([MEASURE, MEASURE], rule=dict(id="measured"))
        self.assertFalse(self.selected(r))
        self.assertFalse(self.cell.backend.writes)
        self.assertIn("receipt", self.log.load(r.job_id)["probe_guidance"]["instruction"])

    def test_lift_requires_successful_same_arm_trial_with_live_receipt(self):
        self.fixture()
        wrong = dict(tool="probe_lift", args=dict(LIFT["args"], arm="other"))
        r = self.run_steps([GRASP, MEASURE, MEASURE], [wrong, LIFT], dict(id="grasp"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_lift"])
        self.assertEqual([a["intent"]["device"] for a in r.actions], ["left", "left"])

    def test_trial_grasp_uses_configured_tolerance_only_when_omitted(self):
        for tolerance in (0, None):
            self.fixture()
            args = dict(camera="fixed", target=RED)
            if tolerance is not None:
                args["tolerance_m"] = tolerance
            task = dict(goal="Try grasping", feedback_monitor=dict(grasp_localization_tol_m=.001),
                        steps=[MEASURE, MEASURE], probes=[dict(GRASP, args=args)],
                        verification=dict(id="grasp_candidate" if tolerance is None else "present"))
            result = self.s.run_task(task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertEqual(self.selected(result), ["probe_grasp"] if tolerance is None else [])

    def test_verified_release_allows_fresh_trials_of_same_object(self):
        bench = self.fixture()
        place = dict(tool="place_object", args=dict(GRASP["args"], approach_m=.04, destination=[.015, .006, .4]))
        tcp = bench.tcp.copy()
        tcp[:3, 3] = place["args"]["destination"]
        move = dict(tool="move_l", args=dict(arm="left", T_base_tcp="$task.args.pick_pose"))
        read = dict(MEASURE, target_id="part")
        survey = [read, read, dict(tool="replan")]
        grasp = dict(GRASP, target_id="part", feature="center",
                     expected_gain="Close on the part", verify="Read closing feedback")
        lift = dict(LIFT, target_id="part", feature="center",
                    expected_gain="Measure co-motion", verify="Measure after the lift")
        model = Mock(side_effect=[dict(steps=survey, probes=[grasp]), dict(steps=survey, probes=[lift]),
                                  dict(steps=[dict(place, step_id="place"), dict(move, step_id="move"), *survey],
                                       probes=[dict(step_ref="place"), dict(step_ref="move"), grasp]),
                                  dict(steps=[read, read], probes=[lift])])
        self.s.planner = ModelPlanner(model, require_plan=False)
        result = self.s.run_task(dict(goal="Two grasp cycles", args=dict(pick_pose=tcp.tolist()),
                                      budget=dict(calls=220, requests=6),
                                      verification=dict(id="present")))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.selected(result), ["probe_grasp", "probe_lift"] * 2)
        self.assertEqual([args["width_m"] for op, args in bench.writes if op == "set_gripper_width"], [0., .07, 0.])

    def test_baseline_rechecked_after_stalled_previews(self):
        self.fixture()
        pose = np.eye(4).tolist()
        preview = dict(tool="preview_motion", args=dict(start=pose, end=pose, samples=2))
        r = self.run_steps([GRASP, preview, preview], [LIFT], dict(id="grasp"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_lift"])

    def test_specific_missing_evidence_precedes_optional_motion(self):
        direction = dict(tool="get_robot_state", evidence_needed="Check the end effector orientation first")
        r = self.run_steps([MEASURE, MEASURE, direction], rule=dict(id="present"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertFalse(r.actions)

    def test_grasp_candidate_is_established_after_localization_and_invalidated_on_open(self):
        self.fixture()
        r = self.run_steps([MEASURE, MEASURE], [LIFT, GRASP], dict(id="grasp_candidate"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.selected(r), ["probe_grasp"])
        self.fixture()
        r = self.run_steps([GRASP, dict(tool="set_gripper_width", args=dict(width_m=.06)),
                            MEASURE, MEASURE], [LIFT], dict(id="measured"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertFalse(self.selected(r))
        self.assertEqual(len(r.actions), 2)

    def test_explicit_torque_threshold_cannot_replace_trial_grasp(self):
        bench = self.fixture()
        bench.effort, bench.width, bench.attached = .3, .02, True
        r = self.s.call_tool("probe_lift", **LIFT["args"], contact_effort_nm=.2)
        self.assertIn("missing_grasp_baseline", r["gaps"])
        self.assertFalse(bench.writes)

    def test_same_gap_survives_rewording_method_alias_target_switch_and_restart(self):
        import json
        from harness.planner.exploration import observe, needs_revision, schedule
        job = dict(task=dict(goal="Observe the object then move it", intent="assembly"), plan_source="model",
                   cell=self.cell.id, steps=[], facts={})
        a = dict(tool="measure_region", target_id="slot", args=dict(frame="$first"), evidence_needed="locate")
        b = dict(tool="measure", target_id="slot", args=dict(selector="$renamed"), evidence_needed="try again")
        point = dict(camera="fixed", point_camera_m=[0., 0., .4])
        observe(job, a, point, "")
        observe(job, dict(a, target_id="latch"), point, "")
        job = json.loads(json.dumps(job))
        observe(job, b, point, "")
        self.assertEqual(job["pose_attempts"]["count"], 2)
        self.assertTrue(needs_revision(job, a, self.s))
        self.assertFalse(needs_revision(job, dict(a, feature="normal"), self.s))
        self.assertFalse(needs_revision(job, dict(a, tool="fit_plane"), self.s))
        self.assertFalse(needs_revision(job, dict(a, args=dict(camera="left_wrist")), self.s))
        self.assertIsNone(schedule(job, a, 0, session=self.s, before_repeat=True))
        self.assertTrue(job["probe_guidance"]["alternatives"])
        self.assertFalse(self.cell.backend.writes)
        observe(job, a, point, "", epoch="completed_motion")
        self.assertEqual(job["pose_attempts"]["count"], 1)

    def test_unlocated_no_probe_generates_permitted_static_options_only(self):
        from harness.planner.exploration import observe, schedule
        job = dict(task=dict(goal="Locate", constraints=dict(tool_policy=dict(allowed_cameras=["left_wrist"]))),
                   facts={}, steps=[])
        step = dict(tool="segment", target_id="slot", args=dict(target="slot", camera="fixed"))
        for _ in range(2):
            observe(job, step, {}, "target_not_found")
        self.assertIsNone(schedule(job, step, 0, session=self.s))
        self.assertFalse(job["steps"])
        choices = job["probe_guidance"]["alternatives"]
        self.assertEqual([s["tool"] for s in choices], ["capture_keyframe"])
        self.assertEqual(choices[0]["args"]["camera"], "left_wrist")
        self.assertFalse(self.cell.backend.writes)

    def test_useful_axis_and_changed_source_reset_only_the_relevant_counter(self):
        from harness.planner.exploration import observe
        job = dict(task={})
        step = dict(tool="measure_region", target_id="part", args={})
        point = dict(point_base_m=[0., 0., .4], camera="fixed")
        observe(job, step, point, "")
        observe(job, step, point, "")
        self.assertEqual(job["pose_attempts"]["count"], 2)
        observe(job, dict(step, tool="fit_line"), dict(point, axis=[1., 0., 0.]), "")
        self.assertEqual(job["pose_attempts"]["count"], 1)
        observe(job, step, dict(point, camera="left_wrist"), "")
        self.assertEqual(job["pose_attempts"]["count"], 1)
        observe(job, step, point, "")
        self.assertEqual(job["pose_attempts"]["count"], 2)

    def test_instance_aliases_and_failed_view_summary(self):
        from harness.planner.exploration import observe, schedule
        same = dict(instance_ref=dict(instance_id="selected", target="socket"))
        job = dict(task={}, facts=dict(one=same, two=same), steps=[])
        step = dict(tool="find_object", args=dict(target="$one.instance_ref"))
        other = dict(step, args=dict(target="$two.instance_ref"))
        observe(job, step, dict(camera="fixed"), "occluded")
        observe(job, other, dict(camera="left_wrist"), "missing_depth")
        self.assertIsNone(schedule(job, step, 0, session=self.s))
        guidance = job["probe_guidance"]
        self.assertEqual(guidance["count"], 2)
        self.assertFalse(guidance["alternatives"])
        self.assertEqual(guidance["views"]["fixed"]["result"], "occluded")
        self.assertEqual(guidance["views"]["left_wrist"]["result"], "missing_depth")
        self.assertFalse(self.cell.backend.writes)

    def test_detail_review_accepts_another_view_and_one_corrected_wrapper_not_renaming(self):
        """Replay the relevant shape of #4224 -> #4234. No package or image leaves the process."""
        from harness.planner.exploration import observe, needs_revision
        job = dict(task=dict(intent="assembly", goal="Locate then align"), plan_source="model", steps=[],
                   cell=self.cell.id, facts={}, fact_nodes={})
        for camera in ("fixed", "left_wrist"):
            job["facts"][camera] = dict(camera=camera)
            job["fact_nodes"][camera] = dict(tool="capture_keyframe", frames=[camera])
            job["fact_nodes"][camera+"_crop"] = dict(tool="render_overlay", frames=[camera])
        scope = dict(target_id="slot", feature="slot_key")
        observe(job, dict(tool="to_world", **scope, args=dict(frame="$fixed", uv=[10, 20])), [0., 0., .4], "")
        wrapper = dict(tool="inspect_image", **scope, args=dict(image="$detail"))
        observe(job, wrapper, None, "KeyError: 'rgb'")
        self.assertTrue(needs_revision(job, wrapper, self.s))
        corrected = dict(wrapper, args=dict(image="$detail.result"))
        self.assertFalse(needs_revision(job, corrected, self.s))
        observe(job, corrected, dict(id="detail"), "")
        observe(job, dict(wrapper, args=dict(image="$fixed_crop")), dict(id="crop"), "")
        for i in range(65):
            duplicate = dict(wrapper, args=dict(image="$alias"+str(i)), evidence_needed=f"Try {i}")
            self.assertTrue(needs_revision(job, duplicate, self.s))
        self.assertFalse(needs_revision(job, dict(wrapper, args=dict(image="$left_wrist_crop")), self.s))
        self.assertFalse(self.cell.backend.writes)
