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

    def test_read_only_composite_counts_once_per_estimate(self):
        for i in (1, 2):
            name = "reading_" + str(i)
            self.s.create_skill(name=name, effect="observation", steps=[MEASURE] * i)
            r = self.run_steps([dict(tool=name)], rule=dict(id="present"))
            self.assertEqual(r.status, "SUCCEEDED", r.reason)
            self.assertEqual(self.selected(r), ["probe_view"] * (i-1))

    def test_only_physical_planning_interrupts_another_duplicate(self):
        for physical in (False, True):
            with self.subTest(physical=physical):
                outline = ["Estimate the target position with measure"]
                if physical:
                    outline.append("Use probe_view to change the viewpoint and check the target")
                plan = Mock(side_effect=[dict(outline=outline, estimated_rounds=2, steps=[MEASURE]*3),
                                         dict(steps=[VIEW])])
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
        plan = Mock(side_effect=[
            dict(outline=["Estimate the target position with measure", "Use probe_view to change the viewpoint and check the target"],
                 estimated_rounds=2, steps=[MEASURE, MEASURE, dict(tool="replan")]),
            dict(steps=[dict(MEASURE, **{"as": "reviewed"})], probes=[VIEW])])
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
