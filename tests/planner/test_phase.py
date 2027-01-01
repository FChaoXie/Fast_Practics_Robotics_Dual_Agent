"""Current-stage advancement with simulated pixels, actions and an in-memory journal."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner import phase
from harness.planner.planning import ModelPlanner
from harness.runtime.fact_store import FactStore


def plan(tool="inspect"):
    red = dict(lower=[200, 0, 0], upper=[255, 50, 50])
    args = dict(camera="fixed", criteria=dict(min_valid_pixels=5))
    args["selector" if tool == "inspect" else "target"] = red
    if tool == "probe_view":
        args.update(camera="left_wrist", T_base_camera=np.eye(4).tolist())
    return [
        {"tool": tool, "as": "sample", "target_id": "part", "args": args},
        {"tool": "measure", "as": "extra", "target_id": "part", "optional_for": "adjust",
         "args": dict(camera="fixed", selector=red)},
        dict(tool="set_gripper_width", step_id="adjust", target_id="part", when_true="$sample.quality.ok",
             args=dict(arm="left", width_m=.025)),
        dict(tool="get_gripper_feedback", args=dict(arm="left")),
    ]


class PhaseTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.s = ToolSession(Workcell(*read_cell("sim")), journal=self.log,
                             library=Path(tmp.name), experience_mode="off")
        self.task = dict(goal="Observe the gripper width after the command",
                         verification=dict(id="equals", value="$get_gripper_feedback.width_m", target=.025))

    def observed(self, tool="inspect"):
        job = self.s._create(self.task)
        job.update(steps=plan(tool), version=1, plan_source="model")
        store = FactStore(self.s, job)
        first = job["steps"][0]
        value, error = self.s._run_step(job, first, store.facts, output_key="sample")
        self.assertFalse(error, error)
        store.publish("sample", value, first, "v1/0")
        job.update(position=1, last="sample")
        return job, store.facts

    def test_advance_preserves_paths_and_rechecks_action_before_dispatch(self):
        for tool in ("inspect", "find_object"):
            with self.subTest(tool=tool):
                steps = plan(tool)
                steps.insert(2, {**steps[1], "as": "other"})
                steps[3]["required_features"] = ["median_m"]
                self.s.planner = ModelPlanner(Mock(return_value=dict(probes=[dict(step_ref="adjust")], steps=steps)), require_plan=False)
                result = self.s.run_task(self.task)
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                self.assertEqual([a["path"] for a in result.actions], ["v1/3"])
                self.assertIn("get_gripper_feedback", result.facts)
                self.assertFalse({"extra", "other"}.intersection(result.facts))
                job = self.log.load(result.job_id)
                self.assertEqual(job["phase_skips"], {"v1/1": "adjust", "v1/2": "adjust"})
                history = phase.annotate(job, job["steps"])
                self.assertEqual([i for i, s in enumerate(history) if s.get("skipped")], [1, 2])
                self.assertFalse(any(s.get("skipped") for s in job["steps"]))
                events = self.log.events(result.job_id)
                self.assertEqual(sum(e["kind"] == "phase_advanced" for e in events), 1)
                self.assertEqual(sum(e.get("name") == "capture" and e["kind"] == "tool" for e in events), 1)
                self.assertFalse(any(e["kind"] == "human_request" for e in events))

    def test_use_current_viewpoint_measurement_without_another_exposure(self):
        for tool in ("probe_view", "activate_observe"):
            with self.subTest(tool=tool):
                steps = plan(tool)
                steps[2]["required_features"] = ["point_base_m"]
                self.s.planner = ModelPlanner(Mock(return_value=dict(probes=[dict(step_ref="adjust")], steps=steps)), require_plan=False)
                result = self.s.run_task(self.task)
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                self.assertEqual([a["intent"]["operation"] for a in result.actions],
                                 (["move_l"] if tool == "probe_view" else []) + ["set_gripper_width"])
                self.assertNotIn("extra", result.facts)
                events = self.log.events(result.job_id)
                self.assertEqual(sum(e.get("name") == "capture" and e["kind"] == "tool" for e in events), 1)

    def test_viewpoint_receipt_and_required_geometry_must_match(self):
        job, facts = self.observed("probe_view")
        for field, value in (("state", "IN_FLIGHT"), ("path", "v1/11.view.1"), ("job_id", "other"),
                             ("action_id", "older")):
            with self.subTest(field=field):
                invalid = deepcopy(facts)
                invalid["sample"]["receipt"][field] = value
                self.assertFalse(phase.advance(self.s, job, invalid))
        invalid = deepcopy(facts)
        invalid["sample"]["last_action_id"] = "before_motion"
        self.assertFalse(phase.advance(self.s, job, invalid))
        job["steps"][2]["required_features"] = ["signed_direction"]
        self.assertFalse(phase.advance(self.s, job, facts))

    def test_dispatch_rechecks_features_even_when_optional_reads_ran(self):
        for tool in ("inspect", "probe_view"):
            with self.subTest(tool=tool):
                steps = plan(tool)
                steps[2]["required_features"] = ["signed_direction"]
                self.s.planner = ModelPlanner(Mock(return_value=dict(probes=[dict(step_ref="adjust")], steps=steps)), require_plan=False)
                result = self.s.run_task(self.task)
                self.assertIn("extra", result.facts)
                self.assertIn("missing_feature:signed_direction", result.reason)
                self.assertNotIn("set_gripper_width", [a["intent"]["operation"] for a in result.actions])

    def test_conditional_view_can_measure_a_feature_missing_from_the_first_read(self):
        steps = plan()
        view = plan("probe_view")[0]
        view.update({"as": "closer", "when_true": "$sample.quality.ok", "required_features": ["point_base_m"]})
        steps.insert(1, view)
        steps[3].update(when_true="$closer.quality.ok", required_features=["point_base_m"])
        self.s.planner = ModelPlanner(Mock(return_value=dict(probes=[dict(step_ref="adjust")], steps=steps)), require_plan=False)
        result = self.s.run_task(self.task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertNotIn("point_base_m", result.facts["sample"]["measurement"])
        self.assertIn("point_base_m", result.facts["closer"])
        self.assertNotIn("extra", result.facts)

    def test_future_feature_can_wait_for_its_planned_post_action_sample(self):
        steps = plan()
        preview = steps[1]
        preview.update(target_id="fixture", feature="endpoint")
        later = dict(preview, **{"as": "fixture_end"})
        del later["optional_for"]
        steps.append(later)
        self.s.planner = ModelPlanner(Mock(return_value=dict(probes=[dict(step_ref="adjust")], steps=steps)), require_plan=False)
        result = self.s.run_task(self.task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertNotIn("extra", result.facts)
        self.assertEqual(result.facts["fixture_end"]["last_action_id"], result.actions[0]["id"])
        self.assertEqual([a["path"] for a in result.actions], ["v1/2"])

    def test_mismatched_or_conditional_future_read_cannot_cover_another_feature(self):
        job, facts = self.observed()
        preview = job["steps"][1]
        preview.update(target_id="fixture", feature="endpoint")
        later = dict(preview, **{"as": "fixture_end"})
        del later["optional_for"]
        for changes in (dict(feature="center"), dict(target_id="other"), dict(when_true="$sample.quality.ok"),
                        dict(args=dict(camera="left_wrist")), dict(optional_for="another")):
            with self.subTest(changes=changes):
                changed = deepcopy(job)
                changed["steps"].append(dict(later, **changes))
                self.assertFalse(phase.advance(self.s, changed, facts))
        job["steps"].append(later)
        job["steps"][2]["args"]["width_m"] = "$extra.median_m"
        self.assertFalse(phase.advance(self.s, job, facts))

    def test_final_review_uses_only_current_evidence_without_repeating_the_action(self):
        task = dict(self.task, completion_criteria=["Width is 25 mm."])
        for ref in ("$get_gripper_feedback.width_m", "$extra.median_m", "$sample.measurement.median_m",
                    "$set_gripper_width"):
            with self.subTest(ref=ref):
                checks = [dict(criterion=i, satisfied=True, evidence=[ref], reason="The reading is 25 mm.")
                          for i in range(2)]
                model = Mock(side_effect=[dict(probes=[dict(step_ref="adjust")], steps=plan()), dict(probes=[], assessment=dict(success=True, checks=checks))])
                self.s.planner = ModelPlanner(model, require_plan=False)
                result = self.s.run_task(task)
                self.assertEqual(len(result.actions), 1)
                self.assertEqual(model.call_count, 2)
                history = model.call_args.args[1]["history"]
                self.assertTrue(history["completion"]["review_only"])
                self.assertEqual(set(history["completion"]["evidence"]), {"get_gripper_feedback"})
                self.assertTrue(history["completed"][1]["skipped"])
                self.assertFalse(self.log.load(result.job_id).get("human"))
                if ref == "$get_gripper_feedback.width_m":
                    self.assertEqual(result.status, "SUCCEEDED", result.reason)
                else:
                    self.assertEqual(result.status, "REVIEW")
                    self.assertIn("invalid_or_stale_evidence", result.reason)

    def test_an_invalidated_gate_still_stops_the_command(self):
        self.s.planner = ModelPlanner(Mock(return_value=dict(probes=[dict(step_ref="adjust")], steps=plan())), require_plan=False)
        advance = phase.advance

        def invalidate(session, job, facts):
            if advance(session, job, facts):
                job["fact_nodes"]["sample"]["stale_input"] = True
                return True
            return False

        with patch.object(phase, "advance", side_effect=invalidate):
            result = self.s.run_task(self.task)
        self.assertFalse(result.actions)
        self.assertIn("missing_condition", result.reason)

    def test_no_authority_to_shorten_a_direct_plan(self):
        result = self.s.run_task(dict(self.task, steps=plan()))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertIn("extra", result.facts)
        self.assertNotIn("phase_skips", self.log.load(result.job_id))

    def test_requires_trusted_current_measurement_and_explicit_threshold(self):
        job, facts = self.observed()
        cases = [
            lambda j: j["steps"][0]["args"].pop("criteria"),
            lambda j: j["steps"][0].update(tool="remember"),
            lambda j: j["observation_sources"].clear(),
            lambda j: j["observation_sources"]["sample"].update(supplemental=True),
            lambda j: j["fact_nodes"]["sample"].update(alias=True),
            lambda j: j["fact_nodes"]["sample"].update(path="v0/0"),
            lambda j: j["fact_nodes"]["sample"].update(epoch="old"),
            lambda j: j["fact_nodes"]["sample"].update(calibration="old"),
            lambda j: j["fact_nodes"]["sample"].update(stale_input=True),
            lambda j: j["fact_versions"].update(sample=10),
        ]
        for index, modify in enumerate(cases):
            with self.subTest(index=index):
                changed = deepcopy(job)
                modify(changed)
                self.assertFalse(phase.advance(self.s, changed, facts))
        bad = deepcopy(facts)
        bad["sample"]["quality"]["ok"] = False
        self.assertFalse(phase.advance(self.s, job, bad))
        self.s._latest_exposures.clear()
        self.assertFalse(phase.advance(self.s, job, facts))
        self.assertEqual(job["position"], 1)
        self.assertFalse(self.log.actions(job["id"]))

    def test_retains_required_checks_and_all_remaining_dependencies(self):
        job, facts = self.observed()
        for changes in (dict(optional_for=None), dict(fresh=True), dict(when_true="$sample.quality.ok"),
                        dict(target_id="another"), dict(feature="axis"), dict(scene="another"),
                        dict(evidence_needed=["depth"]), dict(args={"save": True}),
                        *(dict(tool=t) for t in ("inspect_image", "capture_keyframe", "check_quality",
                                                "stop_motion", "estimate_clearance", "get_gripper_feedback",
                                                "inspect", "probe_grasp", "replan"))):
            with self.subTest(changes=changes):
                changed = deepcopy(job)
                changed["steps"][1].update(changes)
                self.assertFalse(phase.advance(self.s, changed, facts))
        for modify in (
            lambda j: j["steps"][2].update(when_true="$sample.measurement"),
            lambda j: j["steps"][2].update(tool="stop_motion"),
            lambda j: j["steps"][2].update(tool="measure"),
            lambda j: j["steps"][2].update(step_id="other"),
            lambda j: j["steps"][3].update(step_id="adjust"),
            lambda j: j["steps"][2]["args"].update(width_m="$extra.median_m"),
            lambda j: j["steps"].append(dict(tool="find_object", args=dict(evidence=["extra"]))),
            lambda j: j["task"]["verification"].update(value="$extra.pixels"),
            lambda j: j.update(probes=[dict(tool="probe_view", args=dict(target="$extra"))]),
            lambda j: j["task"].update(required_effects=["region_depth_statistics"]),
            lambda j: j["task"].update(constraints=dict(tool_policy=dict(
                required_tools={"region_depth_statistics": "measure"}))),
            lambda j: j["task"].update(constraints=dict(tool_policy=dict(disabled_tools=["set_gripper_width"]))),
        ):
            changed = deepcopy(job)
            modify(changed)
            self.assertFalse(phase.advance(self.s, changed, facts))

    def test_recovery_human_scope_images_and_receipts_take_precedence(self):
        job, facts = self.observed()
        for flag in ("operator_scope", "failure", "reobserve", "quality_hold", "parameter_overrides"):
            self.assertFalse(phase.advance(self.s, dict(job, **{flag: {"active": True}}), facts))
        for method in ("has_receipt", "has_dispatched_child"):
            with patch.object(self.log, method, side_effect=lambda _, path: path == "v1/2"):
                self.assertFalse(phase.advance(self.s, job, facts))
        self.s.pending_images[job["id"]] = [dict(id="pending")]
        self.assertFalse(phase.advance(self.s, job, facts))
        self.assertEqual(job["position"], 1)
