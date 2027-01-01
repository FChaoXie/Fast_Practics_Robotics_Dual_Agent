"""Cross-entry regressions. All actions and images originate from the in-memory simulator."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.advice import remember_advice, search_hint
from harness.registry.catalog import Catalog
from harness.validation.completion import intent
from harness.runtime.journal import encode
from harness.planner.planning import ModelPlanner
from harness.planner.planning_context import capability_index
from harness.planner.progress import reasoning, tool_stage
from harness.registry.tool_contracts import CATEGORY, CATEGORIES, CANONICAL

READ = {"tool": "get_gripper_feedback", "as": "jaw"}
WRITE = {"tool": "set_gripper_width", "args": {"width_m": .01}}
MOVE = {"tool": "move_j", "args": {"q_rad": [.1] * 6}}
VIEW = {"tool": "probe_view", "args": {"camera": "left_wrist", "T_base_camera": np.eye(4).tolist()}}
CHECK = {"tool": "check_quality", "args": {"measurement": "$measure",
         "criteria": {"reference_m": .4, "max_error_m": .001}}}


def action_plan(*steps, **fields):
    """Reference each modeled physical step once, retaining its original position."""
    rows, probes = [], []
    for step in steps:
        if step["tool"] in {"move_j", "probe_view", "set_gripper_width", "pick_object"}:
            step = dict(step, step_id=f"action_{len(rows)}")
            probes.append(dict(step_ref=step["step_id"]))
        rows.append(step)
    return dict(steps=rows, probes=probes, **fields)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.s = ToolSession(self.cell, journal=self.db)

    def test_registry_partition_lookup_aliases_and_summary(self):
        c = self.s.catalog
        self.assertEqual(len(CATEGORIES), 11)
        self.assertEqual(set(c.specs), set(CATEGORY))
        self.assertEqual(len(c.specs), 120)
        for category, label in CATEGORIES.items():
            group = self.s.search(category=category)
            self.assertTrue(group)
            self.assertEqual(group, self.s.search(category=label))
            self.assertTrue(all(row["category"] == category for row in group))
        for name, preferred in CANONICAL.items():
            with self.subTest(alias=name):
                a, b = self.s.resolve(name), self.s.resolve(preferred)
                for field in ("category", "canonical", "recovery_stage", "evidence", "writes", "effect", "side_effects"):
                    self.assertEqual(a[field], b[field], field)
        self.assertEqual(tool_stage(c, "robot_ik"), tool_stage(c, "solve_ik"))
        self.assertEqual(tool_stage(c, "check_inter_arm_collision"), "geometry")
        rows = self.s.search(resolve=True)
        for row in rows:
            described = c.describe(row["name"])
            for key in ("writes", "side_effects", "retry_safe"):
                self.assertEqual(row[key], described[key])
        summary = capability_index(rows)
        self.assertLess(len(encode(summary)), len(encode(rows)))
        self.assertEqual({r["name"] for r in summary}, set(c.specs))
        self.assertFalse(self.s.resolve("propose_view")["writes"])
        self.assertTrue(self.s.resolve("aim_camera")["writes"])
        self.assertTrue(self.s.resolve("reframe_sim")["writes"])

    def test_accidental_replacement_and_side_effect_retry(self):
        c = Catalog()
        c.register("test")(lambda: 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            c.register("test")(lambda: 2)
        c.register("test", replace=True)(lambda: 3)
        self.assertEqual(c.handlers["test"](None), 3)
        calls = []
        @self.s.catalog.register("export_once", side_effects=("file",))
        def export():
            calls.append(1)
            raise OSError("unknown file outcome")
        self.s.create_skill(name="wrapped", effect="export", category="data", steps=[dict(tool="export_once")])
        self.assertFalse(self.s.resolve("wrapped")["retry_safe"])
        for name in ("publish_tool", "save_artifact", "package_call", "inspect_image"):
            self.assertFalse(self.s.resolve(name)["retry_safe"])
        self.s.run(dict(goal="save", steps=[dict(tool="wrapped")]), advisor=None, wait=False)
        self.assertEqual(calls, [1])

    def test_action_and_inspection_intent(self):
        for goal in ("检查内存条是否已安装", "请检查开关是否关闭", "请勿移动机械臂", "Inspect the assembled module"):
            self.assertEqual(intent(dict(task=dict(goal=goal))), "observe", goal)
        for goal in ("请把开关安装到 B 座并确认卡扣", "检查插槽，然后插入模块", "Install the component and check it"):
            self.assertEqual(intent(dict(task=dict(goal=goal))), "assembly", goal)

    def test_false_completion_is_rejected_for_both_languages_and_recipe_fields(self):
        for goal in ("Install the blue switch into socket B and verify the locking tabs.",
                     "把蓝色开关安装到 B 座并确认卡扣锁定。"):
            for step, ref in (({"tool": "get_end_pose", "as": "p"}, "$p.T_base_tcp"),
                              ({"tool": "run_recipe", "as": "p", "args": {"task": "joint_observation"}}, "$p.result"),
                              ({"tool": "run_recipe", "as": "p", "args": {"task": "joint_observation"}}, "$p.facts.joints.q_rad")):
                for move in (False, True):
                    with self.subTest(goal=goal, ref=ref, move=move):
                        checks = [dict(criterion=i, satisfied=True, evidence=[ref], reason="matches") for i in range(4)]
                        plan = action_plan(MOVE, step) if move else dict(steps=[step], probes=[],
                            blocker=dict(reason="No verified receptacle pose", missing=["socket B pose"]))
                        model = Mock(side_effect=[plan,
                                                 dict(probes=[], assessment=dict(success=True, checks=checks))])
                        s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(model, require_plan=False))
                        result = s.run_task(dict(goal=goal))
                        self.assertEqual(result.status, "REVIEW", result.reason)
                        self.assertIn("missing_object_outcome" if move else "missing_confirmed_operation", result.reason)
                        self.assertEqual(self.db.load(result.job_id)["observation_sources"]["p"]["kind"], "feedback")

    def test_only_fresh_final_state_can_prove_local_rule(self):
        for case in ([], [{"tool": "remember", "args": {"name": "jaw", "value": "$jaw"}}]):
            rule = dict(id="equals", value="$jaw.width_m", target=.01)
            result = self.s.run_task(dict(goal="read", steps=[READ, WRITE, *case], verification=rule))
            self.assertIn("stale_final_observation", result.reason)
        positive = self.s.run_task(dict(goal="read", steps=[WRITE, READ], verification=rule))
        self.assertEqual(positive.status, "SUCCEEDED", positive.reason)

    def test_memory_is_not_an_import_channel(self):
        self.s.run_task(dict(goal="remember", steps=[dict(tool="remember", args=dict(name="width", value=.01))],
                             verification=dict(id="present")))
        task = dict(goal="new job", steps=[dict(tool="set_width", args=dict(width_m="$width"))])
        result = self.s.run_task(task)
        self.assertFalse(result.actions)
        self.assertFalse(self.cell.backend.writes)
        self.assertNotIn("width", self.s.memory)

    def test_unavailable_capability_blocks_only_dependent_job(self):
        result = self.s.run_task(dict(goal="contact", steps=[READ, MOVE],
            constraints=dict(required_capabilities=["guarded_contact"])))
        self.assertIn("missing_capability", result.reason)
        self.assertIn("jaw", result.facts)
        self.assertFalse(self.cell.backend.writes)
        self.assertEqual(self.s.call_tool("move_j", q_rad=[.1] * 6)["state"], "COMPLETED")

    def test_profile_drift_does_not_restore_a_snapshot_or_rebind(self):
        job = self.s._create(dict(goal="place", steps=[WRITE]))
        self.s._checkpoint(job)
        self.db.signal(job["id"], "pause")
        self.cell.inventory.aliases["operator"] = "rear"
        with patch.object(self.cell.backend, "restore") as restore:
            result = self.s.resume(job["id"])
            self.assertIn("execution_profile_changed", result.reason)
            self.assertEqual(self.db.load(job["id"])["signal"], "pause")
            restore.assert_not_called()
        self.assertFalse(self.cell.backend.writes)

    def test_interruption_requires_a_new_observation_and_another_plan(self):
        call = self.cell.backend.call
        def lost(arm, operation, **kw):
            data = call(arm, operation, **kw)
            if operation == "set_gripper_width":
                raise OSError("lost receipt")
            return data
        with patch.object(self.cell.backend, "call", side_effect=lost):
            result = self.s.run_task(dict(goal="adjust", steps=[READ, WRITE, READ],
                                          verification=dict(id="equals", value="$jaw.width_m", target=.02)))
        self.assertEqual(result.status, "RECONCILE")
        self.db.reconcile(result.actions[0]["id"], "PARTIAL", "test", "mocked interrupted status")
        result = self.s.resume(result.job_id)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertFalse(result.facts)
        def reply(r, text):
            self.assertTrue(self.db.advise(r.job_id, r.version, r.question_id, text))
            return self.s.follow(r.job_id, wait=False, advisor=None)
        result = reply(result, "/retry")
        self.assertEqual(len(self.cell.backend.writes), 1)
        result = reply(result, "/steps " + json.dumps([dict(READ, args={"arm": "rear"})]))
        self.assertTrue(self.db.load(result.job_id)["reobserve"])
        result = reply(result, "/steps " + json.dumps([READ, WRITE]))
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(len(self.cell.backend.writes), 1)
        self.assertIn("jaw", result.facts)
        result = reply(result, "/steps " + json.dumps([dict(tool="set_width", args=dict(width_m=.02)), READ]))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([x["state"] for x in result.actions], ["PARTIAL", "COMPLETED"])

    def test_repeated_capture_is_one_measurement_question(self):
        steps = [{"tool": "capture", "as": "f", "args": {"camera": "fixed"}},
                 {"tool": "measure_region", "as": "m", "target_id": "part",
                  "args": {"frame": "$f", "roi": [1, 1, 4, 4]}}] * 3
        result = self.s.run_task(dict(goal="measure", steps=steps, verification=dict(id="measured")))
        job = self.db.load(result.job_id)
        self.assertEqual(job["pose_attempts"]["count"], 3)
        self.assertEqual(job["probe_guidance"]["count"], 3)
        self.assertFalse(result.actions)

    def test_view_repair_retests_original_and_stop_never_requires_quality(self):
        call = self.cell.backend.call
        def inaccurate(arm, operation, **kw):
            result = call(arm, operation, **kw)
            if operation == "capture" and not self.cell.backend.writes:
                result["depth"][:] = .6
            return result
        task = dict(goal="measure", steps=[dict(tool="measure", args=dict(camera="left_wrist", selector={"lower": [200, 0, 0], "upper": [255, 50, 50]})), CHECK],
                    verification=dict(id="region_quality_v1", value="$measure", criteria=CHECK["args"]["criteria"]),
                    budget=dict(local_retries=0, replans=1))
        def repair(*steps):
            advisor = ModelPlanner(Mock(return_value=action_plan(*steps)), require_plan=False)
            return self.s.run(task, advisor=advisor, wait=False)
        with patch.object(self.cell.backend, "call", side_effect=inaccurate):
            blocked = repair(WRITE, CHECK)
            self.assertFalse(blocked.actions)
            self.assertFalse(repair(VIEW, dict(tool="check_quality", args=dict(measurement="$measure"))).actions)
            result = repair(VIEW, CHECK)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertEqual(len(result.actions), 1)
            self.assertAlmostEqual(result.facts["measure"]["median_m"], .4)
            self.cell.backend.writes.clear()
            stopped = repair(dict(tool="stop_motion", args={"arm": "left"}), WRITE)
            self.assertEqual([a["intent"]["operation"] for a in stopped.actions], ["stop_motion"])
            self.assertTrue(self.db.motion_lock(self.cell.id))

    def test_chinese_and_configured_reference_and_camera(self):
        job = self.s._create(dict(goal="安装内存条"))
        remember_advice(job, dict(question="a", version=1, text="内存条在主板左下角，用固定相机看"))
        self.assertEqual(search_hint(job, "DIMM", "fixed")["direction"], "lower_left")
        job = self.s._create(dict(goal="检查开关", search_vocabulary={
            "targets": {"switch": ["开关"]}, "references": {"fixture": ["工装"]},
            "cameras": {"left_wrist": ["手眼相机"]}}))
        remember_advice(job, dict(question="b", version=1, text="手眼相机里，开关在工装的右上角"))
        self.assertEqual(search_hint(job, "switch", "left_wrist")["direction"], "upper_right")
        self.assertIsNone(search_hint(job, "switch", "fixed"))

    def test_paid_cap_shown_separately_from_main_progress(self):
        info = reasoning(dict(task=dict(budget=dict(requests=50)), main_rounds=30, requests=47,
                              request_counts={"main": 30, "repair": 17}))
        self.assertEqual(info["remaining_including_current"], 4)
        self.assertIsNone(info["rounds_limit"])
        self.assertEqual(info["severity"], "strict")
        self.assertEqual(info["requests_remaining"], 3)
        self.assertEqual(info["effective_main_remaining"], 3)
        self.assertEqual(info["request_pressure"], "strict")
        self.assertIn("3 model requests remain", info["round_instruction"])

    def test_measured_wrapped_in_all_does_not_prove_placement(self):
        r = self.s.run_task(dict(goal="Place the block at the fixture", steps=[MOVE, dict(tool="capture")],
                                 verification=dict(id="all", rules=[dict(id="measured")])))
        self.assertNotEqual(r.status, "SUCCEEDED")

    def test_unrelated_motion_cannot_prove_a_gripper_command(self):
        plan = action_plan(MOVE, READ, verification=dict(id="equals", value="$jaw.width_m", target=.04))
        s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(Mock(return_value=plan), require_plan=False))
        result = s.run_task(dict(goal="Open the gripper"))
        self.assertEqual(result.status, "REVIEW", result.reason)
        self.assertIn("missing_gripper_operation", result.reason)

    def test_held_object_is_not_a_placement(self):
        from examples.pick_place_offline import Bench, example_task
        self.cell.backend = Bench()
        task = example_task()
        args = task["steps"][0]["args"]
        args.pop("destination")
        plan = action_plan({"tool": "pick_object", "as": "carry", "args": args}, verification={"id": "grasp"})
        verdict = dict(probes=[], assessment=dict(success=True, checks=[
            dict(criterion=0, satisfied=True, evidence=["$carry.held"], reason="Still held")]))
        s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(Mock(side_effect=[plan, verdict]), require_plan=False))
        r = s.run_task(dict(goal="Place the red object at its destination", budget=task["budget"]))
        self.assertIs(r.facts["carry"]["held"], True)
        self.assertIn("missing_object_outcome_observation", r.reason)

    def test_full_range_depth_and_preview_are_not_assembly_evidence(self):
        for step, ref in [({"tool": "measure", "args": {"selector": {
                            "lower": [0, 0, 0], "upper": [255, 255, 255]}}}, "$measure"),
                          ({"tool": "run_recipe", "args": {"task": "preview"}}, "$run_recipe.result.T_camera_candidate")]:
            model = Mock(side_effect=[action_plan(MOVE, step), dict(probes=[], assessment=dict(success=True, checks=[
                dict(criterion=i, satisfied=True, evidence=[ref], reason="matches") for i in range(4)]))])
            s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(model, require_plan=False))
            r = s.run_task(dict(goal="Install the selected part"))
            self.assertEqual(r.status, "REVIEW", r.reason)
            self.assertIn("incomplete_goal_coverage", r.reason)
            self.assertTrue(self.db.load(r.job_id)["observation_sources"][step["tool"]]["supplemental"])

    def test_evidence_from_attached_post_action_image_can_support_assembly_review(self):
        plan = action_plan(MOVE, {"tool": "capture", "as": "f"},
                           {"tool": "inspect_image", "args": {"image": "$f"}, "as": "photo"})
        def review(prompt, context):
            criteria = context["history"]["completion"]["criteria"]
            self.assertEqual(len(criteria), 4)
            self.assertIn("photo", context["history"]["completion"]["evidence"])
            return dict(probes=[], assessment=dict(success=True, checks=[
                dict(criterion=i, satisfied=True, evidence=["$photo"], reason="Visible in supplied synthetic image")
                for i in range(len(criteria))]))
        model = Mock(side_effect=lambda *args: plan if "Do not issue steps" not in args[0] else review(*args))
        s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(model, require_plan=False))
        r = s.run_task(dict(goal="Install the selected part", constraints={"allow_image_upload": True}))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)

    def test_image_queue_flag_is_not_a_visual_outcome(self):
        plan = action_plan(MOVE, {"tool": "capture", "as": "f"},
                           {"tool": "inspect_image", "args": {"image": "$f"}, "as": "photo"})
        model = Mock(side_effect=[plan, dict(probes=[], assessment=dict(success=True, checks=[
            dict(criterion=i, satisfied=True, evidence=["$photo.upload_status"], reason="queued") for i in range(4)]))])
        s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(model, require_plan=False))
        r = s.run_task(dict(goal="安装开关", constraints={"allow_image_upload": True}))
        self.assertIn("invalid_or_stale_evidence", r.reason)

    def test_unknown_placement_frame_is_not_silently_ignored(self):
        from examples.pick_place_offline import Bench, example_task
        self.cell.backend = Bench()
        task = example_task()
        task["verification"]["reference_frame"] = "some_other_base"
        r = self.s.run_task(task)
        self.assertIn("unsupported_placement_field:reference_frame", r.reason)

    def test_local_wheel_result_reaches_the_planner(self):
        from harness.runtime.cell import ROOT
        if not (ROOT / ".vendor/wheels/urllib3-2.5.0-py3-none-any.whl").is_file():
            self.skipTest("optional offline urllib3 wheel")
        self.cell.config["packages"] = {"offline": True}
        plan = dict(probes=[], steps=[{"tool": "package_call", "as": "out", "args": dict(
            packages=["urllib3==2.5.0"], entrypoint="urllib3.util:parse_url",
            args=["https://example.invalid/offline"])}])
        check = dict(probes=[], steps=[], verification=dict(id="equals", value="$out.result.4", target="/offline"))
        model = Mock(side_effect=[plan, check])
        s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(model, require_plan=False))
        r = s.run_task(dict(goal="Decode the path"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(model.call_args.args[1]["history"]["facts"]["out"]["result"][4], "/offline")
        self.assertFalse(r.actions)
