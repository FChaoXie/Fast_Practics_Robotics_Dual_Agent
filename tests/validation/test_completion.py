"""Untrusted planning, immutable goals and review of synthetic observations only."""
import unittest
from unittest.mock import Mock

from examples.pick_place_offline import Bench, example_task
from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.planning import ModelPlanner
from harness.planner.progress import reasoning

READ = {"tool": "measure", "as": "reading"}
OPEN = {"tool": "set_gripper_width", "args": {"width_m": .02}}
WIDTH = {"tool": "get_gripper_feedback", "as": "feedback"}
GOAL = "Insert the part into the specified slot and confirm that the latches at both ends are locked."
MISSING_POSE = dict(kind="evidence", reason="No measured target yet", missing=["target pose"])


def initial(*steps, **options):
    commands = {"move_j", "set_gripper_width", "pick_and_place"}
    planned = [dict(step, step_id=f"motion-{i}") if step["tool"] in commands else step
               for i, step in enumerate(steps)]
    probes = [dict(step_ref=step["step_id"]) for step in planned if "step_id" in step]
    return dict(probes=probes, steps=planned, estimated_rounds=3, outline=[
        "Use measure to locate the part", "Use move_l to reach the specified position", "Use capture_multi to verify the final state"], **options)


def verdict(*refs, success=True):
    return dict(probes=[], assessment=dict(success=success, checks=[
        dict(criterion=i, satisfied=True, evidence=[ref], reason="The observed reading matches the target.")
        for i, ref in enumerate(refs)]))


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)

    def session(self, *replies):
        self.model = Mock(side_effect=replies)
        return ToolSession(self.cell, journal=self.db, planner=ModelPlanner(self.model))

    def test_original_zero_motion_counterexample_even_with_false_assessment(self):
        plan = initial(READ, verification={"id": "measured"}, blocker=MISSING_POSE)
        r = self.session(plan, verdict("$reading")).run_task(dict(goal=GOAL))
        self.assertEqual(r.status, "REVIEW", r.reason)
        self.assertIn("missing_confirmed_operation", r.reason)
        self.assertFalse(r.actions)
        self.assertEqual(self.model.call_count, 1)  # No point buying a verdict without a required action.
        self.assertEqual(self.model.call_args.args[1]["history"]["completion"]["criteria"], [GOAL])

    def test_unknown_predicate_uses_r_without_repeating_writes(self):
        planner = Mock(return_value=verdict("$feedback.width_m", "$feedback.width_m"))
        session = ToolSession(self.cell, journal=self.db)
        r = session.run(dict(goal="Open the gripper to 20 mm", steps=[OPEN, WIDTH],
            verification={"id":"fixture_readback"}, completion_criteria=["Gripper width is 20 mm"]),
            advisor=ModelPlanner(planner), wait=False)
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(len(r.actions), 1)
        self.assertEqual(planner.call_count, 1)
        self.assertIn("Do not issue steps", planner.call_args.args[0])
        history = planner.call_args.args[1]["history"]
        self.assertTrue(history["completion"]["review_only"])
        self.assertEqual(history["completion"]["unimplemented"], ["fixture_readback"])
        self.assertEqual(set(history["completion"]["evidence"]), {"feedback"})
        self.assertEqual(history["progress"]["actions_confirmed"], 1)

    def test_known_failure_in_combination_is_binding(self):
        model = Mock(return_value=verdict("$feedback"))
        r = ToolSession(self.cell, journal=self.db).run(dict(goal="Quality check", steps=[OPEN, WIDTH],
            verification={"id":"all","rules":[{"id":"unknown"}, {"id":"equals",
            "value":"$feedback.width_m", "target":.06}]}), advisor=ModelPlanner(model), wait=False)
        self.assertNotEqual(r.status, "SUCCEEDED")
        self.assertIn("target_not_observed", r.reason)
        # Recovery can request a new plan. The incompatible local rule still applies.
        self.assertFalse(any(c.args[1]["history"]["completion"]["review_only"] for c in model.call_args_list))

    def test_no_rules_and_explicit_replan_consume_only_one_assessment(self):
        r = self.session(initial(READ, {"tool":"replan"}), verdict("$reading.median_m")).run_task(
            dict(goal="Determine whether the depth reading is plausible."))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.model.call_count, 2)

    def test_criteria_survive_revisions_and_cannot_be_replaced_by_a_single_check(self):
        criteria = ["The gripper is open", "Opening is 20 mm"]
        plan = initial(OPEN, {"tool":"replan"}, completion_criteria=criteria, verification={"id":"model"})
        correction = dict(probes=[], steps=[WIDTH], completion_criteria=["A reading is available"],
                          blocker=dict(kind="evidence", reason="Awaiting feedback", missing=["opening"]))
        r = self.session(plan, correction, verdict("$feedback", "$feedback")).run_task(dict(goal="Open the gripper to 20 mm"))
        self.assertEqual(r.status, "REVIEW", r.reason)
        self.assertIn("incomplete_goal_coverage", r.reason)
        self.assertEqual(self.db.load(r.job_id)["pending_criteria"], criteria[1:])
        history = self.model.call_args.args[1]["history"]
        self.assertEqual(history["completion"]["criteria"][1:], criteria)
        self.assertEqual(history["progress"]["batch_completed"], 1)
        self.assertIn("Opening is 20 mm", history["progress"]["round_instruction"])

    def test_cannot_sign_a_command_or_invent_a_field_or_reuse_old_data(self):
        for ref in ("$old", "$set_gripper_width", "$feedback.invented", "$claim", "$also", "$frame", "$pose"):
            with self.subTest(ref=ref):
                plan = initial(dict(READ, **{"as":"old"}), OPEN, WIDTH,
                    dict(tool="capture", **{"as":"frame"}),
                    dict(tool="get_end_pose", **{"as":"also"}),
                    {"tool":"remember","as":"also","args":{"name":"claim","value":True}},
                    {"tool":"relative_pose","as":"pose","args":{"T_base_tcp":[[1,0,0,0],[0,1,0,0],
                        [0,0,1,0],[0,0,0,1]], "delta_m":[0,0,0]}}, verification={"id":"model"})
                r = self.session(plan, verdict(ref)).run_task(dict(goal="Determine the final state"))
                self.assertEqual(r.status, "REVIEW", r.reason)
                self.assertIn("invalid_or_stale_evidence", r.reason)

    def test_disallow_forged_and_unguarded_assessments_and_dispatch(self):
        for reply in ({"probes": [], "assessment": "Success"}, {"probes": [], "assessment":{"success":True}}, verdict("$reading", success=False),
                      dict(verdict("$reading"), steps=[OPEN]), verdict("$reading", "$reading")):
            with self.subTest(reply=reply):
                r = self.session(initial(READ), reply).run_task(dict(goal="Check the state of the part"))
                self.assertEqual(r.status,"REVIEW",r.reason)
                self.assertFalse(r.actions)
                self.assertEqual(self.model.call_count, 2)

    def test_model_budget_includes_final_review_and_extension_resumes_no_repeat(self):
        s = self.session(initial(OPEN, WIDTH, verification={"id":"model"}), verdict("$feedback.width_m"))
        r = s.run(dict(goal="Open the gripper to 20 mm",budget={"requests":1}), wait=False)
        self.assertEqual(r.status, "WAITING_INPUT")
        self.assertEqual(self.model.call_count,1)
        self.assertTrue(self.db.advise(r.job_id, r.version, r.question_id, "/extend"))
        final = s.follow(r.job_id,wait=False)
        self.assertEqual(final.status,"SUCCEEDED",final.reason)
        self.assertEqual(len(final.actions),1)
        self.assertEqual(self.db.load(r.job_id)["requests"], 2)

    def test_derived_measurement_from_camera_and_attached_image_policy(self):
        for allow in (False, True):
            plan = initial({"tool":"capture","as":"frame"},
                {"tool":"measure_region", "as":"area","args":{"frame":"$frame"}},
                {"tool":"inspect_image", "as":"picture","args":{"image":"$frame"}})
            r = self.session(plan, verdict("$picture")).run_task(
                dict(goal="Check the color of the selected region", constraints={"allow_image_upload":allow}))
            history = self.model.call_args.args[1]["history"]
            self.assertIn("area", history["completion"]["evidence"])
            self.assertEqual("picture" in history["completion"]["evidence"],allow)
            self.assertEqual(r.status, "SUCCEEDED" if allow else "REVIEW", r.reason)

    def test_cross_job_motion_during_review_invalidates_the_scene(self):
        s = self.session(initial(READ))
        def change_scene(*args):
            ToolSession(self.cell,journal=self.db).call_tool("set_gripper_width", width_m=.05)
            return verdict("$reading")
        s.planner.model.side_effect = change_scene
        r = ToolSession(self.cell, journal=self.db).run(dict(goal="Part state", steps=[READ],
                    budget={"replans":0}), advisor=s.planner, wait=False)
        self.assertEqual(r.status, "WAITING_INPUT")
        self.assertIn("invalid_or_stale_evidence",r.reason)
        self.assertEqual(self.model.call_count,1)

    def test_cancellation_during_read_only_review_has_priority(self):
        def cancel(*args):
            self.db.signal(self.db.jobs()[0]["job_id"],"cancel")
            return verdict("$reading")
        r = ToolSession(self.cell,journal=self.db).run(dict(goal="Part state",steps=[READ]),
            advisor=ModelPlanner(cancel), wait=False)
        self.assertEqual(r.status, "CANCELLED")

    def test_no_extra_action_just_to_check_an_existing_state(self):
        r = self.session(initial(READ), verdict("$reading.median_m")).run_task(
            dict(goal="Measure the height of the inserted part"))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertFalse(r.actions)
        r = self.session(initial(READ, blocker=MISSING_POSE), verdict("$reading.median_m")).run_task(
            dict(goal="Check that the slot is clear, then place the target at the slot opening."))
        self.assertIn("missing_confirmed_operation", r.reason)

    def test_weak_local_rule_cannot_override_negative_assessment(self):
        advisor=ModelPlanner(Mock(return_value=dict(verdict("$reading",success=False),
                                                   verification={"id":"measured"})))
        r=ToolSession(self.cell, journal=self.db).run(dict(goal="Measure the part",steps=[READ],
             budget={"replans":0}), advisor=advisor, wait=False)
        self.assertEqual(r.status, "WAITING_INPUT", r.reason)
        self.assertIn("goal_not_confirmed",r.reason)
        self.assertEqual(advisor.model.call_count,1)

    def test_pseudo_frame_metadata_and_wrong_sample_are_not_proof(self):
        forged = {"tool":"measure_region","as":"fake",
                  "args":{"frame":{"frame_id":"$c.frame_id","rgb":[[[1,1,1]]],"depth":[[123456.]]}}}
        plan = initial({"tool":"capture","as":"c"}, forged, READ, WIDTH)
        for ref in ("$fake", "$reading.frame_id", "$feedback.arm", "$reading.time_s"):
            r = self.session(plan,verdict(ref)).run_task(dict(goal="Verify the state of the part"))
            self.assertEqual(r.status,"REVIEW",r.reason)
            self.assertIn("invalid_or_stale_evidence",r.reason)
        plan = initial(WIDTH, verification={"id":"present","value":"$feedback"})
        r = self.session(plan,verdict("$feedback.arm")).run_task(dict(goal="Measure the depth of the red part"))
        self.assertNotEqual(r.status,"SUCCEEDED")

    def test_only_gripper_or_joint_state_cannot_prove_transfer(self):
        r = self.session(initial(OPEN, READ), verdict("$reading")).run_task(dict(goal=GOAL))
        self.assertIn("missing_transfer_motion",r.reason)
        move = {"tool":"move_j","args":{"arm":"left","q_rad":[.1]*6}}
        r = self.session(initial(move, WIDTH), verdict("$feedback.width_m")).run_task(dict(goal=GOAL))
        self.assertIn("missing_object_outcome_observation",r.reason)

    def test_two_equal_end_levels_alone_do_not_prove_installation(self):
        move = {"tool": "move_j", "args": {"arm": "left", "q_rad": [.1] * 6}}
        ends = {"tool": "measure_end_levels", "as": "ends", "args": {
            "frame": "$frame", "first": {"roi": [2, 2, 2, 2]},
            "second": {"roi": [8, 2, 2, 2]}, "reference": "camera"}}
        plan = initial(move, {"tool": "capture", "as": "frame"}, ends)
        r = self.session(plan, verdict("$ends.delta_m")).run_task(dict(goal=GOAL))
        self.assertEqual(r.status, "REVIEW", r.reason)
        self.assertEqual(r.facts["ends"]["delta_m"], 0.)
        self.assertIn("missing_object_outcome_observation", r.reason)

    def test_verified_transfer_is_reported_and_reviewed_without_repeating_motion(self):
        self.cell.backend = bench = Bench()
        task = example_task()
        transfer = {**task["steps"][0], "as": "transfer"}
        plan = initial(transfer, completion_criteria=["The part is at the specified position"],
                       verification={**task["verification"], "value": "$transfer"})
        r = self.session(plan, verdict("$transfer.placed", "$transfer.destination_m")).run_task(
            dict(goal="Place the red object at the specified position", budget=task["budget"]))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(len(bench.writes), 9)
        self.assertEqual(len(r.actions), len(bench.writes))
        history = self.model.call_args.args[1]["history"]
        self.assertTrue(history["completion"]["review_only"])
        self.assertEqual(history["progress"]["observed_effects"], {"transfer": "placed"})

    def test_capture_task_can_verify_acquisition_but_not_image_contents(self):
        plan = initial({"tool": "capture", "as": "image"}, verification={"id": "measured"})
        acquired = self.session(plan).run_task(dict(goal="Take a photo"))
        self.assertEqual(acquired.status, "SUCCEEDED", acquired.reason)
        self.assertEqual(self.model.call_count, 1)
        inspected = self.session(plan).run_task(dict(goal="Take a photo to check whether the part is in position."))
        self.assertIn("missing_fresh_observation", inspected.reason)

    def test_review_after_cloud_estimate(self):
        s = self.session(initial({"tool":"capture","as":"f"},
            {"tool":"point_cloud","args":{"frame":"$f"}},
            {"tool":"estimate_obb","args":{"cloud":"$point_cloud"}}),verdict("$estimate_obb.center"))
        r = s.run_task(dict(goal="Verify the center of the bounding box"))
        self.assertEqual(r.status,"SUCCEEDED",r.reason)

    def test_missing_usable_evidence_skips_futile_review(self):
        s = self.session(initial({"tool":"capture"}), dict(probes=[], steps=[READ]), verdict("$reading"))
        r = s.run(dict(goal="Determine the state of the part",budget={"requests":3}),wait=False)
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        self.assertEqual([c.args[1]["history"]["completion"]["review_only"]
                          for c in self.model.call_args_list], [False,False,True])

    def test_local_only_unimplemented_rule_does_not_call_model(self):
        r = ToolSession(self.cell, journal=self.db).run(dict(goal="Inspect the part", steps=[READ],
            verification={"id":"arbitrary"}), advisor=None, wait=False)
        self.assertEqual(r.status, "WAITING_INPUT")
        self.assertEqual(self.db.load(r.job_id).get("requests",0),0)


class PaceTests(unittest.TestCase):
    def test_all_percentage_boundaries_independent_of_strict_window(self):
        for remaining, stage in ((100,"plan"),(80,"plan"),(79,"reuse"),(50,"reuse"),(49,"act"),
                                 (30,"act"),(29,"unblock"),(11,"unblock"),(10,"unblock"),
                                 (9,"finish"), (1,"finish"), (0,"finish")):
            info = reasoning({"requests":100-remaining,"task":{"budget":{"requests":100}}})
            self.assertEqual(info["pace"],stage)
            self.assertEqual(info["remaining_percent"],remaining)
            self.assertEqual(info["severity"],"strict" if remaining<10 else "normal")
            self.assertIn(f"{remaining}%",info["round_instruction"])

    def test_unlimited_and_zero_limits(self):
        job = {"requests":1, "task":{"budget":{"requests":None}}}
        self.assertIsNone(reasoning(job)["remaining_percent"])
        job.update(requests=8,expected_rounds=10)
        self.assertEqual(reasoning(job)["remaining_percent"],20)
        job.update(limits={"requests":0})
        self.assertEqual(reasoning(job)["remaining_percent"],0)
