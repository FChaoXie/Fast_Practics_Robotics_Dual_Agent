"""Offline placement and recovery checks on a synthetic RGB-D fixture."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from harness.grasp.holding_reports import accept
from harness.planner.planning import ModelPlanner
from harness.runtime.execution import Invocation, NotDispatched
from harness.runtime.fact_store import FactStore
from tests.grasp import test_visual_grasp_decisions as paired


class PlacementRelease(TestCase):
    setUp = paired.VisualGraspDecisions.setUp
    session = paired.VisualGraspDecisions.session
    task = paired.VisualGraspDecisions.task
    pending = paired.VisualGraspDecisions.pending

    def holding(self):
        job, binding = self.pending()
        self.s = self.session()
        report = accept(SimpleNamespace(session=self.s), job, binding, "operator")
        self.assertTrue(report["physical_proof"])
        job["task"].setdefault("constraints", {})["allow_image_upload"] = True
        self.log.save(job)
        self.job = job
        self.store = FactStore(self.s, job)
        self.close = job["grasp_baselines"]["left"]["action_id"]
        self.writes = len(self.bench.writes)
        self.place = dict(self.args, destination=self.bench.point.tolist())

    def read(self, name, tool, **args):
        path = "v2/" + str(len(self.job["facts"]))
        value = Invocation(self.s, self.job, path).invoke(tool, {
            k: self.store.facts["frame"] if v == "$frame" else v for k, v in args.items()})
        self.store.publish(name, value, dict(tool=tool, args=args), path)
        return value

    def observe(self):
        self.read("frame", "capture_keyframe", arm="left", camera="fixed", save=False)
        self.read("position", "find_object", frame="$frame", arm="left", target=self.args["target"])
        view = self.read("view", "inspect_image", image="$frame")
        self.place.update(release_evidence=dict(seated_view="view", position="position"))
        model = Mock(return_value=dict(probes=[dict(step_ref="place")],
                                       steps=[dict(tool="place_object", step_id="place", args=self.place)]))
        self.s._plan_batch(self.job, "continue", ModelPlanner(model), False, False, "main")
        self.assertEqual(self.job["planned_image_ids"], [view["id"]])

    def execute(self, **changes):
        return Invocation(self.s, self.job, "v3/1").invoke("place_object", dict(self.place, **changes))

    def preserve(self, text="保持当前夹爪状态"):
        row = dict(id="q", text=text, version=self.job["version"], status="active",
                   gripper_binding=dict(arm="left", close_id=self.close))
        self.job["human_advice"] = [row]
        self.log.save(self.job)
        return row

    def test_seating_condition_before_pickup_allows_new_trial_but_no_free_jaw_command(self):
        from harness.operator.directives import active_policy, conflict
        from harness.operator.gripper_scope import release_policy
        from harness.planner.advice import remember_advice

        session = self.session()
        task = self.task()
        job = session._create(task)
        remember_advice(job, dict(question="q", version=job["version"], text="插入完成前不要松爪。"))
        self.log.save(job)
        for name in ("probe_grasp", "pick_object"):
            self.assertIsNone(conflict(session.catalog, job, name, args=self.args, candidate=True))
        with self.assertRaisesRegex(ValueError, "operator_policy"):
            Invocation(session, job, "v1/0.close.1").invoke("set_gripper_width", dict(arm="left", width_m=0.))
        self.assertFalse(self.bench.writes)
        grasp = Invocation(session, job, "v1/0").invoke("probe_grasp", self.args)
        self.assertTrue(grasp["candidate"])
        self.assertEqual(job["human_advice"][0]["gripper_binding"]["close_id"], grasp["receipt"]["action_id"])
        self.assertEqual(release_policy(job, active_policy(session.catalog, job), "left"), "verified_seating_only")
        lift = Invocation(session, job, "v1/1").invoke("probe_lift", task["steps"][1]["args"])
        self.assertTrue(lift["held"])
        self.assertTrue(conflict(session.catalog, job, "place_object", args=dict(arm="left")))
        self.assertTrue(conflict(session.catalog, job, "set_gripper_width", args=dict(arm="left", width_m=.06)))
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])

    def test_stop_before_release_does_not_stop_a_new_trial_but_preservation_still_does(self):
        from harness.operator.directives import conflict

        task = self.task()
        task["goal"] += ". Stop before any insertion press or release."
        session = self.session()
        job = session._create(task)
        self.assertIsNone(conflict(session.catalog, job, "probe_grasp", args=self.args, candidate=True))
        job["human_advice"] = [dict(text="Preserve the current gripper state.")]
        with self.assertRaisesRegex(ValueError, "operator_policy"):
            Invocation(session, job, "v1/0").invoke("probe_grasp", self.args)
        self.assertFalse(self.bench.writes)
        result = session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])

    def test_open_only_after_seating_rechecks_without_automatic_movement_or_final_verdict(self):
        self.holding()
        self.observe()
        self.preserve()
        self.job = self.log.load(self.job["id"])
        n = self.bench.frames
        result = self.execute()
        self.assertTrue(result["released"], result)
        self.assertTrue(result["withdrawal_pending"])
        self.assertNotIn("placed", result)
        self.assertNotIn("assembled", result)
        self.assertEqual(self.bench.frames, n + 2)
        self.assertNotIn("left", self.job["holding_decisions"])
        self.assertNotIn("left", self.job["grasp_baselines"])
        self.assertEqual(self.job["released_grasps"]["left"]["action_id"], self.close)
        self.assertEqual(self.job["human_advice"][0]["status"], "completed")
        self.assertEqual([op for op, _ in self.bench.writes[self.writes:]], ["set_gripper_width"])
        Invocation(self.s, self.job, "v4/1").invoke("probe_grasp", self.args)
        self.assertNotEqual(self.job["grasp_baselines"]["left"]["action_id"], self.close)

    def test_unverified_or_unrelated_image_is_not_a_release(self):
        self.holding()
        self.observe()
        ids = self.job.pop("planned_image_ids")
        self.assertIn("missing_current_release_evidence", self.execute()["gaps"])
        self.job.update(planned_image_ids=ids)
        self.assertIn("missing_current_release_evidence", self.execute(release_evidence="view")["gaps"])
        self.read("frame", "capture_keyframe", arm="left", camera="fixed", save=False)
        self.assertIn("missing_current_release_evidence", self.execute()["gaps"])
        self.assertEqual(len(self.bench.writes), self.writes)

    def test_wrong_destination_or_new_motion_blocks_release(self):
        self.holding()
        self.observe()
        self.assertIn("object_outside_destination", self.execute(destination=[0, .2, .4])["gaps"])
        Invocation(self.s, self.job, "v2/99").invoke("move_l", dict(
            arm="left", T_base_tcp=self.bench.tcp.tolist()))
        self.assertIn("missing_current_release_evidence", self.execute()["gaps"])
        self.assertEqual([op for op, _ in self.bench.writes[self.writes:]], ["move_l"])

    def test_path_spoof_and_smaller_width_cannot_override_holding(self):
        self.holding()
        with self.assertRaisesRegex(NotDispatched, "holding_preserved"):
            Invocation(self.s, self.job, "v3/1.release.1").invoke("set_gripper_width", dict(
                arm="left", width_m=.07))
        self.observe()
        self.assertIn("release_requires_wider_opening", self.execute(open_width_m=.001)["gaps"])
        self.assertEqual(len(self.bench.writes), self.writes)

    def test_temporary_preservation_ends_at_observed_opening_only_and_resume_does_not_repeat(self):
        self.holding()
        self.observe()
        self.preserve()
        original = self.bench.call

        def delayed_feedback(device, operation, **args):
            value = original(device, operation, **args)
            if operation == "get_gripper_feedback" and not self.bench.attached:
                value["held"] = True
            return value

        with patch.object(self.bench, "call", delayed_feedback):
            self.assertIn("release_not_observed", self.execute()["gaps"])
        self.assertIn("left", self.job["holding_decisions"])
        self.assertEqual(self.job["human_advice"][0]["status"], "active")
        self.job = self.log.load(self.job["id"])
        with self.assertRaisesRegex(ValueError, "Changed placement release intent"):
            self.execute(destination=[.12, .03, .44])
        self.assertTrue(self.execute()["released"])
        self.assertEqual(self.job["human_advice"][0]["status"], "completed")
        self.assertEqual(len(self.bench.writes), self.writes + 1)

    def test_explicit_lock_wins_over_placement(self):
        self.holding()
        self.observe()
        self.preserve("严禁松开夹爪")
        with self.assertRaisesRegex(ValueError, "operator_policy"):
            self.execute()
        self.assertEqual(len(self.bench.writes), self.writes)

    def test_normal_transport_releases_and_withdraws(self):
        self.holding()
        self.preserve()
        result = self.execute(approach_m=.04, destination=[.015, .006, .4])
        self.assertTrue(result["placed"])
        self.assertEqual(self.job["human_advice"][0]["status"], "completed")
        self.assertEqual([op for op, _ in self.bench.writes[self.writes:]],
                         ["move_l", "move_l", "set_gripper_width", "move_l"])

    def test_only_matching_trusted_assembly_outcome_is_usable_without_image_delivery(self):
        self.holding()
        self.preserve()

        @self.s.catalog.register("fixture_observation", evidence="assembled")
        def outcome():
            return dict(assembled=True, arm="left", target=self.args["target"], destination=self.place["destination"])

        self.read("fixture", "fixture_observation")
        self.assertIn("missing_current_release_evidence", self.execute(
            destination=[0., 0., .413], release_evidence="fixture")["gaps"])
        self.assertTrue(self.execute(release_evidence="fixture")["released"])
        self.assertEqual(len(self.bench.writes), self.writes + 1)

    def test_latest_delegation_authorizes_r_to_release_only_in_place_for_the_same_close(self):
        from harness.operator.directives import active_policy, conflict
        from harness.operator.gripper_scope import release_policy
        from harness.planner.advice import active_advice, remember_advice, reconcile_advice
        from harness.validation.acceptance import required

        self.holding()
        original = "Preserve the accepted grasp. Stop before any insertion press or release."
        prior = self.preserve(original)
        policy = active_policy(self.s.catalog, self.job)
        self.assertEqual(release_policy(self.job, policy, "left"), "blocked_by_operator")
        self.job["task"]["constraints"]["require_human_acceptance"] = True
        reply = "是否保持或者松开夹爪由R推理的动作决定，最后的验收不一定必须人工验收"
        remember_advice(self.job, dict(question="q2", version=self.job["version"], text=reply))
        self.assertFalse(required(self.job))
        self.assertEqual(release_policy(self.job, active_policy(self.s.catalog, self.job), "left"),
                         "verified_seating_only")
        self.assertTrue(conflict(self.s.catalog, self.job, "place_object", args=self.place))
        self.assertTrue(conflict(self.s.catalog, self.job, "set_gripper_width", args=dict(arm="left")))
        self.observe()
        self.assertFalse(conflict(self.s.catalog, self.job, "place_object", args=self.place, candidate=True))
        self.assertEqual(len(self.bench.writes), self.writes)
        saved = self.log.load(self.job["id"])
        self.job = saved
        result = self.execute()
        self.assertTrue(result["released"])
        self.assertTrue(result["withdrawal_pending"])
        self.assertEqual(len(self.bench.writes), self.writes + 1)
        reconcile_advice(saved, self.log.actions(saved["id"]))
        self.assertEqual([a["text"] for a in active_advice(saved)],
                         ["Stop before any insertion press.", "最后的验收不一定必须人工验收"])
        self.assertEqual(saved["human_advice"][0]["text"], prior["text"])
        self.assertEqual(saved["instruction_state"]["q/0"]["receipt"]["receipt_id"], result["release_action_id"])
        self.assertNotIn("gripper_scopes", active_policy(self.s.catalog, saved))
        self.assertFalse(required(saved))

    def test_delegation_cannot_override_permanent_locks_new_stops_or_other_closures(self):
        from harness.operator.directives import active_policy
        from harness.operator.gripper_scope import release_policy
        from harness.planner.advice import remember_advice

        self.holding()
        for lock, mismatch in (("Never release the gripper.", None), ("Stop before release.", "other"),
                               ("Stop before release.", "newer")):
            with self.subTest(lock=lock, mismatch=mismatch):
                self.preserve(lock)
                remember_advice(self.job, dict(question="q2", version=self.job["version"],
                                               text="R decides whether to keep holding or release the gripper."))
                if mismatch == "other":
                    self.job["human_advice"][-1]["gripper_binding"]["close_id"] = "unrelated"
                if mismatch == "newer":
                    self.job["human_advice"].reverse()
                self.assertEqual(release_policy(self.job, active_policy(self.s.catalog, self.job), "left"),
                                 "blocked_by_operator")
                with self.assertRaisesRegex(ValueError, "operator_policy"):
                    self.execute(release_evidence="fixture")
        self.assertEqual(len(self.bench.writes), self.writes)

    def test_no_release_decision_keeps_the_grasp_even_when_seating_is_visible(self):
        from harness.planner.advice import remember_advice
        self.holding()
        self.preserve("Do not release the gripper until after insertion.")
        remember_advice(self.job, dict(question="q2", version=self.job["version"], text="由R决定是否松爪"))
        self.read("frame", "capture_keyframe", arm="left", camera="fixed", save=False)
        self.read("position", "find_object", frame="$frame", arm="left", target=self.args["target"])
        self.read("view", "inspect_image", image="$frame")
        model = Mock(return_value=dict(probes=[], steps=[dict(tool="get_gripper_feedback", args=dict(arm="left"))]))
        self.s._plan_batch(self.job, "continue", ModelPlanner(model), False, False, "main")
        history = model.call_args.args[1]["history"]
        self.assertEqual(history["grasp_baselines"]["left"]["release_policy"], "verified_seating_only")
        self.assertFalse(history["completion"]["require_human_acceptance"])
        self.assertTrue(self.job["holding_decisions"]["left"]["accepted"])
        self.assertEqual(len(self.bench.writes), self.writes)

    def test_a_new_exposure_under_another_name_supersedes_the_release_view(self):
        self.holding()
        self.observe()
        self.preserve()
        self.read("new_frame", "capture_keyframe", arm="left", camera="fixed", save=False)
        self.assertIn("missing_current_release_evidence", self.execute()["gaps"])
        self.assertEqual(len(self.bench.writes), self.writes)
        self.assertEqual(self.job["human_advice"][0]["status"], "active")
