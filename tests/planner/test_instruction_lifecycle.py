"""No controllers, network or on-disk job updates in these lifecycle tests."""
from tests.replies import human_choice
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from harness import Journal, ToolSession, Workcell, read_cell
from harness.operator.directives import active_policy, conflict
from harness.planner import advice
from harness.planner.planning import ModelPlanner
from tests.planner import test_instruction_observations as fixtures


def action(path, identity, *, arm="rear", operation="move_l", state="COMPLETED"):
    return dict(id=identity, path=path, state=state, intent=dict(device=arm, operation=operation))


class Lifecycle(TestCase):
    read = fixtures.ObservationRequests.read
    arm = fixtures.ObservationRequests.arm
    frame = fixtures.ObservationRequests.frame

    def setUp(self):
        fixtures.ObservationRequests.setUp(self)
        self.job.update(version=3, task=dict(goal="Transfer a part"))
        self.events = [action("v3/0.close.1", "c", operation="set_gripper_width")]
        self.events.append(action("v3/1.lift.1", "e"))
        self.job["grasp_baselines"] = dict(rear=dict(action_id="c", target="part"))

    def issue(self, text, key="q", count=1):
        advice.remember_advice(self.job, dict(text=text, question=key, version=3,
            issued=dict(action_count=count, grasps={"rear": "c"}, version=3, fact_versions={})))

    def refresh(self, events=None):
        advice.reconcile_advice(self.job, self.events if events is None else events)
        return [row["text"] for row in advice.active_advice(self.job)]

    def locate(self, name="point", target="fixture"):
        self.read(name, "find_object", "visual", dict(frame_id="frame", point_base_m=[.01, .1, .4]),
                  frames=["frame"])
        self.job["fact_nodes"][name]["target_id"] = target

    def test_distinct_clauses_and_versions_survive_restart_independently(self):
        original = "检查双臂状态，保持夹爪闭合，如果所有检查通过就执行一次试抬，然后定位fixture。"
        self.issue(original)
        self.arm("rear")
        self.assertIn("检查双臂状态", self.refresh()[0])
        self.assertNotIn("试抬", self.refresh()[0])
        self.job = deepcopy(self.job)
        self.job["version"] = 105
        self.arm("left")
        left = self.refresh()[0]
        self.assertIn("保持夹爪闭合", left)
        self.assertNotIn("检查双臂状态", left)
        self.assertIn("定位fixture", left)
        self.locate()
        self.assertEqual(self.refresh(), ["保持夹爪闭合"])
        self.assertEqual(self.job["human_advice"][0]["text"], original)
        self.assertNotIn("issued", advice.active_advice(self.job)[0])

    def test_trial_request_not_retired_by_other_arm_closure_or_failed_dispatch(self):
        self.issue("Perform a single controlled test lift with the rear arm.")
        for events in ([action("v4/0.lift.1", "lift", arm="left")],
                       [action("v4/0.lift.1", "lift", state="NOT_SENT")],
                       [action("v4/0.lift.1", "lift", state="IN_FLIGHT")],
                       [action("v4/0.close.1", "other", operation="set_gripper_width"),
                        action("v4/1.lift.1", "lift")]):
            self.assertTrue(self.refresh(self.events[:1] + events))
        self.assertFalse(self.refresh())
        self.assertEqual(self.job["instruction_state"]["q/0"]["receipt"]["receipt_id"], "e")

    def test_completed_lift_does_not_certify_co_motion_or_reissue_the_action(self):
        self.issue("Perform a single controlled test lift and verify that the part moves together with the gripper.")
        self.assertNotIn("Perform", self.refresh()[0])
        state = self.job["instruction_state"]["q/0"]
        self.assertEqual(state["status"], "uncertain")
        self.assertIn("missing_visual_co_motion", state["receipt"]["gaps"])
        self.job["process_witnesses"] = {"@lift_e": dict(action_id="e", type="lift_pair", arm="left")}
        self.assertTrue(self.refresh())
        self.job["process_witnesses"]["@lift_e"]["arm"] = "rear"
        self.assertFalse(self.refresh())

    def test_budget_or_unrelated_trial_cannot_clear_a_device_restriction(self):
        self.issue("Keep both arms stationary during this process. Do not move or reset the left arm.")
        self.issue("Perform a test lift.", "q2")
        self.job["limits"] = dict(calls=5000)
        guidance = self.refresh()
        self.assertEqual(len(guidance), 1)
        self.assertIn("stationary", guidance[0])
        self.assertIn("left arm", guidance[0])

    def test_supersession_and_revocation_are_topic_specific(self):
        self.issue("Change the target to box A. Stop before any insertion press or release. Never use reader_a.")
        self.issue("Change the target to box B. Allow gripper changes.", "new")
        guidance = " ".join(self.refresh())
        self.assertNotIn("box A", guidance)
        self.assertIn("box B", guidance)
        self.assertIn("Stop before any insertion press.", guidance)
        self.assertIn("Never use reader_a.", guidance)
        self.assertEqual(self.job["instruction_state"]["q/0"]["status"], "superseded")
        self.assertEqual(self.job["instruction_state"]["q/1"]["status"], "revoked")

    def test_a_new_output_name_cannot_reuse_an_old_exposure_for_a_fresh_image_request(self):
        self.issue("Capture a fresh image.")
        self.job["human_advice"][0]["issued"]["frames"] = ["old"]
        self.read("renamed", "capture_keyframe", "frame", dict(camera="fixed", frame_id="old"), frames=["old"])
        self.assertTrue(self.refresh())
        self.frame("new")
        self.assertFalse(self.refresh())

    def test_existing_localization_only_answers_the_current_live_state(self):
        self.locate()
        self.job["facts"]["point"]["camera"] = "fixed"
        self.issue("Locate the fixture. Capture a fresh image.")
        row = self.job["human_advice"][0]
        row["issued"].update(fact_versions={"point": 1}, epoch="e")
        self.job.update(id="j", cell="sim")
        session = SimpleNamespace(log=SimpleNamespace(latest_action=lambda cell: "e"),
                                  _latest_exposures={"fixed": "another"})
        advice.reconcile_advice(self.job, self.events, session=session)
        self.assertIn("Locate", advice.active_advice(self.job)[0]["text"])
        session._latest_exposures["fixed"] = "frame"
        advice.reconcile_advice(self.job, self.events, session=session)
        self.assertEqual(advice.active_advice(self.job)[0]["text"], "Capture a fresh image.")

    def test_conditional_view_ends_only_on_matching_fresh_localization(self):
        self.issue("If the fixture is hidden, try another viewpoint. Never release the gripper.")
        self.assertIn("viewpoint", self.refresh()[0])
        self.assertEqual(self.job["instruction_state"]["q/0"]["status"], "pending")
        self.job["failure"] = dict(step=dict(tool="find_object", target_id="fixture"))
        self.locate(target="distractor")
        self.assertIn("viewpoint", self.refresh()[0])
        self.assertEqual(self.job["instruction_state"]["q/0"]["status"], "active")
        self.locate()
        self.job["facts"]["point"]["point_base_m"] = [float("nan"), .01, .02]
        self.assertIn("viewpoint", self.refresh()[0])
        self.locate()
        self.assertEqual(self.refresh(), ["Never release the gripper."])
        self.assertEqual(self.job["instruction_state"]["q/0"]["status"], "expired")

    def test_citations_cannot_revoke_policy_or_forge_evidence(self):
        self.issue("Where is the fixture? Never release the gripper.")
        self.locate()
        self.locate("other", "other_fixture")
        self.refresh()
        requests = advice.review_requests(self.job)
        self.assertEqual(requests, [dict(id="q/0", target="fixture")])
        for key, name, version in (("q/1", "point", 1), ("q/0", "other", 1), ("q/0", "point", 42)):
            advice.review_replies(self.job, [{"id": key, "fact": name}], requests, {name: version})
            self.assertIn("Where", self.refresh()[0])
        advice.review_replies(self.job, [{"id":"q/0", "fact":"point"}], requests, {"point": 1})
        self.assertEqual(self.refresh(), ["Never release the gripper."])

    def test_alignment_requires_matching_skill_outcome_after_grasp(self):
        self.job["holding_decisions"] = dict(rear=dict(close_id="c", target="part", accepted=True))
        self.issue("Grasp the part and then align it with the fixture.", count=2)
        self.assertEqual(self.refresh(), ["Align it with the fixture."])
        self.read("result", "align_objects", "skill", dict(observation_id="proof"), frames=["frame"])
        self.job["observation_sources"]["result"]["outcome"] = "aligned"
        proof = dict(aligned=True, target="part", arm="rear", frame_id="frame",
                     destination="other", calibration_version="v", action_id="e")
        self.job["evidence"] = {"proof": proof}
        self.assertTrue(self.refresh())
        proof.update(destination="fixture")
        self.assertFalse(self.refresh())
        state = self.job["instruction_state"]["q/0"]
        self.assertEqual(state["receipt"]["receipt_id"], "c")
        self.assertEqual(state["receipt"]["follow_up"]["kind"], "aligned")

    def test_reusing_an_existing_accepted_grasp_keeps_remaining_work(self):
        self.job["holding_decisions"] = dict(rear=dict(close_id="c", target="part", accepted=True))
        self.issue("Grasp the part and then align it with the fixture.", count=2)
        self.assertEqual(self.refresh(), ["Align it with the fixture."])
        self.issue("Grasp a different part.", key="new", count=2)
        self.assertIn("Grasp a different part.", self.refresh())


class AdviceHistory(TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.model = Mock()
        self.s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(self.model, require_plan=False),
                             experience_mode="off")

    def test_read_then_replan_does_not_replay_a_raw_answer(self):
        self.model.side_effect = [human_choice("What should I check?"),
                                  dict(probes=[], steps=[dict(tool="capture_keyframe", args=dict(camera="fixed", save=False)),
                                              dict(tool="replan")]),
                                  dict(probes=[], steps=[dict(tool="measure")])]
        result = self.s.run(dict(goal="Measure a part", verification=dict(id="measured")), wait=False)
        text = "Capture a fresh image. Do not use package_call for image magnification."
        self.assertTrue(self.db.advise(result.job_id, result.version, result.question_id, text))
        done = self.s.follow(result.job_id, wait=False)
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertEqual(self.model.call_count, 3)
        history = self.model.call_args.args[1]["history"]
        for item in (history["operator_instruction"], history["human_advice"][0]["text"],
                     history["answered_question"]["answer"]):
            self.assertNotIn("Capture a fresh image", item)
            self.assertIn("Do not use package_call", item)
        self.assertEqual(history["instruction_summary"]["counts"]["completed"], 1)
        saved = self.db.load(result.job_id)
        self.assertEqual(saved["human_advice"][0]["text"], text)
        self.assertTrue(active_policy(self.s.catalog, saved)["no_package_zoom"])
        self.assertTrue(conflict(self.s.catalog, saved, "package_call", args=dict(entrypoint="image:zoom")))

    def test_window_applies_to_direct_writes_and_ends_at_the_tool_count(self):
        job = self.s._create(dict(goal="Check the fixture"))
        text = "Use the remaining 2 calls for read-only observations. Keep both arms stationary during this process."
        advice.remember_advice(job, dict(question="q", text=text, version=job["version"], issued={"calls": 7}))
        for calls in (7, 8, 9):
            job.update(calls=calls)
            advice.reconcile_advice(job, [])
            for tool in ("move_l", "set_gripper_width", "probe_view"):
                self.assertEqual(bool(conflict(self.s.catalog, job, tool)), calls < 9, tool)
            self.assertIsNone(conflict(self.s.catalog, job, "stop_motion"))
            self.assertIsNone(conflict(self.s.catalog, job, "get_robot_state"))

    def test_model_cites_a_location_without_retiring_the_next_restriction(self):
        last = dict(probes=[], steps=[dict(tool="measure")])
        self.model.side_effect = [
            human_choice("What evidence do you need?"),
            dict(probes=[], steps=[dict(tool="find_object", target_id="part", args=dict(camera="fixed",
                   target=dict(lower=[200, 0, 0], upper=[255, 50, 50])), **{"as":"found"}), dict(tool="replan")]),
            last]
        result = self.s.run(dict(goal="Measure a part", verification=dict(id="measured")), wait=False)
        clause = result.question_id + "/0"
        last["instruction_evidence"] = [dict(id=clause, fact="found")]
        text = "Where is the part? Do not move the left arm."
        self.assertTrue(self.db.advise(result.job_id, result.version, result.question_id, text))
        done = self.s.follow(result.job_id, wait=False)
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        job = self.db.load(result.job_id)
        self.assertEqual(job["instruction_state"][clause]["receipt"]["cited_by"], "planner")
        self.assertEqual(advice.active_advice(job)[0]["text"], "Do not move the left arm.")
        self.assertEqual(done.actions, ())
