"""In-memory recovery snapshots and scripted replies. No drivers or provider calls."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.exploration import observe
from harness.planner.planning import ModelPlanner
from harness.resilience import decisions, recovery
from harness.resilience.supervision import Supervisor


READ = dict(probes=[], steps=[dict(tool="measure", args=dict(camera="fixed"))])
FUTURE = dict(kind="capability", scope="future", requires_human=True,
              reason="Guarded contact unavailable", missing=["contact protection"])
EVIDENCE = dict(kind="evidence", scope="current", reason="Unknown orientation", missing=["notch"],
                rejected=["The fixed view lacks valid depth."])


class ClarificationTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.model = Mock()
        self.callback = Mock(return_value=None)
        self.session = ToolSession(self.cell, journal=self.log, planner=ModelPlanner(self.model, require_plan=False),
                                   experience_mode="off", library=Path(self.tmp.name), on_pause=self.callback)
        self.task = dict(goal="Measure", intent="observe", verification=dict(id="measured"),
                         budget=dict(requests=8, calls=30, human=2))

    def events(self, job_id, kind):
        return [e for e in self.log.events(job_id) if e["kind"] == kind]

    def test_only_current_authority_and_controls_can_override_recovery(self):
        snapshot = dict(source="model", viewpoint=True, blocker=deepcopy(FUTURE))
        for fields, expected in (({}, "revise"), (dict(signal="pause", locked=True), "PAUSED"),
                                 (dict(signal="cancel", outstanding=True), "CANCELLED"),
                                 (dict(locked=True), "SAFETY_HOLD"), (dict(outstanding=True), "RECONCILE"),
                                 (dict(boundary=True), "report"), (dict(restricted=True), "ask"),
                                 (dict(blocker=dict(kind="permission")), "ask")):
            initial = dict(snapshot, **fields)
            before = deepcopy(initial)
            self.assertEqual(decisions.adjudicate(initial)["action"], expected)
            self.assertEqual(initial, before)

    def test_both_apis_repair_a_missing_measurement_before_requesting_help(self):
        for managed in (False, True):
            self.model.reset_mock()
            self.model.side_effect = [dict(question="Which side faces the reference?", blocker=EVIDENCE,
                                           probes=[], steps=[], deferred_blockers=[FUTURE]), READ]
            result = self.session.run(self.task, wait=False) if managed else self.session.run_task(self.task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            history = self.model.call_args.args[1]["history"]
            self.assertEqual(history["recovery_request"]["kind"], "missing_evidence")
            self.assertEqual(history["deferred_blockers"], [FUTURE])
            saved = self.log.load(result.job_id)
            self.assertEqual(saved["request_counts"], dict(main=1, repair=1))
            self.assertNotIn("clarification", saved)
            self.assertFalse(self.events(result.job_id, "human_request"))
            self.assertFalse(result.actions)
        self.callback.assert_not_called()

    def test_answer_reuse_requires_a_current_instruction_and_the_same_decision(self):
        question = "Which camera should I use?"
        text = "Use the fixed camera."
        job = dict(task={}, clarification=question, question="q", phase="survey",
                   answered_question=dict(question=question, id="q", answer=text, epoch="a"),
                   human_advice=[dict(id="q", text=text, status="active")])
        decisions.record_question(job, question, "a")
        decisions.commit_question(job)
        self.assertTrue(decisions.answered(job, "Please choose a camera.", "a"))
        self.assertFalse(decisions.answered(job, question, "b"))
        self.assertFalse(decisions.answered(dict(job, phase="verify"), question, "a"))
        self.assertEqual(decisions.record_question(job, question, "a"), "q")
        job["human_advice"][0]["status"] = "revoked"
        self.assertFalse(decisions.answered(job, question, "a"))
        self.assertIsNone(decisions.record_question(job, question, "a"))

    def test_repeated_blocker_is_bounded_and_reconnect_is_passive(self):
        self.model.return_value = dict(question="Which reference is required?", blocker=EVIDENCE, probes=[])
        task = dict(self.task, budget=dict(replans=5, requests=10, human=2))
        result = self.session.run(task, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(len(self.events(result.job_id, "human_request")), 1)
        saved = self.log.load(result.job_id)
        again = self.session.follow(result.job_id, wait=False, wait_for_reply=True)
        self.assertEqual(again.question_id, result.question_id)
        self.assertEqual(self.log.load(result.job_id)["run_epoch"], saved["run_epoch"])
        self.assertEqual(self.model.call_count, 2)
        self.callback.assert_called_once()

    def test_resume_between_recovery_handoff_and_arbitration_keeps_permission_gate(self):
        question = "Authorize a new observation?"
        reply = dict(probes=[], question=question, blocker=dict(
            kind="permission", scope="current", reason="Observation restricted",
            missing=["camera approval"], requires_human=True))
        for managed in (False, True):
            with self.subTest(managed=managed):
                job = self.session._create(self.task)
                job.update(steps=deepcopy(READ["steps"]), plan_source="model", version=3)
                pending = recovery.clarify(self.session, job, reply, managed=True)
                self.assertEqual(pending.status, "RECOVERING")
                result = (self.session.follow(job["id"], wait=False) if managed
                          else self.session.resume(job["id"]))
                self.assertEqual(result.status, "WAITING_INPUT", result.reason)
                self.assertEqual(result.reason, question)
                self.assertEqual(len(self.events(job["id"], "human_request")), 1)
                self.assertFalse(self.events(job["id"], "tool"))
                self.assertFalse(result.actions)
                self.model.assert_not_called()

    def test_invalid_probes_only_one_targeted_repair_and_no_issued_actions(self):
        invalid = dict(probes=[], steps=[dict(tool="set_gripper_width", args=dict(arm="rear", width=.025))])
        self.model.return_value = invalid
        result = self.session.run(dict(self.task, budget=dict(replans=5, requests=10)), wait=False)
        self.assertFalse(result.actions)
        self.assertEqual(self.model.call_count, 2)
        request = self.model.call_args.args[1]["history"]["recovery_request"]
        self.assertEqual(request["code"], "empty_probes")
        self.assertEqual(result.version, 0)
        self.assertFalse(self.log.load(result.job_id)["steps"])
        self.assertEqual(len(self.events(result.job_id, "human_request")), 1)

    def test_stall_respects_the_same_incident_ceiling_in_both_apis(self):
        task = dict(self.task, intent="action", budget=dict(max_recoveries=0, requests=4, calls=50))
        for managed in (False, True):
            with self.subTest(managed=managed):
                self.model.reset_mock()
                steps = [dict(tool="measure", args=dict(camera="fixed"), target_id="part",
                              feature="notch", **{"as": f"m{n}"}) for n in range(3)]
                self.model.return_value = dict(probes=[], steps=steps, blocker=EVIDENCE)
                result = self.session.run(task, wait=False) if managed else self.session.run_task(task)
                self.assertEqual(result.status, "WAITING_INPUT", result.reason)
                self.assertIn("vision retry ceiling (total 0/0", result.reason)
                self.model.assert_called_once()
                self.assertEqual(len(self.events(result.job_id, "viewpoint_request")), 1)
                self.assertFalse(result.actions)

    def test_structured_quota_requires_an_exhausted_resource_not_an_operator_answer(self):
        plan = dict(probes=[], question="Can I continue?", blocker=dict(
            kind="budget", reason="No remaining model allowance", missing=["requests"], requires_human=True))
        self.model.side_effect = [plan, READ]
        result = self.session.run(dict(self.task, budget=dict(requests=1)), wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertIn("Blocking: requests", result.reason)
        self.assertFalse(self.events(result.job_id, "human_request"))
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, "/extend requests=1"))
        done = self.session.follow(result.job_id, wait=False)
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertFalse(self.events(done.job_id, "human_request"))

    def test_v72_feature_persists_across_auxiliary_work_and_motion(self):
        job = self.session._create(self.task)
        read = dict(tool="to_world", target_id="part", feature="notch", args=dict(camera="fixed"))
        failed = recovery.make_failure(job, self.session.catalog, read, "LookupError: missing_depth", None)
        self.assertEqual(failed["category"], "missing_depth")
        self.assertTrue(failed["same_input_blocked"] and failed["view_recoverable"])
        used, _ = recovery.repair_state(job, self.session.catalog, failed)
        used.update(local=1, model=2)
        job["last_action_id"] = "completed-observation"
        retry = dict(read, tool="fit_plane", args=dict(camera="other"))
        stalled = recovery.make_failure(job, self.session.catalog, retry, "stalled_observation", None)
        self.assertEqual(stalled["incident_id"], failed["incident_id"])
        self.assertEqual(stalled["root_error"], "LookupError: missing_depth")
        self.assertTrue(stalled["view_recoverable"])
        self.assertFalse(stalled["deterministic"])
        recovery.repair_state(job, self.session.catalog, stalled)
        observe(job, retry, dict(center=[0., 0., 0.], normal=[0., 0., 1.], frame_id="fresh"), "",
                epoch=job["last_action_id"])
        recovery.resolve_incident(job, retry)
        self.assertEqual(job["repairs"]["geometry"], dict(local=1, model=2))
        other = recovery.make_failure(job, self.session.catalog, dict(read, feature="key"), "missing_depth", None)
        self.assertNotEqual(failed["incident_id"], other["incident_id"])
        stale = recovery.make_failure(job, self.session.catalog, read, "ValueError: box_frame_changed", None)
        self.assertEqual(stale["category"], "stale_reference")
        self.assertFalse(stale.get("view_recoverable"))

    def test_v72_permission_is_a_separate_decision_after_the_future_request(self):
        job = self.session._create(self.task)
        job["phase"] = "orientation"
        step = dict(tool="cloud_stats", target_id="part", feature="notch")
        job["failure"] = recovery.make_failure(job, self.session.catalog, step, "stalled_observation", None)
        used, caps = recovery.repair_state(job, self.session.catalog)
        used.update(local=1, model=2)
        self.assertEqual(caps["total"], 5)
        job["viewpoint_request"] = dict(request_id="view-017", feature="notch", target_id="part")
        job.update(steps=[step], version=72)
        self.model.return_value = dict(question="Authorize only the observer move?", probes=[],
                                      blocker=dict(kind="permission", reason="Observer motion restricted",
                                                   missing=["observer authorization"], requires_human=True))
        waiting = recovery.clarify(self.session, job, dict(question="Confirm orientation and help with insertion?",
                                   probes=[], blocker=FUTURE), managed=True)
        result = Supervisor(self.session, wait=False)._recover(job, waiting)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.model.assert_called_once()
        history = self.model.call_args.args[1]["history"]
        self.assertEqual(history["recovery_request"]["kind"], "new_view")
        self.assertEqual(history["deferred_blockers"], [FUTURE])
        self.assertIn("Authorize only the observer move?", result.reason)
        self.assertNotIn("help with insertion", result.reason)
        self.assertEqual(used, dict(local=1, model=3))
        self.assertEqual(len(self.events(job["id"], "human_request")), 1)
        self.assertFalse(result.actions)

    def test_v78_path_geometry_and_global_quota_are_separate(self):
        job = self.session._create(dict(self.task, budget=dict(requests=100, calls=1500, human=40)))
        job.update(requests=100, main_rounds=47, calls=1498, human=27)
        result = dict(distinct_targets=1, seed_attempts=46, candidates=[
            dict(failed_sample=44, gaps=["ik_solution_not_found"], collision_checked=False,
                 seed_attempts=46, failed_sample_seed_attempts=3)])
        for seed in (1, 2):
            step = dict(tool="plan_nearby", target_id="part", feature="orientation",
                        args=dict(arm="rear", T_base_tcp="$goal", seeds_rad=[[seed]*6]))
            failure = recovery.make_failure(job, self.session.catalog, step, "no_feasible_candidate", result)
            job.update(failure=failure, steps=[step])
            used, _ = recovery.repair_state(job, self.session.catalog)
        used.update(local=1, model=2)
        self.assertEqual(failure["path_failure"]["distinct_routes"], 1)
        self.assertEqual(failure["path_failure"]["failed_samples"], [44])
        self.assertEqual(failure["path_failure"]["distinct_targets"], 1)
        self.assertEqual(failure["path_failure"]["seed_attempts"], 46)
        route, = failure["path_failure"]["routes"].values()
        self.assertEqual(route["failed_sample_seed_attempts"], 3)
        waiting = recovery.clarify(self.session, job, dict(question="Please help plan another path.", probes=[],
                                   blocker=dict(kind="path", reason="IK failed", rejected=["direct"])), managed=True)
        paused = Supervisor(self.session, wait=False)._recover(job, waiting)
        self.assertEqual(paused.status, "WAITING_INPUT", paused.reason)
        self.assertTrue(job["budget_wait"])
        self.assertEqual(job["human"], 27)
        self.assertEqual(used, dict(local=1, model=2))
        self.assertFalse(self.events(job["id"], "human_request"))
        self.assertFalse(self.events(job["id"], "recovery"))
        self.assertTrue(job["pending_revision"])
        self.model.assert_not_called()
        self.assertFalse(paused.actions)
