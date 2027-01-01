"""R protocol, stage boundaries and authorization with a synthetic backend only."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.operator.directives import active_policy, conflict
from harness.planner import phase, probe_contract
from harness.planner.planning import ModelPlanner, readonly_reply
from harness.planner.probe_contract import ProbeContractError
from harness.runtime import plan_guard
from harness.runtime.execution import Invocation, NotDispatched
from harness.runtime.fact_store import FactStore, StaleReference
from harness.runtime.journal import StaleCheckpoint
from tests.replies import human_choice


def view(**changes):
    proposal = dict(tool="probe_view", candidate_id="look", target_id="fixture", feature="gap",
                    expected_gain="Resolve the hidden edge", verify="Measure both endpoints",
                    args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist()))
    return {**proposal, **changes}


class ProbeContractTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        self.mock = Mock()
        self.session = ToolSession(cell, journal=self.log, library=Path(tmp.name), experience_mode="off",
                                   planner=ModelPlanner(self.mock, require_plan=False))
        self.job = self.session._create(dict(goal="Align the bracket", intent="action"))
        self.specs = self.session.search()

    def test_every_r_mode_including_specialists_requires_an_array(self):
        for mode in ({}, {"remaining": [dict(tool="measure")]}, {"failure": {"error": "no depth"}},
                     {"completion": {"review_only": True}}, {"image_batch": {"partial": True}}):
            for changes in ({}, dict(probes=None), dict(probes={}), dict(probes="[]"), dict(probes=[{}])):
                with self.subTest(mode=mode, changes=changes), self.assertRaises(ProbeContractError):
                    self.mock.return_value = dict(assessment={}, image_summary="Read", **changes)
                    self.session.planner.plan(self.job["task"], self.specs, self.session.cell.inventory, mode)
        for response in ({}, dict(probes=None), dict(probes=[view()])):
            with self.assertRaises(ProbeContractError):
                readonly_reply(Mock(return_value=response), "Review.", {})
        self.assertEqual(readonly_reply(Mock(return_value=dict(probes=[], values={"x": 1})), "Review.", {}),
                         {"values": {"x": 1}})

    def test_question_and_action_are_not_read_only_escape_routes(self):
        for plan in (dict(probes=[], steps=[dict(tool="measure")]), dict(probes=[], question="Help?"),
                     dict(probes=[], steps=[dict(tool="move_j")], blocker=human_choice("Which?")["blocker"]),
                     dict(probes=[dict(step_ref="unknown")], steps=[dict(tool="capture")]),
                     dict(probes=[dict(step_ref="read")], steps=[dict(tool="measure", step_id="read")]),
                     dict(probes=[view(verify="")]), dict(probes=[view()], steps=[view()])):
            with self.subTest(plan=plan), self.assertRaises(ProbeContractError):
                probe_contract.validate(plan, self.specs, {}, action=True)
        probe_contract.validate(human_choice("Which fixture?"), self.specs, {}, action=True)
        probe_contract.validate(dict(probes=[], steps=[dict(tool="measure")]), self.specs, {})

    def test_bad_revision_does_not_adopt_steps_rule_or_fallback(self):
        job = self.job
        job.update(probes=[view()], steps=[dict(tool="measure")], version=5, position=0,
                   answered_question={"id": "human", "text": "Use the outside face."})
        keys = ("probes", "steps", "version", "position", "answered_question", "task")
        before = deepcopy({k: job[k] for k in keys})
        self.mock.return_value = dict(steps=[dict(tool="move_j")], verification={"id": "present"})
        with self.assertRaisesRegex(ProbeContractError, "missing_probes"):
            self.session._plan(job, "repair")
        self.assertEqual({k: job[k] for k in keys}, before)
        self.assertEqual(job["requests"], 1)
        self.assertFalse(self.session.cell.backend.writes)

    def test_late_planning_reply_cannot_replace_new_checkpoint(self):
        def late(*args):
            other = self.log.load(self.job["id"])
            other["position"] = 2
            self.log.save(other, advance_run=True)
            return dict(probes=[view()], steps=[dict(tool="measure")])
        self.mock.side_effect = late
        with self.assertRaises(StaleCheckpoint):
            self.session._plan(self.job)
        self.assertEqual(self.log.load(self.job["id"])["position"], 2)
        self.assertFalse(self.session.cell.backend.writes)

    def test_request_has_target_feature_and_request_identity(self):
        history = dict(viewpoint_request=dict(request_id="fresh", target_id="fixture", feature="gap"))
        for plan in (dict(probes=[view(target_id="another")]), dict(probes=[view(feature="center")]),
                     dict(probes=[view()], request_id="old"), dict(probes=[], steps=[dict(tool="capture")])):
            with self.assertRaises(ProbeContractError):
                probe_contract.validate(plan, self.specs, history)
        probe_contract.validate(dict(probes=[view()], request_id="fresh"), self.specs, history)

    def test_bound_literal_in_both_plan_and_probes_needs_new_source(self):
        store = FactStore(self.session, self.job)
        step = dict(tool="get_joints", args=dict(arm="left"))
        store.publish("sample", dict(q_rad=[.1]*6), step, "v1/0")
        target = dict(tool="move_j", args=dict(arm="left", q_rad=[.1]*6), depends_on=["$sample.q_rad"])
        steps, probes = plan_guard.bind(self.session, self.job,
                                        dict(steps=[target], probes=[view(depends_on=["$sample"])]),
                                        dict(self.job["fact_versions"]))
        store.publish("sample", dict(q_rad=[.2]*6), step, "v1/1")
        for row in steps + probes:
            with self.assertRaisesRegex(StaleReference, "stale_plan_input"):
                plan_guard.check_inputs(self.session, self.job, row)
        self.assertFalse(self.session.cell.backend.writes)

    def test_separate_host_motion_reset_and_contact(self):
        job, catalog = self.job, self.session.catalog
        job["human_advice"] = [dict(text="Do not move or reset the left arm. Do not press down.")]
        self.assertFalse(conflict(catalog, job, "capture", args=dict(camera="left_wrist")))
        self.assertTrue(conflict(catalog, job, "probe_view", args=view()["args"], candidate=True))
        with self.assertRaisesRegex(NotDispatched, "operator_forbidden_move"):
            Invocation(self.session, job, "v1/1").submit("left", "move_j", {"q_rad": [.1]*6})
        job["human_advice"].append(dict(text="You may move the left observation arm if necessary. "
                                            "This supersedes my previous restriction against moving the left arm."))
        self.assertFalse(conflict(catalog, job, "probe_view", args=view()["args"], candidate=True))
        self.assertFalse(conflict(catalog, job, "move_j", args=dict(arm="left")))
        self.assertTrue(conflict(catalog, job, "reset_arm", args=dict(arm="left")))
        self.assertTrue(conflict(catalog, job, "probe_contact", args=dict(arm="rear")))
        self.assertFalse(conflict(catalog, job, "stop_motion"))
        self.assertFalse(self.session.cell.backend.writes)

    def test_current_phase_reads_and_alignment_are_independent_of_contact(self):
        job = self.job
        job.update(plan_source="model", phase_contract=dict(phase="non_contact_alignment",
                   target_id="fixture", required_features=["direction"], action_scope="non_contact",
                   evidence=dict(direction="$part.direction", clearance_m="$part.clearance_m")))
        source = dict(tool="find_object", target_id="fixture", feature="direction")
        store = FactStore(self.session, job)
        store.publish("part", dict(center=[0, 0, 1]), source, "v1/0")
        self.assertIsNone(phase.require_action(self.session, job, dict(tool="check_motion")))
        self.assertIsNone(phase.require_action(self.session, job, view()))
        with self.assertRaisesRegex(ValueError, "missing_feature:direction"):
            phase.require_action(self.session, job, dict(tool="probe_alignment"))
        with self.assertRaisesRegex(ProbeContractError, "missing_feature"):
            phase.require_evidence(self.session, job, dict(target_id="fixture", feature="direction"),
                                   dict(direction="$part.center"))
        store.publish("part", dict(direction=[1, 0, 0], clearance_m=.03), source, "v1/1")
        self.assertEqual(len(phase.require_action(self.session, job, dict(tool="probe_alignment"))), 2)
        with self.assertRaisesRegex(ValueError, "phase_scope"):
            phase.require_action(self.session, job, dict(tool="probe_contact"))
        self.assertFalse(self.session.cell.backend.writes)

    def test_stop_at_measured_alignment_survives_reattachment(self):
        job = self.job
        job.update(human_advice=[dict(id="stop", version=1, text="Stop after alignment.")],
                   version=1, fact_tools={}, steps=[dict(tool="probe_alignment"), dict(tool="set_gripper_width")])
        self.assertTrue(active_policy(self.session.catalog, job)["stop_after_alignment"])
        self.session._run_step = Mock(return_value=(dict(aligned=True, error_m=.0004), ""))
        result = self.session._drive(job)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertIn("clearance_m=unknown", result.reason)
        self.assertEqual(self.session.resume(result.job_id).question_id, result.question_id)
        self.assertEqual(self.session._run_step.call_count, 1)
        self.assertFalse(job.get("human"))
        self.assertFalse(self.session.cell.backend.writes)

    def test_duplicate_view_cannot_hide_behind_a_referenced_step(self):
        from harness.planner.exploration import digest
        job = self.job
        request = job["viewpoint_request"] = dict(
            target_id="fixture", feature="gap", epoch=self.log.latest_action(job["cell"]),
            run_epoch=job["run_epoch"], calibration=self.session.cell.revision, view_recoverable=True)
        ref = dict(step_ref="view")
        old = view(step_id="view")
        plan = dict(steps=[old], probes=[ref])
        probe_contract.validate(plan, self.specs, dict(viewpoint_request=request), action=True)
        steps, _ = plan_guard.bind(self.session, job, plan, {})
        job["attempted_probes"] = [digest(["probe_view", "left_wrist", old["args"]["T_base_camera"]])]
        with self.assertRaisesRegex(ProbeContractError, "already_attempted"):
            plan_guard.check_requested_step(self.session, job, steps[0], "v1/0")
        self.assertFalse(self.session.cell.backend.writes)

    def test_crash_after_dispatch_recovers_the_receipt_without_resolving_a_new_target(self):
        job = self.job
        cell = self.session.cell
        store = FactStore(self.session, job)
        sample = dict(tool="get_joints", args=dict(arm="left"))
        store.publish("sample", dict(q_rad=[.1]*6), sample, "v1/0")
        motion = dict(tool="move_j", args=dict(arm="left", q_rad="$sample.q_rad"))
        job.update(steps=[sample, motion], version=1, position=1, plan_source="model")
        with plan_guard.prepared(self.session, job, motion, store.facts):
            before = self.log.load(job["id"])
            value, error = self.session._run_step(job, motion, store.facts)
        self.assertFalse(error)
        self.assertEqual(value["state"], "COMPLETED")
        self.assertEqual(before["position"], 1)
        self.assertEqual(len(cell.backend.writes), 1)
        fresh = ToolSession(cell, journal=self.log, library=self.session.library, experience_mode="off")
        # Only the intent and its receipt have reached the journal. No cursor advance or failure exists.
        fresh.resume(job["id"])
        after = self.log.load(job["id"])
        self.assertEqual(after["position"], 2, after.get("reason"))
        self.assertEqual(len(self.log.actions(job["id"])), 1)
        self.assertEqual(self.log.actions(job["id"])[0]["intent"]["args"]["q_rad"], [.1]*6)
        self.assertNotIn("sample", after["facts"])
