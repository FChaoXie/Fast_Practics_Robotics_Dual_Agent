"""Deterministic task-mode regressions independent of any local robot or live journal."""
from tests.replies import human_choice
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import numpy as np

from harness import ToolSession, Journal, Workcell, read_cell
from harness.operator.directives import active_policy, conflict
from harness.planner.advice import active_advice, reconcile_advice
from harness.planner.planning import JsonModel, ModelPlanner, _rejection
from harness.registry.extensions import invoke_package
from harness.skills.compat_tools import _rgb


def rejection(message, status=400):
    error = dict(type="invalid_request_error", param="messages[1].content", message=message)
    return HTTPError("https://offline.invalid", status, "bad", {"x-request-id": "req-demo"},
                     BytesIO(json.dumps(dict(error=error)).encode()))


class TaskRecovery(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Journal(Path(tmp.name) / "copy.db")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.model = Mock()
        self.callback = Mock(return_value=None)
        self.s = ToolSession(self.cell, journal=self.db, planner=ModelPlanner(self.model, require_plan=False),
                             experience_mode="off", library=Path(tmp.name) / "skills", on_pause=self.callback)
        self.task = dict(goal="Measure the sample", verification={"id": "measured"},
                         budget=dict(requests=8, calls=64, human=3))
        self.measure = dict(tool="measure", args=dict(camera="fixed"))

    def events(self, out, kind):
        return [r for r in self.db.events(out.job_id) if r["kind"] == kind]

    def test_context_fault_has_one_reduced_repair_and_no_human(self):
        self.s.planner = ModelPlanner(JsonModel(api_key="sk-private"), require_plan=False)
        reply = dict(choices=[dict(message=dict(content=json.dumps(dict(probes=[], steps=[self.measure]))))])
        with patch("harness.planner.planning.urlopen", side_effect=[
                rejection("context length exceeded sk-private"), BytesIO(json.dumps(reply).encode())]) as transport:
            result = self.s.run(self.task, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(transport.call_count, 2)
        self.assertIn(b"request_repair", transport.call_args.args[0].data)
        self.assertEqual([r["request_kind"] for r in self.events(result, "reasoning_request")], ["main", "repair"])
        outcomes = self.events(result, "reasoning_result")
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(outcomes[0]["diagnostic"]["category"], "context_length")
        self.assertEqual(outcomes[0]["diagnostic"]["request_id"], "req-demo")
        self.assertNotIn("sk-private", str(self.db.events(result.job_id)))
        self.assertNotIn("planning", self.db.load(result.job_id))
        self.callback.assert_not_called()

    def test_unknown_rejection_is_bounded_and_passive_on_restart(self):
        self.s.planner = ModelPlanner(JsonModel(api_key="sk-private"), require_plan=False)
        with patch("harness.planner.planning.urlopen", side_effect=[rejection(""), rejection("")]) as transport:
            first = self.s.run(self.task, wait=False)
            second = self.s.follow(first.job_id, wait=False)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual((first.status, first.question_id), ("WAITING_INPUT", second.question_id))
        self.assertEqual(self.db.load(first.job_id)["human"], 1)
        self.callback.assert_called_once()
        self.assertEqual(self.events(first, "reasoning_result")[-1]["diagnostic"]["category"], "unknown_rejection")

    def test_structured_rejections_and_worker_limits(self):
        for status, text, expected in [(400, "too many images", "image_count"), (413, "", "image_size"),
                                       (422, "unsupported parameter", "unsupported_parameter"),
                                       (429, "", "transient"), (400, "", "unknown_rejection")]:
            error = _rejection(rejection(text, status), True)
            self.assertEqual(error.diagnostic["category"], expected)
        with self.assertRaisesRegex(ValueError, "package_output_too_large"):
            invoke_package(["scipy"], "scipy.ndimage:affine_transform",
                           kwargs={"output_shape": [600, 600, 3]}, offline=True)
        frame = [[[1, 2, 3]] * 20] * 12
        self.assertEqual(_rgb(dict(result=frame)).shape, (12, 20, 3))
        with self.assertRaisesRegex(ValueError, "image_contract"):
            _rgb(dict(rgb=frame, result=frame))
        body = json.loads(JsonModel._content(dict(history=dict(failure=dict(output=dict(result=frame))))))
        self.assertEqual(body["history"]["failure"]["output"]["result"]["shape"], [12, 20, 3])
        self.assertEqual(np.asarray(frame).shape, (12, 20, 3))

    def test_snapshot_read_is_single_use_and_fresh_opt_out(self):
        def read(tool, key, **opts):
            return dict(tool=tool, args=dict(arm="rear"), **{"as": key}, **opts)
        self.model.return_value = dict(probes=[], steps=[read("get_robot_state", "snapshot"),
              read("get_joint_velocities", "same"), read("get_joint_velocities", "second"),
              read("get_joints", "different", fresh=True), self.measure])
        with patch("harness.runtime.batch.monotonic", return_value=1):
            result = self.s.run(self.task, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([r["name"] for r in self.events(result, "snapshot_reused")], ["get_joint_velocities"])
        self.assertEqual(self.model.call_count, 1)
        events = self.events(result, "tool")
        self.assertEqual(len([r for r in events if r["name"] == "get_joint_velocities"]), 2)
        self.assertEqual(sum(r["charged"] for r in events), self.db.load(result.job_id)["calls"])

    def test_missing_boolean_precondition_prevents_dispatch(self):
        move = dict(tool="set_gripper_width", step_id="adjust", args=dict(arm="rear", width=.025),
                    when_true="$reading.approved")
        self.model.side_effect = [dict(probes=[dict(step_ref="adjust")], steps=[dict(self.measure, **{"as": "reading"}), move]),
                                  dict(probes=[], steps=[dict(self.measure, **{"as": "new_sample"})])]
        result = self.s.run(self.task, wait=False)
        self.assertFalse(result.actions)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.model.call_count, 2)
        self.callback.assert_not_called()

    def test_cleanup_returns_to_task_instead_of_verifying_cleanup(self):
        self.model.side_effect = [human_choice("Which camera?"), dict(probes=[], steps=[self.measure])]
        out = self.s.run(self.task, wait=False)
        steps = [dict(tool="remember", args=dict(name=f"alias_{i}", value=i)) for i in range(5)]
        self.assertTrue(self.db.advise(out.job_id, out.version, out.question_id, "/steps " + json.dumps(steps)))
        result = self.s.follow(out.job_id, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.events(result, "maintenance_complete")[0]["completed"], 5)
        self.assertEqual(len(self.events(result, "verification")), 1)
        self.assertEqual(self.model.call_count, 2)

    def test_rephrased_question_after_read_does_not_charge_twice(self):
        self.model.side_effect = [human_choice("Which camera should I use?"),
                                  dict(probes=[], steps=[dict(tool="get_workcell"), dict(tool="replan")]),
                                  human_choice("Please choose a camera."), human_choice("Which camera?")]
        out = self.s.run(self.task, wait=False)
        self.assertTrue(self.db.advise(out.job_id, out.version, out.question_id, "Use fixed camera."))
        again = self.s.follow(out.job_id, wait=False)
        self.assertEqual(again.status, "WAITING_INPUT", again.reason)
        self.assertEqual(len(self.events(again, "human_request")), 1)
        self.assertEqual(self.callback.call_count, 1)
        self.assertTrue(self.events(again, "clarification_suppressed"))

    def test_v52_and_v64_positive_instructions_retire_by_completed_receipt_only(self):
        original = "Proceed with the transport lift as the next physical operation. Preserve the current gripper state. "
        original += "Do not regrasp, reopen the gripper, or repeat probe_lift. Do not use package_call for image magnification."
        job = dict(task=self.task, version=64, human_advice=[
            dict(id="trial", version=51, text="Please schedule probe_lift directly as the next explicit execution step."),
            dict(id="move", version=62, text=original)],
            steps=[{}, {}, dict(tool="move_l", step_id="transport_lift")])
        trial = dict(id="A", path="v52/0.lift.1", state="COMPLETED", intent=dict(operation="move_l", device="rear"))
        move = dict(trial, id="B", path="v64/2", state="NOT_SENT")
        reconcile_advice(job, [trial, move])
        self.assertEqual([r["text"] for r in active_advice(job)], [original])
        reconcile_advice(job, [trial, move, dict(move, id="C", state="COMPLETED")])
        self.assertNotIn("Proceed with", active_advice(job)[0]["text"])
        self.assertEqual(job["human_advice"][1]["text"], original)
        self.assertTrue(active_policy(self.s.catalog, job)["preserve_gripper"])
        self.assertTrue(conflict(self.s.catalog, job, "probe_lift"))
        self.assertTrue(conflict(self.s.catalog, job, "set_gripper_width"))
        self.assertTrue(conflict(self.s.catalog, job, "package_call", args=dict(entrypoint="scipy.ndimage:affine_transform")))
        self.assertFalse(conflict(self.s.catalog, job, "package_call", args=dict(entrypoint="numpy:mean")))
