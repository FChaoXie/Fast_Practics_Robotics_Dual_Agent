"""Re-entry uses one absolute target and the original nested dispatch path."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.execution import Invocation, NotDispatched
from harness.runtime.journal import StaleCheckpoint, Unresolved


class ActionIdentity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "jobs.sqlite3"
        self.log = Journal(self.path)
        self.addCleanup(lambda: self.log.close())
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.log)

    def test_receipt_requires_the_complete_effective_command(self):
        submit = lambda intent: self.log.submit("A", "job", "v1/2", intent, write)
        write = Mock(return_value={"state": "COMPLETED"})
        path = np.arange(120.).reshape(20, 6)
        intent = dict(operation="move_j", device="left", calibration="v1", version=1,
                      args=dict(q_rad=np.zeros(6), speed_percent=30, options=dict(path=path, enabled=True)))
        receipt = submit(intent)
        previous = self.log.actions("job")[0]["intent"]
        self.assertEqual(previous["args"]["options"]["path"], path.tolist())
        same = dict(intent, version=2, args=dict(options=dict(enabled=True, path=path.tolist()),
                                                 q_rad=(0,) * 6, speed_percent=30))
        self.assertEqual(submit(same), receipt)
        for changes in (dict(q_rad=[.00001] * 6), dict(speed_percent=31), dict(trajectory_steps=4),
                        dict(options=dict(path=path, enabled=1)), dict(options=dict(path=path+1, enabled=True))):
            changed = dict(intent, args=dict(intent["args"], **changes))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "new.*action step"):
                submit(changed)
        for changes in (dict(calibration="v2"), dict(device="rear"), dict(operation="move_l")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "cannot reuse"):
                submit(dict(intent, **changes))
        write.assert_called_once_with()

    def test_inflight_must_match_and_unknown_is_never_replayed(self):
        for status, error in (("IN_FLIGHT", ValueError), ("UNKNOWN", Unresolved)):
            write = Mock(return_value={"state": status})
            def send(width):
                intent = dict(operation="set_gripper_width", args=dict(width_m=width, effort_nm=1.))
                return self.log.submit(status, "job", "v1/0", intent, write)
            if status == "UNKNOWN":
                with self.assertRaises(Unresolved):
                    send(.02)
            else:
                self.assertEqual(send(.02).state, status)
            with self.assertRaises(error):
                send(.04)
            write.assert_called_once_with()

    def test_resume_after_delayed_receipt_preserves_absolute_target_and_child_path(self):
        backend = self.cell.backend
        original = backend.call

        def delayed(arm, operation, **args):
            data = original(arm, operation, **args)
            return {"state": "IN_FLIGHT"} if operation in ("move_l", "move_j") else data

        cases = [
            ("move_relative", dict(delta_m=[.01, .02, .03])),
            ("rotate_relative", dict(rotvec=[0., .25, 0.])),
            ("adjust_view", dict(camera="left_wrist", delta_rad=.02)),
            ("adjust_view", dict(camera="left_wrist", T_base_camera=np.eye(4).tolist())),
            ("look_at", dict(camera="left_wrist", xyz=[.3, .1, .2], up=[0., 0., 1.])),
        ]
        for name, args in cases:
            with self.subTest(tool=name), patch.object(backend, "call", side_effect=delayed):
                result = self.session.run_task({"goal": "offline",
                    "steps": [{"tool": name, "as": "motion", "args": args}],
                    "verification": {"id": "equals", "value": "$motion.state", "target": "COMPLETED"}})
                self.assertEqual(result.status, "RECONCILE", result.reason)
                receipt, = result.actions
                self.assertEqual(receipt["state"], "IN_FLIGHT")
                self.log.reconcile(receipt["id"], "COMPLETED", "test", "simulated feedback")
                self.log.close()
                self.log = Journal(self.path)
                self.session = ToolSession(self.cell, journal=self.log)
                with patch.object(backend, "call", side_effect=AssertionError("unexpected reread or write")), \
                        patch.object(backend, "camera_mount", side_effect=AssertionError("mount recalculated")):
                    resumed = self.session.resume(result.job_id)
                self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
                self.assertEqual(resumed.facts["motion"]["action_id"], receipt["id"])
                self.assertEqual(len(resumed.actions), 1)
        self.assertEqual(len(backend.writes), len(cases))

    def test_same_path_with_new_delta_or_speed_goes_to_recovery(self):
        for changes in (dict(delta_m=[.03, 0, 0]), dict(speed_percent=22)):
            with self.subTest(changes=changes):
                job = self.session._create({"goal": "test"})
                step = dict(tool="move_relative", args=dict(delta_m=[.01, 0, 0], speed_percent=30))
                job.update(steps=[step], version=1)
                Invocation(self.session, job, "v1/0").invoke(step["tool"], step["args"])
                job = self.log.load(job["id"])
                job["steps"][0]["args"].update(changes)
                self.log.save(job)
                result = self.session.resume(job["id"])
                self.assertEqual(result.status, "WAITING_INPUT")
                self.assertIn("Plan a new action step", result.reason)
                self.assertEqual(len(result.actions), 1)
                # A new step may deliberately use the new target, but never
                # from a checkpoint that predates the completed recovery.
                with self.assertRaises(StaleCheckpoint):
                    Invocation(self.session, job, "v2/0").invoke(step["tool"], job["steps"][0]["args"])
                self.assertEqual(len(self.log.actions(job["id"])), 1)
                job = self.log.load(job["id"])
                new = Invocation(self.session, job, "v2/0").invoke(step["tool"], job["steps"][0]["args"])
                self.assertNotEqual(new["action_id"], result.actions[0]["id"])

    def test_confirmed_not_sent_can_resample_a_new_origin(self):
        backend = self.cell.backend
        original = backend.call

        def reject(arm, operation, **args):
            return {"state": "NOT_SENT"} if operation == "move_l" else original(arm, operation, **args)

        job = self.session._create({"goal": "test"})
        with patch.object(backend, "call", side_effect=reject), self.assertRaises(NotDispatched):
            Invocation(self.session, job, "step").invoke("move_relative", {"delta_m": [.01, 0, 0]})
        backend.arms["left"]["T_base_tcp"][0][3] = .1
        Invocation(self.session, job, "step").invoke("move_relative", {"delta_m": [.03, 0, 0]})
        self.assertAlmostEqual(backend.arms["left"]["T_base_tcp"][0][3], .13)
        self.assertEqual([row["state"] for row in self.log.actions(job["id"])], ["NOT_SENT", "COMPLETED"])
