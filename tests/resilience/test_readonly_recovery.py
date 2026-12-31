"""Observation-only re-entry must never reserve a device action."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.execution import Invocation, NotDispatched, observation_only
from harness.runtime.journal import Unresolved


class ReadOnlyRecovery(unittest.TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.backend = Mock(spec=["call"])
        self.backend.call.return_value = {"state": "COMPLETED"}
        self.cell = Workcell(*read_cell("sim"), backend=self.backend)
        self.session = ToolSession(self.cell, journal=self.log)
        self.job = self.session._create(dict(goal="offline"))

    def invoke(self, name, path="v0/0", **args):
        return Invocation(self.session, self.job, path).invoke(name, args)

    def test_nested_skill_replays_completed_child_and_reads_without_new_write(self):
        self.session.create_skill(name="close_and_read", effect="observe_after_close",
            steps=[{"tool": "set_gripper_width", "args": dict(arm="rear", width_m=.01), "as": "close"},
                   dict(tool="get_joints", args=dict(arm="rear"))],
            outputs=dict(receipt="$close", joints="$last"))
        first = self.invoke("set_gripper_width", "v0/0.1", arm="rear", width_m=.01)
        latest = self.invoke("set_gripper_width", "v0/1", arm="rear", width_m=.02)
        self.job["evidence"]["part"] = {"arm": "rear"}
        self.backend.call.reset_mock()
        self.backend.call.return_value = {"q_rad": [0.] * 6}
        with observation_only(self.session):
            result = self.invoke("close_and_read")
            self.assertEqual(result["receipt"], first)
            self.assertEqual(result["joints"]["q_rad"], [0.] * 6)
            with self.assertRaisesRegex(NotDispatched, "observation_only"):
                self.invoke("close_and_read", "v0/2")
        self.backend.call.assert_called_once_with("rear", "get_joints")
        self.assertEqual(len(self.log.actions(self.job["id"])), 2)
        self.assertEqual(self.session.last_action_id, latest["action_id"])
        self.assertEqual(self.job["last_action_id"], latest["action_id"])
        self.assertEqual(self.job["last_dispatch"]["action_id"], latest["action_id"])
        self.assertIn("part", self.job["evidence"])

    def test_changed_target_and_wrong_device_cannot_reuse_receipt(self):
        self.invoke("set_gripper_width", arm="rear", width_m=.01)
        with observation_only(self.session):
            for arm, width in (("rear", .02), ("left", .01)):
                with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "cannot reuse"):
                    self.invoke("set_gripper_width", arm=arm, width_m=width)
        self.assertEqual(self.backend.call.call_count, 1)

    def test_nested_scopes_restore_after_exception_and_block_even_stop(self):
        with self.assertRaisesRegex(NotDispatched, "observation_only"):
            with observation_only(self.session):
                with observation_only(self.session):
                    with self.assertRaises(NotDispatched):
                        self.invoke("enable_arm", arm="left")
                self.invoke("stop_motion")
        self.assertFalse(self.log.motion_lock(self.cell.id))
        self.assertFalse(self.log.actions(self.job["id"]))
        self.backend.call.assert_not_called()
        self.invoke("enable_arm", arm="left")
        self.backend.call.assert_called_once_with("left", "enable_arm")

    def test_unsent_and_absent_paths_stay_unreserved_even_after_stale_lookup(self):
        self.backend.call.return_value = dict(state="NOT_SENT")
        with self.assertRaises(NotDispatched):
            self.invoke("enable_arm", arm="left")
        before = self.log.actions(self.job["id"])
        with observation_only(self.session), patch.object(self.log, "has_receipt", return_value=True):
            for path in ("v0/0", "v0/1"):
                with self.assertRaisesRegex(NotDispatched, "observation_only"):
                    self.invoke("enable_arm", path, arm="left")
        self.assertEqual(self.log.actions(self.job["id"]), before)
        self.assertEqual(self.backend.call.call_count, 1)

    def test_inflight_is_not_replayed_or_refreshed(self):
        intent = dict(device="rear", operation="enable_arm", calibration=self.cell.revision, args={})
        pending = self.log.submit(self.cell.id, self.job["id"], "v0/0", intent,
                                  lambda: dict(state="IN_FLIGHT"))
        with observation_only(self.session), patch("harness.execution.refresh") as refresh:
            with self.assertRaises(Unresolved) as error:
                self.invoke("enable_arm", arm="rear")
        self.assertEqual(error.exception.receipt, pending)
        refresh.assert_not_called()
        self.backend.call.assert_not_called()

    def test_nonrepeatable_effects_blocked_before_handlers_including_nested_skill(self):
        self.session.create_skill(name="plugin", effect="external", steps=[dict(tool="package_call")])
        names = ("package_call", "publish_tool", "save_artifact", "probe_contact", "remember")
        handler = Mock()
        with observation_only(self.session), patch.dict(self.session.catalog.handlers, dict.fromkeys(names, handler)):
            for name in (*names, "plugin"):
                with self.subTest(name=name), self.assertRaisesRegex(NotDispatched, "observation_only"):
                    self.invoke(name)
        handler.assert_not_called()

    def test_optional_frame_saving_is_disabled_during_review(self):
        capture = Mock(return_value={})
        with observation_only(self.session), patch.dict(self.session.catalog.handlers, capture_keyframe=capture):
            self.invoke("capture_keyframe")
        self.assertEqual(capture.call_args.kwargs, {"save": False})

    def test_only_exact_gap_free_child_may_resume_composite(self):
        self.session.create_skill(name="check_then_act", effect="test",
            steps=[dict(tool="get_joints", args=dict(arm="left")),
                   dict(tool="enable_arm", args=dict(arm="left"))])
        target = dict(path="v0/0.1", tool="get_joints")
        with observation_only(self.session, until=target):
            self.backend.call.return_value = dict(gaps=["no_feedback"])
            self.assertEqual(self.invoke("check_then_act")["gaps"], ["no_feedback"])
            self.assertTrue(self.session.observation_only)
            self.backend.call.return_value = dict(state="COMPLETED")
            with self.assertRaises(NotDispatched):
                self.invoke("check_then_act", "v0/1")
            self.invoke("get_end_pose", target["path"], arm="left")
            self.assertTrue(self.session.observation_only)
            self.invoke("check_then_act")
        action, = self.log.actions(self.job["id"])
        self.assertEqual(action["path"], "v0/0.2")

    def test_receipt_or_nested_scope_cannot_end_outer_review(self):
        target = dict(path="v0/0.1", tool="enable_arm")
        self.invoke("enable_arm", target["path"], arm="left")
        with observation_only(self.session, until=target):
            self.invoke("enable_arm", target["path"], arm="left")
            with observation_only(self.session, until=dict(path="v0/0.2", tool="get_joints")):
                self.invoke("get_joints", "v0/0.2", arm="left")
                self.assertTrue(self.session.observation_only)
            with self.assertRaises(NotDispatched):
                self.invoke("enable_arm", "v0/0.3", arm="left")

    def test_composite_advances_after_completed_child_and_fresh_observation(self):
        self.session.create_skill(name="grasp_and_verify", effect="verify",
            steps=[dict(tool="set_gripper_width", args=dict(arm="rear", width_m=.01)),
                   dict(tool="get_joints", args=dict(arm="rear"))])
        self.session.create_skill(name="continue_assembly", effect="test",
            steps=[dict(tool="grasp_and_verify"), dict(tool="enable_arm", args=dict(arm="left"))])
        self.invoke("set_gripper_width", "v0/0.1.1", arm="rear", width_m=.01)
        self.backend.call.reset_mock()
        self.backend.call.side_effect = [dict(q_rad=[0.] * 6), dict(state="COMPLETED")]
        with observation_only(self.session, until=dict(path="v0/0.1", tool="grasp_and_verify")):
            self.invoke("continue_assembly")
        ops = [call.args[1] for call in self.backend.call.call_args_list]
        self.assertEqual(ops, ["get_joints", "enable_arm"])

    def test_only_latest_permitted_keyframes_are_retained_without_depth(self):
        pixels = np.zeros((4, 5, 3), dtype=np.uint8)
        frame = dict(rgb=pixels, depth=np.zeros((4, 5)), camera="fixed")
        capture = Mock()
        with observation_only(self.session), patch.dict(self.session.catalog.handlers, capture_keyframe=capture):
            for key in ("a", "b", "c"):
                capture.return_value = dict(frame, frame_id=key)
                self.invoke("capture_keyframe")
            self.job["task"]["constraints"] = dict(allow_image_upload=False)
            capture.return_value = dict(frame, frame_id="private")
            self.invoke("capture_keyframe")
        pixels.fill(255)
        frames = self.session.recovery_frames[self.job["id"]]
        self.assertEqual(list(frames), ["b", "c"])
        self.assertNotIn("depth", frames["b"])
        self.assertFalse(frames["b"]["rgb"].any())
