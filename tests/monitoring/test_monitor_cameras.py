"""Synthetic SDK streams only. These tests never connect to the workcell."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from harness import Journal, ToolSession, Workcell, read_cell
from harness.adapters.hardware import Hardware
from harness.adapters.synthetic import sample
from harness.monitoring.monitor_cameras import CameraMonitor
from harness.planner.planning import ModelPlanner


class CameraMonitorTests(unittest.TestCase):
    def setUp(self):
        config, cal = read_cell("piper")
        self.cameras = {}
        self.arm_factory = Mock()

        def open_camera(device, calibration):
            driver = Mock()
            driver.monitor_rgb.return_value = np.full((32, 48, 3), [216, 22, 12], dtype=np.uint8)
            driver.call.side_effect = lambda *a, **kw: sample("normal")
            self.cameras[device["id"]] = driver
            return driver

        self.factory = Mock(side_effect=open_camera)
        self.hw = Hardware(config, cal, factories={"realsense": self.factory,
                            "orbbec": self.factory, "piper": self.arm_factory})
        self.addCleanup(self.hw.close)
        self.cell = Workcell(config, cal, backend=self.hw)
        self.feeds = CameraMonitor(self.cell, fps=15)
        self.addCleanup(self.feeds.close)

    def wait(self, condition):
        until = time.monotonic() + 3
        while not condition():
            if time.monotonic() > until:
                self.fail(str(self.feeds.status()))
            time.sleep(.01)

    def test_monitor_stays_out_of_task_history_and_model_even_with_image_permission(self):
        self.feeds.start().start()
        self.wait(lambda: all(row["state"] == "live" for row in self.feeds.status()))
        self.assertEqual(set(self.cameras), {"fixed", "left_wrist", "rear_wrist"})
        for camera in self.cameras.values():
            camera.call.assert_not_called()
        with Image.open(BytesIO(self.feeds.jpeg("fixed"))) as im:
            self.assertEqual(im.size, (48, 32))
            self.assertGreater(im.getpixel((0, 0))[0], 200)
        with self.assertRaises(KeyError):
            self.feeds.jpeg("left")
        self.arm_factory.assert_not_called()

        model = Mock(side_effect=[
            {"probes": [], "steps": [{"tool": "capture", "args": {"camera": "fixed"}, "as": "task_frame"},
                       {"tool": "replan"}], "outline": ["Use capture to obtain a fixed camera image"], "estimated_rounds": 2},
            {"probes": [], "verification": {"id": "measured", "value": "$task_frame"}},
        ])
        db = Journal(":memory:")
        self.addCleanup(db.close)
        session = ToolSession(self.cell, journal=db, planner=ModelPlanner(model))
        task = dict(goal="Capture an image", constraints={"allow_image_upload": True}, budget={"captures": 1})
        result = session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.factory.call_count, 3)
        self.assertEqual(db.load(result.job_id)["captures"], 1)
        self.assertEqual(set(result.facts), {"task_frame"})
        self.assertEqual(result.facts["task_frame"]["camera"], "fixed")
        self.assertNotIn("rgb", result.facts["task_frame"])
        self.cameras["fixed"].call.assert_called_once_with("capture")
        self.assertEqual(model.call_count, 2)
        for call in model.call_args_list:
            self.assertNotIn("images", call.args[1]["history"])
        self.assertFalse(session.pending_images)

        self.feeds.close()
        self.assertIsNone(self.feeds.jpeg("fixed"))
        self.hw.close()
        for driver in self.cameras.values():
            driver.close.assert_called_once()

    def test_only_explicitly_inspected_task_frame_can_reach_the_model(self):
        self.feeds.start()
        self.wait(lambda: all(row["state"] == "live" for row in self.feeds.status()))
        model = Mock(side_effect=[
            {"probes": [], "steps": [{"tool": "capture", "args": {"camera": "fixed"}, "as": "frame"},
                       {"tool": "inspect_image", "args": {"image": "$frame"}, "as": "photo"}],
             "outline": ["Use capture to obtain an image", "Use inspect_image to check the part"], "estimated_rounds": 2},
            {"probes": [], "assessment": {"success": True, "checks": [
                {"criterion": 0, "satisfied": True, "evidence": ["$photo"], "reason": "The part is visible"}]}},
        ])
        db = Journal(":memory:")
        self.addCleanup(db.close)
        session = ToolSession(self.cell, journal=db, planner=ModelPlanner(model))
        result = session.run_task(dict(goal="Check whether the part is visible", constraints={"allow_image_upload": True}))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        images = model.call_args.args[1]["history"]["images"]
        self.assertEqual(len(images), 1)
        np.testing.assert_array_equal(images[0]["rgb"], sample("normal")["rgb"])

    def test_preview_cannot_interleave_buffer_discard_and_capture_or_open_twice(self):
        started, release = Event(), Event()
        self.hw.monitor_rgb("fixed")
        camera = self.cameras["fixed"]

        def capture(operation, discard_buffer):
            started.set()
            release.wait(2)
            return dict(rgb=1)
        camera.call.side_effect = capture
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = executor.submit(self.hw.call, "fixed", "capture", discard_buffer=True)
            self.assertTrue(started.wait(2))
            try:
                self.assertIsNone(self.hw.monitor_rgb("fixed"))
                self.assertIsNotNone(self.hw.monitor_rgb("left_wrist"))
            finally:
                release.set()
            self.assertEqual(task.result(1), {"rgb": 1})
        camera.monitor_rgb.assert_called_once()
        self.assertEqual(self.factory.call_count, 2)

    def test_disconnection_or_stale_camera_does_not_affect_other_feeds(self):
        self.hw.monitor_rgb("left_wrist")
        self.cameras["left_wrist"].monitor_rgb.side_effect = OSError("unplugged")
        self.feeds.start()
        self.wait(lambda: [x["state"] for x in self.feeds.status()] == ["live", "error", "live"])
        self.assertIsNone(self.feeds.jpeg("left_wrist"))
        self.assertIsNotNone(self.feeds.jpeg("rear_wrist"))
        self.cameras["fixed"].monitor_rgb.return_value = None
        self.feeds._stale = .25
        self.wait(lambda: self.feeds.status()[0]["state"] == "stale")
        self.assertIsNone(self.feeds.jpeg("fixed"))

    def test_shutdown_hands_late_camera_back_to_hardware_only_once(self):
        started, release = Event(), Event()
        self.hw.monitor_rgb("left_wrist")
        driver = self.cameras["left_wrist"]

        def blocked():
            started.set()
            release.wait(4)
        driver.monitor_rgb.side_effect = blocked
        self.feeds.start()
        self.assertTrue(started.wait(2))
        try:
            self.feeds.close()
            self.hw.close()
            driver.close.assert_not_called()
        finally:
            release.set()
        self.wait(lambda: driver.close.called)
        driver.close.assert_called_once()
        self.assertTrue(all(f["state"] == "closed" for f in self.feeds.status()))

    def test_synthetic_and_replay_cursors_are_never_consumed(self):
        for platform in ("sim", "replay"):
            with Workcell(*read_cell(platform)) as cell:
                before = cell.backend.snapshot()
                m = CameraMonitor(cell).start()
                self.assertTrue(all(row["state"] == "unsupported" for row in m.status()))
                m.close()
                self.assertEqual(cell.backend.snapshot(), before)

    def test_feedback_peeks_independent_caches_and_never_opens_an_arm(self):
        self.assertEqual(self.hw.monitor_feedback("left"), {})
        self.arm_factory.assert_not_called()
        arm = self.arm_factory.return_value
        self.hw.call("left", "get_joints")
        arm.call.side_effect = [{"sdk_timestamp": 1}, LookupError("not ready"), {"width_m": .03}]
        self.assertEqual(self.hw.monitor_feedback("left"),
            {"get_end_pose": {"sdk_timestamp": 1}, "get_gripper_feedback": {"width_m": .03}})
        self.arm_factory.assert_called_once()

    def test_driver_preview_reads_only_rgb_and_keeps_source_owned_by_sdk(self):
        rs, ob = Mock(), Mock()
        cfg, cal = read_cell("piper")
        hw = Hardware(cfg, cal)
        self.addCleanup(hw.close)
        data = np.array([[[15, 25, 35]]], dtype=np.uint8)
        rs_frames = rs.pipeline.return_value.poll_for_frames.return_value
        rs_frames.get_color_frame.return_value.get_data.return_value = data
        ob_frames = ob.Pipeline.return_value.wait_for_frames.return_value
        color = ob_frames.get_color_frame.return_value
        color.get_data.return_value = data
        color.get_width.return_value = color.get_height.return_value = 1
        with patch.dict("sys.modules", pyrealsense2=rs, pyorbbecsdk=ob):
            fixed = hw.monitor_rgb("fixed")
            wrist = hw.monitor_rgb("left_wrist")
        data[:] = 0
        self.assertEqual(fixed.tolist(), [[[15, 25, 35]]])
        self.assertEqual(fixed.tolist(), wrist.tolist())
        rs.align.return_value.process.assert_not_called()
        ob.AlignFilter.return_value.process.assert_not_called()
        rs_frames.get_depth_frame.assert_not_called()
        ob_frames.get_depth_frame.assert_not_called()
