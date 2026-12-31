"""Offline RGB-D stream reset tests. No camera SDK or device is opened."""
import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from examples.pick_place_offline import Bench
from harness import Journal, ToolSession, Workcell, build_catalog, read_cell
from harness.perception.active_view import _fresh_projection, fresh
from harness.adapters.hardware import _Camera
from harness.grasp.grasp_recovery import advancing_exposures
from tests.adapters.test_piper_closed_loop import PiperBench


class CameraRestartTests(TestCase):
    def setUp(self):
        self.old = dict(camera="left_wrist", frame_id="original",
                        color_device_frame_id=88513, depth_device_frame_id=88515,
                        color_device_time_s=13728.719101, depth_device_time_s=13728.719101)
        self.new = dict(camera="left_wrist", frame_id="new", camera_stream_id="second",
                        color_device_frame_id=4920, depth_device_frame_id=4922,
                        color_device_time_s=15523.515066, depth_device_time_s=15523.515065)

    def test_camera_id_is_per_open_not_per_frame(self):
        class SyntheticCamera(_Camera):
            def _capture(self):
                return None, None, {}

        first = SyntheticCamera({"id": "fixed"}, {})
        second = SyntheticCamera({"id": "fixed"}, {})
        marker = first.call("capture")["camera_stream_id"]
        self.assertTrue(marker)
        self.assertEqual(marker, first.call("capture")["camera_stream_id"])
        self.assertNotEqual(marker, second.call("capture")["camera_stream_id"])

    def test_counter_reset_is_only_for_reprojecting_the_instance(self):
        for source in (self.old, dict(self.old, camera_stream_id="first")):
            self.assertTrue(_fresh_projection(source, self.new))
            self.assertFalse(fresh(source, self.new))
            self.assertFalse(advancing_exposures(source, self.new))
        self.assertFalse(_fresh_projection(dict(self.old, camera_stream_id="second"), self.new))

    def test_duplicate_ambiguous_or_stale_exposure_cannot_bridge_streams(self):
        for change in (dict(frame_id="original"), dict(camera_stream_id=None),
                       dict(color_device_frame_id=88513), dict(depth_device_frame_id=88516),
                       dict(depth_device_frame_id=None), dict(color_device_frame_id=-1),
                       dict(depth_device_time_s=None), dict(color_device_time_s=float("nan")),
                       dict(depth_device_time_s=self.old["depth_device_time_s"]),
                       dict(color_device_time_s=13720.)):
            with self.subTest(change=change):
                self.assertFalse(_fresh_projection(self.old, dict(self.new, **change)))

    @patch.dict(os.environ, HARNESS_SAVE_SAM3="0")
    def test_persisted_piper_candidate_rechecks_after_restart_with_no_new_write(self):
        class RestartBench(PiperBench):
            def _frame(self):
                frame = super()._frame()
                # The check after the trial closure repeats the previous exposure.
                # Reopening the camera starts a new pair of low frame counters.
                if self.frames <= 4:
                    stream, index = "first", 88510 + min(self.frames, 3)
                else:
                    stream, index = "second", 4915 + self.frames
                frame.update(camera_stream_id=stream, color_device_frame_id=index,
                             depth_device_frame_id=index + 2, color_device_time_s=100 + self.frames,
                             depth_device_time_s=100 + self.frames)
                return frame

        def predict(op, frame, target=None, threshold=None):
            return [frame["rgb"][:, :, 0] == 255], [.95]

        bench = RestartBench()
        with TemporaryDirectory() as root, closing(Journal(":memory:")) as log, \
                Workcell(*read_cell("piper"), backend=bench) as cell:
            bench.attach(cell)

            def session():
                return ToolSession(cell, journal=log, library=Path(root) / "library",
                                   catalog=build_catalog(vision_predict=predict))

            ref = "$selected.instance_ref"
            args = dict(arm="left", camera="fixed", target=ref)
            task = dict(goal="Check a simulated grasp candidate", budget=dict(calls=80), steps=[
                {"tool": "capture_keyframe", "as": "photo",
                 "args": dict(arm="left", camera="fixed", save=False)},
                {"tool": "segment", "as": "selected",
                 "args": dict(frame="$photo", target="red block", box_xyxy=[0, 0, 640, 480])},
                dict(tool="probe_grasp", args=dict(args, tolerance_m=.003, grasp_offset_m=[0., 0., .025])),
                dict(tool="check_holding", args=args)],
                verification=dict(id="grasp_candidate", arm="left", target=ref))
            result = session().run_task(task)
            self.assertIn("instance_relocalization_required", result.reason)
            job = log.load(result.job_id)
            state = job["grasp_baselines"]["left"]
            self.assertEqual(state["recheck"], "pending")
            token = state["target"]["instance_id"]
            row = job["visual_instances"][token]
            self.assertEqual(row.pop("camera_stream_id"), "first")
            self.assertEqual(row["arm"], "left")
            log.save(job)
            resumed = session().resume(result.job_id)
            self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
            final = log.load(result.job_id)
            checked = final["facts"]["check_holding"]
            self.assertTrue(checked["candidate"])
            self.assertIsNone(checked["held"])
            self.assertEqual(checked["target"], state["target"])
            self.assertEqual(checked["measurement"]["camera_stream_id"], "second")
            self.assertEqual(bench.frames, 6)
            self.assertEqual([op for op, _ in bench.writes], ["set_gripper_width"])

    @patch.dict(os.environ, HARNESS_SAVE_SAM3="0")
    def test_legacy_footprint_reprojects_once_then_requires_advancing_frames(self):
        bench = Bench()
        capture = bench.call
        old, new = self.old, self.new
        samples = iter([old, new, dict(new, frame_id="repeat"),
                        dict(new, frame_id="next", color_device_frame_id=4930, depth_device_frame_id=4932,
                             color_device_time_s=15523.9, depth_device_time_s=15523.9)])

        def backend(device, operation, **args):
            result = capture(device, operation, **args)
            if operation == "capture":
                result.update(next(samples))
            return result

        seen = []

        def predict(op, frame, target=None, threshold=None):
            seen.append(frame["frame_id"])
            return [frame["rgb"][:, :, 0] == 255], [.95]

        bench.call = backend
        with TemporaryDirectory() as root, closing(Journal(":memory:")) as log, \
                Workcell(*read_cell("sim"), backend=bench) as cell:
            session = ToolSession(cell, journal=log, library=Path(root) / "library",
                                  catalog=build_catalog(vision_predict=predict))
            frame = session.call_tool("capture", camera="fixed")
            target = session.call_tool("segment", frame=frame, target="red block",
                                       box_xyxy=[90, 30, 105, 44])["instance_ref"]
            row = session._direct_instances[target["instance_id"]]
            row.pop("camera_stream_id", None)  # Old persisted instance schema.
            args = dict(camera="fixed", target=target, arm="left")
            result = session.call_tool("find_object", **args)
            self.assertEqual(result["gaps"], [])
            self.assertEqual(result["source_frame_id"], "original")
            self.assertEqual(result["camera_stream_id"], "second")
            repeated = session.call_tool("find_object", **args)
            self.assertIn("instance_relocalization_required", repeated["gaps"])
            following = session.call_tool("find_object", **args)
            self.assertEqual(following["gaps"], [])
            self.assertEqual(following["target"], target)
            self.assertEqual(seen, ["original", "new", "next"])
            self.assertFalse(bench.writes)
