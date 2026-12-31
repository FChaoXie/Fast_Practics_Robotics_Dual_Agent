"""Offline contract tests. No endpoint, accelerator, checkpoint or device is used."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import cv2
import numpy as np

from harness import Journal, ToolSession, Workcell, build_catalog, read_cell
from harness.perception.models.learned_vision import register, Sam3, LingBotDepth, _binary_masks, _intrinsics, _single_frame_tokens


class Sam3Masks(TestCase):
    def test_normalizes_integer_masks_including_empty_batches(self):
        pred = np.array([[[1, 0, 0], [0, 0, 1]]], dtype=np.int64)
        for masks in (pred, pred[:, None], pred.astype(bool)):
            result = _binary_masks(masks, 1, 2, 3)
            self.assertEqual(result.dtype, np.dtype(bool))
            np.testing.assert_array_equal(result, pred)
        self.assertEqual(_binary_masks(pred[:0], 0, 2, 3).shape, (0, 2, 3))
        self.assertEqual(_binary_masks(np.empty((0, 288, 288)), 0, 2, 3).shape, (0, 2, 3))

    def test_rejects_labels_probabilities_and_incorrect_grid(self):
        pred = np.ones((1, 2, 3), dtype=np.int64)
        for masks in (pred * 2, pred * .4, pred[0], pred.swapaxes(1, 2), pred[:0]):
            with self.assertRaises(ValueError):
                _binary_masks(masks, 1, 2, 3)


class ModelTools(TestCase):
    def setUp(self):
        db = Journal(":memory:")
        self.addCleanup(db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.catalog = build_catalog()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        save = patch.dict(os.environ, HARNESS_SAVE_SAM3="1")
        save.start()
        self.addCleanup(save.stop)
        self.s = ToolSession(self.cell, journal=db, catalog=self.catalog, library=self.root / "library")
        self.frame = self.s.call_tool("capture")
        red = self.frame["rgb"][:, :, 0] == 218
        blue = self.frame["rgb"][:, :, 2] == 227
        self.segment = Mock(return_value=([red, blue], [.93, .86]))
        self.refine = Mock(return_value=np.full(red.shape, .43))
        register(self.catalog, segmenter=self.segment, refiner=self.refine)

    def review(self):
        events = self.s.log.events(self.s.active_job_id)
        event, = [e for e in events if e["kind"] == "sam3_review"]
        folder = Path(event["directory"])
        self.assertEqual(folder.parent, self.root / "sam3" / self.s.active_job_id)
        return folder, json.loads((folder / "metadata.json").read_text(encoding="utf-8"))

    def test_review_full_masks_and_transparent_crops_are_pixel_exact(self):
        rgb = self.frame["rgb"].copy()
        self.segment.return_value[0][0][3, 3] = False
        target = "../RAM module<script>1</script>"
        result = self.s.call_tool("segment", frame=self.frame, target=target, threshold=.65)
        folder, meta = self.review()
        self.assertEqual(meta["target"], target)
        self.assertEqual(meta["threshold"], .65)
        self.assertEqual(meta["objects"], result["objects"])
        self.assertFalse(meta["cached"])
        self.assertEqual(meta["frame_id"], self.frame["frame_id"])
        self.assertNotIn("directory", result)
        self.assertFalse(self.s.pending_images)
        page = (folder.parent / "index.html").read_text(encoding="utf-8")
        self.assertIn('<html lang="en">', page)
        self.assertIn("SAM3 segmentation review", page)
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("cutout_001.png", page)
        np.testing.assert_array_equal(self.frame["rgb"], rgb)
        np.testing.assert_array_equal(cv2.imread(str(folder / "original.png")), rgb[:, :, ::-1])
        self.assertTrue((folder / "overlay.png").is_file())
        for obj, mask in zip(result["objects"], result["masks"]):
            i = obj["index"]
            saved = cv2.imread(str(folder / f"mask_{i:03d}.png"), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(saved, mask * 255)
            cutout = cv2.imread(str(folder / f"cutout_{i:03d}.png"), cv2.IMREAD_UNCHANGED)
            x, y, w, h = obj["bbox_px"]
            part = mask[y:y+h, x:x+w]
            np.testing.assert_array_equal(cutout[:, :, 3], part * 255)
            np.testing.assert_array_equal(cutout[part, :3], rgb[y:y+h, x:x+w, ::-1][part])
            self.assertFalse(cutout[~part].any())
        self.s.call_tool("locate", frame=self.frame, target=target, threshold=.65)
        other, cached = self.review()
        self.assertNotEqual(folder, other)
        self.assertTrue(cached["cached"])
        self.assertEqual(cached["path"], "direct.1")
        self.assertEqual(self.segment.call_count, 1)

    def test_review_empty_predictions_and_contrast(self):
        self.segment.return_value = [], []
        self.s.call_tool("segment", frame=self.frame, target="missing part")
        folder, meta = self.review()
        self.assertEqual(meta["gaps"], ["target_not_found"])
        self.assertEqual(set(p.name for p in folder.iterdir()), {"original.png", "metadata.json", "contrast.png"})
        np.testing.assert_array_equal(cv2.imread(str(folder / "contrast.png")),
                                      self.segment.call_args.args[0]["rgb"][:, :, ::-1])
        self.assertIn("No detections", (folder.parent / "index.html").read_text(encoding="utf-8"))

    def test_review_can_be_disabled_and_failed_writes_leave_predictions_intact(self):
        with patch.dict(os.environ, HARNESS_SAVE_SAM3="0"):
            self.s.call_tool("segment", frame=self.frame, target="part")
        self.assertFalse((self.root / "sam3").exists())
        with patch("harness.segmentation_review.cv2.imwrite", return_value=False):
            result = self.s.call_tool("segment", frame=self.frame, target="part")
        self.assertFalse(result["gaps"])
        self.assertEqual(len(result["masks"]), 2)
        self.assertFalse(list((self.root / "sam3" / self.s.active_job_id).iterdir()))
        self.assertIn("sam3_review_error", [e["kind"] for e in self.s.log.events(self.s.active_job_id)])

    def test_instances_and_fused_depth_reuse_one_snapshot(self):
        call = self.s.call_tool
        separate = call("segment", frame=self.frame, target="part")
        separate["masks"][0][:] = False
        call("depth", frame=self.frame)["depth"][:] = 0
        before = self.frame["depth"].copy()
        located = call("locate", frame=self.frame, target="part")
        self.assertEqual(self.segment.call_count, 1)
        self.assertEqual(self.refine.call_count, 1)
        self.assertEqual(located["frame_id"], self.frame["frame_id"])
        self.assertEqual(located["scores"], [.93, .86])
        self.assertFalse(located["gaps"])
        self.assertEqual(located["objects"][0]["pixels"], 48)
        self.assertTrue(located["masks"][0][2, 2])
        self.assertAlmostEqual(located["objects"][0]["median_m"], .43)
        self.assertAlmostEqual(located["objects"][1]["point_camera_m"][2], .43)
        self.assertAlmostEqual(located["objects"][1]["point_world_m"][2], .43)
        np.testing.assert_array_equal(self.frame["depth"], before)
        for args in ({"target": "another"}, {"target": "another", "threshold": .8}):
            call("locate", frame=self.frame, **args)
        self.assertEqual(self.segment.call_count, 3)
        self.assertEqual(self.refine.call_count, 1)
        call("locate", frame=dict(self.frame), target="another", threshold=.8)
        self.assertEqual(self.segment.call_count, 4)
        self.assertEqual(self.refine.call_count, 2)

    def test_bad_predictions_retain_valid_raw_depth(self):
        prediction = np.full_like(self.frame["depth"], np.inf)
        prediction[4, 4] = np.nan
        prediction[5, 5] = -1
        self.refine.return_value = prediction
        result = self.s.call_tool("depth", frame=self.frame)
        np.testing.assert_array_equal(result["depth"], self.frame["depth"])
        self.segment.assert_not_called()

    def test_selected_object_shares_matching_refined_and_measured_depth(self):
        self.segment.return_value = [self.segment.return_value[0][0]], [.93]
        result = self.s.call_tool("locate", frame=self.frame, target="part")
        self.assertEqual(result["selection_status"], "selected")
        self.assertIs(result["selected_mask"], result["masks"][0])
        self.assertIs(result["selected_object"], result["objects"][0])
        self.assertAlmostEqual(result["selected_object"]["median_m"], .43)
        self.assertAlmostEqual(result["selected_object"]["sensor_measurement"]["median_m"], .4)

    def test_empty_masks_are_observation_gaps(self):
        self.segment.return_value = [], []
        result = self.s.call_tool("segment", frame=self.frame, target="empty")
        self.assertEqual(result["gaps"], ["target_not_found"])
        self.assertEqual(result["objects"], [])
        self.refine.assert_not_called()

    def test_model_error_retriable_on_same_frame(self):
        self.segment.side_effect = [OSError("temporary"), ([], []), ([], [])]
        with self.assertRaises(OSError):
            self.s.call_tool("segment", frame=self.frame, target="target")
        self.assertEqual(self.s.call_tool("segment", frame=self.frame, target="target")["objects"], [])

    def test_contrast_retries_without_relabel_or_threshold_change(self):
        self.segment.side_effect = [([], []), self.segment.return_value]
        rgb = self.frame["rgb"].copy()
        result = self.s.call_tool("segment", frame=self.frame, target="part", threshold=.7)
        self.assertEqual(result["segment_method"], "contrast")
        self.assertEqual(result["gaps"], [])
        self.assertEqual(self.segment.call_args.args[1:], ("part", .7))
        self.assertFalse(np.array_equal(self.segment.call_args.args[0]["rgb"], rgb))
        np.testing.assert_array_equal(self.frame["rgb"], rgb)

    def test_degraded_depth_fills_only_isolated_holes_and_is_not_cached(self):
        self.frame["depth"][3, 3] = 0
        self.frame["depth"][5, 5:7] = 0
        self.frame["depth"][3, 8] = 0
        self.frame["depth"][3, 9] = .42
        self.refine.side_effect = [OSError("offline"), self.refine.return_value]
        first = self.s.call_tool("locate", frame=self.frame, target="part")
        self.assertIn("depth_incomplete:OSError", first["gaps"])
        self.assertEqual(first["depth_method"], "local_holes")
        self.assertEqual(first["filled_pixels"], 1)
        self.assertAlmostEqual(first["depth"][3, 3], .4)
        self.assertEqual(first["depth"][3, 8], 0)
        self.assertEqual(first["objects"][0]["raw_pixels"], 44)
        self.assertEqual(first["objects"][0]["filled_pixels"], 1)
        self.assertEqual(self.frame["depth"][3, 3], 0)
        second = self.s.call_tool("locate", frame=self.frame, target="part")
        self.assertFalse(second["gaps"])
        self.assertEqual(second["depth_method"], "lingbot_depth")
        self.assertEqual(self.segment.call_count, 1)

    def test_independent_depth_still_available_when_segmenter_is_offline(self):
        self.segment.side_effect = FileNotFoundError("missing")
        result = self.s.call_tool("locate", frame=self.frame, target="part")
        self.assertEqual(result["gaps"], ["segment_incomplete:FileNotFoundError"])
        self.assertEqual(result["objects"], [])
        self.assertEqual(result["depth"].shape, self.frame["depth"].shape)

    def test_rectified_ray_projection_does_not_ignore_distortion(self):
        regular = self.s.call_tool("locate", frame=self.frame, target="part")
        with patch("harness.learned_vision.vision.point_cloud", side_effect=ValueError):
            projected = self.s.call_tool("locate", frame=self.frame, target="part")
            self.assertEqual(projected["objects"][0]["projection_method"], "ray_projection")
            for key in ("point_camera_m", "point_world_m"):
                np.testing.assert_allclose(projected["objects"][0][key], regular["objects"][0][key])
            with self.assertRaises(ValueError):
                self.s.call_tool("locate", frame=dict(self.frame, D=[.1, 0, 0, 0]), target="part")

    def test_invalid_inputs_and_predictors_do_not_produce_targets(self):
        self.segment.return_value = ([np.ones((1, 1), dtype=bool)], [.99])
        with self.assertRaises(ValueError):
            self.s.call_tool("segment", frame=self.frame, target="part")
        with self.assertRaises(ValueError):
            self.s.call_tool("depth", frame=dict(self.frame, depth=self.frame["depth"].astype(np.uint16)))
        self.refine.assert_not_called()
        self.refine.return_value = np.zeros((1, 1))
        self.assertIn("depth_incomplete:ValueError", self.s.call_tool("depth", frame=self.frame)["gaps"])

    def test_model_cannot_replace_a_missing_depth_sensor(self):
        result = self.s.call_tool("locate", frame=dict(self.frame, depth=None), target="part")
        self.assertIn("missing_sensor_depth", result["gaps"])
        self.assertEqual(result["objects"][0]["sensor_measurement"]["valid_pixels"], 0)
        self.assertEqual(result["objects"][0]["filled_pixels"], 48)

    def test_dense_attention_only_unwraps_a_single_frame(self):
        tokens = object()
        self.assertEqual(_single_frame_tokens(None, ([tokens],)), (tokens,))
        self.assertIsNone(_single_frame_tokens(None, (tokens,)))
        with self.assertRaises(ValueError):
            _single_frame_tokens(None, ([tokens, tokens],))

    def test_task_can_use_masks_for_downstream_measurements(self):
        task = dict(goal="Get the refined depth of the first segmented region",
                    steps=[{"tool": "capture", "as": "photo"},
                           {"tool": "locate", "as": "p", "args": {"frame": "$photo", "target": "part"}},
                           {"tool": "depth_stats", "args": {"mask": "$p.masks.0", "depth": "$p.depth"}}],
                    verification={"id": "equals", "value": "$depth_stats.pixels", "target": 48})
        result = self.s.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.actions, ())

    def test_camera_intrinsics_remain_unchanged(self):
        calibration = np.array(self.frame["K"])
        np.testing.assert_allclose(_intrinsics(self.frame), [[20 / 24, 0, .5], [0, 20 / 12, .5], [0, 0, 1]])
        np.testing.assert_array_equal(self.frame["K"], calibration)
        self.assertIsNone(_intrinsics({"K": None}))

    @skipUnless(find_spec("torch") and find_spec("PIL"), "optional PyTorch environment")
    def test_production_tensor_adapters_with_injected_predictors(self):
        import torch
        model = Mock(device=torch.device("cpu"))
        model.infer.return_value = {"depth": torch.ones((1, 12, 24))}
        depth = LingBotDepth()
        depth.model = model
        self.assertEqual(depth(self.frame).shape, (12, 24))
        args, kwargs = model.infer.call_args
        self.assertEqual(args[0].shape, (1, 3, 12, 24))
        self.assertEqual(kwargs["depth_in"].shape, (1, 12, 24))
        np.testing.assert_allclose(kwargs["intrinsics"].numpy()[0], _intrinsics(self.frame))
        self.assertAlmostEqual(float(args[0][0, 0, 2, 2]), 218 / 255)
        self.assertFalse(kwargs["use_fp16"])
        processor = Mock()
        processor.return_value.to.return_value = {"pixel_values": args[0]}
        processor.post_process_instance_segmentation.return_value = [
            {"masks": torch.ones((1, 12, 24), dtype=torch.bool), "scores": torch.tensor([.75])}]
        sam = Sam3()
        sam.components = processor, model
        masks, scores = sam(self.frame, "part", .35)
        self.assertEqual(scores, [.75])
        self.assertEqual(masks.shape, (1, 12, 24))
        processor.post_process_instance_segmentation.assert_called_once_with(
            model.return_value, threshold=.35, target_sizes=[(12, 24)])
