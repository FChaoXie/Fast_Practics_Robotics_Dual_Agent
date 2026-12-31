import json
import unittest
from pathlib import Path

import numpy as np

from harness import vision


RED = {"lower": [160, 0, 0], "upper": [255, 90, 90]}
BLUE = {"lower": [0, 0, 160], "upper": [90, 90, 255]}


def frame():
    rgb = np.zeros((10, 24, 3), dtype=np.uint8)
    rgb[2:8, 2:10] = [160, 0, 90]
    rgb[2:8, 14:22] = [0, 0, 255]
    depth = np.zeros((10, 24), dtype=float)
    depth[2:8, 2:10] = .40
    depth[2:8, 14:22] = .42
    return {
        "rgb": rgb, "depth": depth, "camera": "top", "frame_id": "frame-12",
        "time_s": 12.0, "clock": "sim", "sync": "single",
        "K": [[100., 0, 11.5], [0, 100., 4.5], [0, 0, 1]], "D": [],
    }


class RegionTests(unittest.TestCase):
    def test_one_frame_and_inclusive_color_range(self):
        f = frame()
        mask = vision.color_mask(f["rgb"], **RED)
        stats = vision.mask_stats(mask)
        self.assertEqual(stats["bbox_px"], [2, 2, 8, 6])
        self.assertEqual(stats["centroid_px"], [5.5, 4.5])
        result = vision.measure_region(f, **RED)
        self.assertEqual(result["frame_id"], "frame-12")
        self.assertEqual(result["pixels"], 48)
        self.assertEqual(result["median_m"], .4)
        self.assertEqual(result["spread_m"], 0.)
        self.assertEqual(result["valid_fraction"], 1.)
        np.testing.assert_allclose(result["point_camera_m"], [-.024, 0., .4])
        self.assertNotIn("point_world_m", result)
        self.assertTrue(vision.check_quality(result, 48, 1., 0.)["ok"])

    def test_roi_and_ambiguity(self):
        f = frame()
        f["rgb"][3:5, 14:16] = [255, 0, 0]
        result = vision.measure_region(f, **RED)
        self.assertEqual(result["components"], 2)
        self.assertEqual(result["gaps"], ["ambiguous_component"])
        self.assertIsNone(result["median_m"])
        self.assertFalse(vision.check_quality(result)["ok"])
        self.assertEqual(vision.measure_region(f, **RED, component=0)["median_m"], .4)
        self.assertEqual(vision.measure_region(f, **RED, component=1)["median_m"], .42)
        self.assertEqual(vision.measure_region(f, **RED, roi=[14, 3, 1, 1])["pixels"], 1)
        self.assertEqual(vision.measure_region(f, **RED, roi=[0, 0, 1, 2])["gaps"], ["target_not_found"])

    def test_depth_evidence_and_task_criteria(self):
        f = frame()
        f["depth"][2, 2:6] = [0, np.inf, -1, np.nan]
        f["depth"][3, 2:10] = .48
        m = vision.measure_region(f, **RED)
        self.assertEqual(m["valid_pixels"], 44)
        self.assertAlmostEqual(m["valid_fraction"], 44 / 48)
        self.assertAlmostEqual(m["spread_m"], .08)
        self.assertTrue(vision.check_quality(m)["ok"])
        checked = vision.check_quality(m, min_pixels=49, min_valid_fraction=.95, max_spread_m=.01)
        self.assertFalse(checked["ok"])
        self.assertCountEqual(checked["gaps"], ["min_pixels", "min_valid_fraction", "max_spread_m"])
        for depth in (None, np.zeros_like(f["depth"])):
            missing = vision.measure_region({**f, "depth": depth}, **RED)
            self.assertIsNone(missing["point_camera_m"])
            self.assertEqual(missing["centroid_px"], [5.5, 4.5])
            self.assertEqual(vision.check_quality(missing)["gaps"], ["missing_depth"])

    def test_depth_can_be_measured_without_camera_geometry(self):
        f = frame()
        del f["K"]
        result = vision.measure_region(f, **BLUE)
        self.assertEqual(result["median_m"], .42)
        self.assertIsNone(result["point_camera_m"])
        self.assertTrue(vision.check_quality(result)["ok"])


class GeometryTests(unittest.TestCase):
    def test_optical_z_round_trip_with_calibrated_distortions(self):
        data = Path(__file__).resolve().parents[2] / "configs" / "calibration_results.json"
        cameras = json.loads(data.read_text(encoding="utf-8"))["cameras"]
        for name, camera in cameras.items():
            with self.subTest(camera=name):
                point = [.04, -.03, .42]
                pixel = vision.project(point, camera["K"], camera["D"])
                recovered = vision.deproject(pixel, point[2], camera["K"], camera["D"])
                np.testing.assert_allclose(recovered, point, atol=1e-8)

    def test_cloud_retains_valid_points_and_transforms(self):
        f = frame()
        T = np.eye(4)
        T[:3, 3] = [1, 2, 3]
        f["T_world_camera"] = T.tolist()
        mask = vision.color_mask(f["rgb"], **RED)
        points = vision.point_cloud(f, mask, T)
        self.assertEqual(points.shape, (48, 3))
        np.testing.assert_allclose(points[0], [1 - .038, 2 - .010, 3.4])
        center = vision.measure_region(f, **RED)["point_world_m"]
        np.testing.assert_allclose(center, np.median(points, axis=0))
        self.assertEqual(vision.point_cloud({**f, "depth": None}).shape, (0, 3))

    def test_end_boxes_in_workpiece_frame(self):
        f = frame()
        T = np.diag([1., -1., -1., 1.])
        T[2, 3] = .5
        left = {"bounds_m": [[-.05, -.05, 0.], [-.001, .05, .2]]}
        right = {"bounds_m": [[.001, -.05, 0.], [.05, .05, .2]]}
        result = vision.measure_end_levels(f, left, right, "part", T)
        np.testing.assert_allclose(result["levels_m"], [.1, .08])
        self.assertAlmostEqual(result["delta_m"], -.02)
        self.assertEqual(result["reference"], "part")
        missing = vision.measure_end_levels(f, left, right, "part")
        self.assertIsNone(missing["delta_m"])
        self.assertIn("missing_reference_transform", missing["gaps"])
        empty = vision.measure_end_levels({**f, "depth": None}, left, right, "part", T)
        self.assertIn("first.missing_depth", empty["gaps"])
        self.assertNotIn("locked", result)

    def test_assembly_does_not_infer_missing_dimensions(self):
        f = frame()
        observed = vision.measure_assembly(f, RED, BLUE)
        np.testing.assert_allclose(observed["delta_m"], [.0492, 0, .02])
        unknown_pose = vision.measure_assembly(f, RED, BLUE, "world")
        self.assertEqual(unknown_pose["delta_px"], [12, 0])
        self.assertIsNone(unknown_pose["delta_m"])
        self.assertIn("missing_reference_transform", unknown_pose["gaps"])
        f["depth"] = None
        image_only = vision.measure_assembly(f, RED, BLUE)
        self.assertEqual(image_only["delta_px"], [12, 0])
        self.assertIsNone(image_only["delta_m"])
        self.assertIn("part.missing_depth", image_only["gaps"])

    def test_triangulation_requires_geometric_and_temporal_evidence(self):
        T = np.eye(4)
        T[0, 3] = .08
        a = {**frame(), "T_world_camera": np.eye(4)}
        b = {**frame(), "frame_id": "frame-13", "T_world_camera": T}
        pixels = [15, 5], [5, 5]
        result = vision.triangulate(a, pixels[0], b, pixels[1])
        self.assertIsNone(result["point_world_m"])
        self.assertIn("unknown_temporal_correspondence", result["gaps"])
        static = vision.triangulate(a, pixels[0], b, pixels[1], static_scene=True)
        np.testing.assert_allclose(static["point_world_m"], [.028, .004, .8])
        a["sync_id"] = b["sync_id"] = "trigger-2"
        synced = vision.triangulate(a, pixels[0], b, pixels[1])
        self.assertAlmostEqual(synced["ray_gap_m"], 0.)
        self.assertEqual(synced["frame_ids"], ["frame-12", "frame-13"])
        parallel = vision.triangulate(a, pixels[0], b, pixels[0])
        self.assertIn("parallel_rays", parallel["gaps"])
        del a["T_world_camera"]
        self.assertIn("missing_extrinsics", vision.triangulate(a, pixels[0], b, pixels[1])["gaps"])


if __name__ == "__main__":
    unittest.main()
