"""Search proposals are image-space clues, never object or motion evidence."""
import json
from unittest import TestCase

import numpy as np

from harness.registry.catalog import Catalog
from harness.perception.visual_candidates import discover_regions, register


class RegionTests(TestCase):
    def setUp(self):
        self.rgb = np.zeros((120, 180, 3), np.uint8)
        self.depth = np.full(self.rgb.shape[:2], .65, dtype=np.float32)
        self.frame = dict(rgb=self.rgb, depth=self.depth, camera="wrist", frame_id="frame-1")

    def test_depth_only_protrusion_and_metadata(self):
        self.depth[47:62, 52:118] = .57
        self.depth[50:53, 73:76] = np.nan
        before = self.depth.copy()
        result = discover_regions(dict(self.frame, camera=np.array("wrist"), frame_id=np.array("frame-1")))
        self.assertEqual(result["camera"], "wrist")
        self.assertEqual(result["frame_id"], "frame-1")
        self.assertFalse(result["gaps"])
        self.assertFalse(result["identity_confirmed"])
        self.assertNotIn("point_camera_m", result)
        region = result["candidates"][0]
        self.assertEqual(region["method"], "depth_relief")
        self.assertEqual(region["box_xyxy"], [52, 47, 118, 62])
        self.assertAlmostEqual(region["evidence"]["median_relief_m"], .08, places=5)
        self.assertLess(region["evidence"]["support_pixels"], 66 * 15)
        json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(self.depth, before)

    def test_rgb_only_contour_in_local_region_preserves_global_coordinates(self):
        self.rgb[30:60, 15:60] = 255
        self.rgb[72:93, 109:139] = 160
        roi = [90, 65, 158, 108]
        for depth in (None, np.zeros_like(self.depth), np.full_like(self.depth, np.nan)):
            result = discover_regions(dict(self.frame, depth=depth), roi)
            self.assertEqual(result["roi_xyxy"], roi)
            self.assertFalse(result["gaps"])
            for row in result["candidates"]:
                self.assertEqual(row["method"], "rgb_contour")
                self.assertGreater(row["evidence"]["edge_pixels"], 0)
                x1, y1, x2, y2 = row["box_xyxy"]
                self.assertTrue(90 <= x1 < 120 < x2 <= 158)
                self.assertTrue(65 <= y1 < 81 < y2 <= 108)

    def test_invalid_and_flat_images_do_not_imply_an_object(self):
        self.depth[50:80, 10:70] = 0
        self.depth[80:85] = np.nan
        result = discover_regions(self.frame)
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["gaps"], ["no_region_candidates"])
        for roi in ([0, 0, 0, 10], [2, -1, 25, 28], [2, 3, 25, 140], [0., 0., 2., 3.]):
            with self.assertRaisesRegex(ValueError, "roi_xyxy"):
                discover_regions(self.frame, roi)
        with self.assertRaisesRegex(ValueError, "aligned"):
            discover_regions(dict(self.frame, depth=self.depth[:, 1:]))

    def test_portable_read_only_registration_and_bounded_candidates(self):
        registry = Catalog()
        register(registry)
        self.assertFalse(registry.specs["discover_regions"].writes)
        self.assertEqual(registry.specs["discover_regions"].effect, "region_proposals")
        for col in range(10, 166, 15):
            self.rgb[20:42, col:col+9] = 255
            self.depth[60:64, col:col+12] -= .06
        result = registry.handlers["discover_regions"](None, frame=self.frame)
        proposals = result["candidates"]
        self.assertEqual({p["method"] for p in proposals}, {"rgb_contour", "depth_relief"})
        self.assertLessEqual(len(proposals), 6)
        self.assertEqual(len(proposals), len({tuple(p["box_xyxy"]) for p in proposals}))
