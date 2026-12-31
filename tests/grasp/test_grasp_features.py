"""Synthetic RGB-D observations only. No camera, arm or model calls."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from harness.grasp.grasp_features import extract_features, feature_motion
from harness.runtime.journal import encode


def pose(x=0., y=0., z=0.):
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix


class GraspFeatureTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(456)
        self.texture = rng.integers(15, 221, (32, 128, 3), dtype=np.uint8)
        self.count = 0

    def image(self, dx=0, dy=0, *, trim=0, texture=None):
        self.count += 1
        x, y = 48 + dx, 52 + dy
        rgb = np.zeros((144, 256, 3), np.uint8)
        depth = np.full(rgb.shape[:2], .62)
        mask = np.zeros(depth.shape, bool)
        rgb[y:y+32, x:x+128] = self.texture if texture is None else texture
        depth[y:y+32, x:x+128] = .5
        mask[y:y+32, x+trim:x+128] = True
        # 1 mm per pixel on the measured surface.
        K = [[500., 0., 128.], [0., 500., 72.], [0., 0., 1.]]
        frame = dict(frame_id=str(self.count), rgb=rgb, depth=depth, K=K,
                     T_base_camera=pose(), T_base_tcp=pose(), camera="fixed", arm="worker")
        return frame, mask

    def observation(self, frame, mask):
        saved = {name: frame[name] for name in ("frame_id", "T_base_tcp", "camera", "arm")}
        saved["tracking_features"] = extract_features(frame, mask)
        return json.loads(encode(saved))

    def test_crop_and_exposure_changes_do_not_drag_the_measured_point(self):
        a = self.observation(*self.image())
        frame, mask = self.image(trim=25)
        frame["rgb"] += 12
        b = self.observation(frame, mask)
        self.assertLess(len(json.dumps(b["tracking_features"])), 8000)
        result = feature_motion(a, b)
        self.assertGreaterEqual(result["inliers"], 4)
        self.assertAlmostEqual(result["error_m"], 0.)
        self.assertAlmostEqual(result["p90_error_m"], 0.)
        self.assertAlmostEqual(result["rise_m"], 0.)

    def test_measured_rise_and_residual_include_camera_extrinsics_and_tcp_motion(self):
        before, mask = self.image()
        after, shifted = self.image(dx=8, dy=12)
        # The camera's +y direction is up in the arm's base frame.
        for frame in (before, after):
            frame["T_base_camera"] = pose(.3, .2, -.04)
            frame["T_base_camera"][:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        after["T_base_tcp"] = pose(.005, .0, .010)
        result = feature_motion(self.observation(before, mask), self.observation(after, shifted))
        np.testing.assert_allclose(result["residual_m"], [.003, 0., .002], atol=1e-9)
        self.assertAlmostEqual(result["error_m"], np.hypot(.003, .002))
        self.assertAlmostEqual(result["rise_m"], .012)

    def test_large_real_slip_is_preserved_even_when_mask_also_changes(self):
        a = self.observation(*self.image())
        frame, mask = self.image(dx=30, dy=-8, trim=17)
        frame["T_base_tcp"] = pose(-.01)
        result = feature_motion(a, self.observation(frame, mask))
        np.testing.assert_allclose(result["residual_m"], [.04, -.008, 0.], atol=1e-9)
        self.assertAlmostEqual(result["spread_m"], 0.)

    def test_rotation_is_visible_in_per_landmark_errors(self):
        a = self.observation(*self.image())
        frame, mask = self.image()
        frame["T_base_tcp"][:2, :2] = [[0., -1.], [1., 0.]]
        result = feature_motion(a, self.observation(frame, mask))
        self.assertGreater(result["p90_error_m"], .05)
        self.assertGreater(result["median_error_m"], .02)
        self.assertGreater(result["spread_m"], .01)

    def test_moving_finger_and_changed_background_are_outside_the_mask(self):
        a = self.observation(*self.image())
        frame, mask = self.image(dy=-10)
        finger = np.s_[32:88, 94:125]
        frame["depth"][finger] = .35
        mask[finger] = False
        frame["rgb"][~mask] = np.random.default_rng(99).integers(
            0, 255, size=(np.sum(~mask), 3), dtype=np.uint8)
        result = feature_motion(a, self.observation(frame, mask))
        np.testing.assert_allclose(result["residual_m"], [0., -.010, 0.], atol=1e-9)

    def test_depth_outliers_cannot_hide_slip_or_select_a_split_object(self):
        a = self.observation(*self.image())
        frame, mask = self.image(dx=8)
        # A small group has consistent appearance but an unrelated depth.
        frame["depth"][:, :76] += .06
        result = feature_motion(a, self.observation(frame, mask))
        self.assertLess(result["inliers"], result["matches"])
        self.assertAlmostEqual(result["error_m"], .008)
        # Two equally plausible groups cannot support a single rigid motion.
        frame["depth"][:, 76:118] += .06
        self.assertIsNone(feature_motion(a, self.observation(frame, mask)))

    def test_repeated_chip_patterns_and_uniform_surfaces_are_inconclusive(self):
        repeated = np.tile(self.texture[:16, :16], (2, 8, 1))
        a = self.observation(*self.image(texture=repeated))
        b = self.observation(*self.image(dx=16, texture=repeated))
        self.assertIsNotNone(a["tracking_features"])
        self.assertIsNone(feature_motion(a, b))
        self.assertIsNone(extract_features(*self.image(texture=60)))

    def test_small_visible_region_or_single_line_is_inconclusive(self):
        texture = np.zeros_like(self.texture)
        texture[:, 8:28] = self.texture[:, 8:28]
        a = self.observation(*self.image(texture=texture))
        b = self.observation(*self.image(dx=8, texture=texture))
        self.assertIsNone(feature_motion(a, b))
        frame, mask = self.image()
        frame2, mask2 = self.image(dx=8)
        # A nine-pixel wide mask leaves one row of valid descriptor centers.
        mask[61:] = mask2[61:] = False
        a = self.observation(frame, mask)
        b = self.observation(frame2, mask2)
        self.assertIsNotNone(a["tracking_features"])
        self.assertIsNone(feature_motion(a, b))

    def test_corrupt_missing_or_unrelated_evidence_falls_back(self):
        frame, mask = self.image()
        first = self.observation(frame, mask)
        second = self.observation(*self.image(dx=8))
        item = second["tracking_features"]
        for fields in (dict(frame_id="other"), dict(camera="other"), dict(arm="other"),
                       dict(T_base_tcp=np.zeros((4, 4))), dict(tracking_features=None),
                       dict(tracking_features=dict(item, data="!!!!")), dict(tracking_features=dict(item, version=0))):
            self.assertIsNone(feature_motion(first, dict(second, **fields)))
        self.assertIsNone(feature_motion(first, {}))
        self.assertIsNone(feature_motion(first, first))
        for fields in (dict(K=None), dict(rgb=None), dict(T_base_camera=None), dict(depth=mask.astype(float) * np.nan)):
            self.assertIsNone(extract_features(dict(frame, **fields), mask))
        with patch.dict("sys.modules", cv2=None):
            self.assertIsNone(extract_features(frame, mask))
