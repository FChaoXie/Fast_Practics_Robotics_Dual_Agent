"""Portable geometry on a synthetic tilted ring, RGB-D frames and calibrated points."""
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from harness import Journal, ToolSession, Workcell, read_cell
from harness import cloud_tools as pc
from harness.registry.catalog import Catalog


class CloudGeometryTests(TestCase):
    def setUp(self):
        self.R = Rotation.from_rotvec([.7, -.11, .35]).as_matrix()
        self.base = np.array([-.05, .07, .48])
        self.pose = np.eye(4)
        self.pose[:3, :3] = self.R
        self.pose[:3, 3] = self.base
        self.frame = dict(K=[[240., 0., 1.], [0., 241., 1.5], [0., 0., 1.]],
                          D=[.01, -.02, .005, -.001, 0.],
                          depth=np.array([[0., .23, .34], [np.nan, .43, -.3]]),
                          T_world_camera=self.pose)

    def test_masked_cloud_and_pixel_round_trip(self):
        xyz = pc.to_world(self.frame, [1, 0])
        assert_allclose(pc.to_pixel(self.frame, xyz), [1, 0], atol=1e-10)
        subpixel = pc.to_world(self.frame, [.5, .2], z=.41)
        assert_allclose(pc.to_pixel(self.frame, subpixel), [.5, .2], atol=1e-10)
        points = pc.cloud(self.frame)
        self.assertEqual(points.shape, (3, 3))
        assert_allclose(points[0], xyz)
        repaired = np.zeros((2, 3))
        repaired[0, :2] = .3
        mask = np.zeros_like(repaired, dtype=bool)
        mask[:, 0] = True
        assert_allclose(pc.cloud(self.frame, mask, repaired), [pc.to_world(self.frame, [0, 0], z=.3)])
        self.assertEqual(self.frame["depth"][0, 0], 0.)

    def test_missing_depth_or_wrist_extrinsics_does_not_fabricate_a_world_point(self):
        with self.assertRaises(LookupError):
            pc.to_world(self.frame, [0, 0])
        with self.assertRaises(IndexError):
            pc.to_world(self.frame, [-2, 0])
        with self.assertRaises(LookupError):
            pc.to_pixel(self.frame, self.base - self.R[:, 2])
        wrist = dict(self.frame, T_world_camera=None)
        with self.assertRaises(LookupError):
            pc.cloud(wrist)
        assert_allclose(pc.cloud(wrist, T_world_camera=self.pose), pc.cloud(self.frame))

    def test_partial_ring_and_plane(self):
        angles = np.linspace(-.5, 1.6, 64)
        xy = np.column_stack([np.cos(angles), np.sin(angles)])
        rim = self.base + .15 * xy @ self.R[:, :2].T
        fitted = pc.fit_circle(rim)
        assert_allclose(fitted["center"], self.base, atol=1e-12)
        self.assertAlmostEqual(fitted["radius_m"], .15)
        self.assertAlmostEqual(fitted["rms_m"], 0)
        self.assertAlmostEqual(abs(self.R[:, 2] @ fitted["normal"]), 1)
        plane = pc.fit_plane(rim)
        assert_allclose(rim @ plane["normal"] + plane["offset"], 0., atol=1e-12)
        self.assertAlmostEqual(plane["rms_m"], 0)
        noisy = np.concatenate((rim + .001*self.R[:, 2], rim - .001*self.R[:, 2]))
        self.assertAlmostEqual(pc.fit_circle(noisy)["rms_m"], .001)
        self.assertAlmostEqual(pc.fit_plane(noisy)["rms_m"], .001)

    def test_line_and_obb(self):
        points = np.array([[0., 0., 0.], [2., 0., 0.]])
        line = pc.fit_line(pc.transform_points(points, self.pose))
        assert_allclose(line["center"], self.base + self.R[:, 0])
        self.assertAlmostEqual(abs(line["axis"] @ self.R[:, 0]), 1)
        self.assertAlmostEqual(line["rms_m"], 0)
        corners = (np.indices((2, 2, 2)).reshape(3, -1).T - .5) * [.3, .1, .05]
        corners = pc.transform_points(corners, self.pose)
        obb = pc.estimate_obb(corners)
        assert_allclose(obb["center"], self.base)
        assert_allclose(obb["size_m"], [.3, .1, .05])
        self.assertAlmostEqual(np.linalg.det(obb["axes"]), 1.)
        assert_allclose(np.abs((corners - obb["center"]) @ np.transpose(obb["axes"])) * 2,
                        np.tile(obb["size_m"], (8, 1)))
        with self.assertRaises(ValueError):
            pc.fit_circle([[1, 1, 1], [2, 2, 2], [3, 3, 3]])

    def test_transform_crop_merge_filter_and_section(self):
        raw = [[0, 0, .5], [0, 1, 1], [1, 0, 1], [1, 1, 1.5]]
        joined = pc.merge_clouds([raw[:2], raw[2:], [[40, 100, 200]]])
        assert_allclose(pc.crop_cloud(joined, [0, 0, .5], [1, 1, 1.5]), raw)
        assert_allclose(pc.filter_cloud(joined), raw)
        assert_allclose(pc.cross_section(joined, 2, 1, .1), raw[1:3])
        assert_allclose(pc.cross_section(joined, 2, 1, 1), raw)
        stats = pc.cloud_stats(raw)
        self.assertEqual(stats["count"], 4)
        self.assertEqual(stats["center"], [.5, .5, 1.])
        self.assertEqual(stats["span"], [1, 1, 1])
        self.assertAlmostEqual(stats["p95"][2], 1.425)
        self.assertEqual(pc.cloud_stats([])["count"], 0)

    def test_equal_width_height_bins_include_endpoints(self):
        profile = pc.height_profile([[1, 1, 4], [2, 0, 5], [5, 0, 3], [1, 0, 2]], bins=4)
        self.assertEqual(profile["range_m"], [1., 5.])
        bins = profile["bins"]
        self.assertEqual([item["count"] for item in bins], [2, 1, 0, 1])
        self.assertEqual([item["p50_m"] for item in bins], [3., 5., None, 3.])
        self.assertAlmostEqual(bins[0]["p95_m"], 3.9)
        self.assertIsNone(bins[2]["p95_m"])
        self.assertEqual(bins[3]["at_m"], 4.5)

    def test_offsets_and_interference(self):
        residual = pc.estimate_alignment([1, 1, 1], [4, -3, 13])
        self.assertEqual(residual, {"delta_m": [3., -4., 12.], "distance_m": 13., "xy_m": 5.})
        self.assertAlmostEqual(pc.estimate_clearance(.012, .014)["radial_m"], -.001)

    def test_invalid_inputs_are_rejected_before_geometry(self):
        raw = [[1., 2., 3.], [0., 0., 1.]]
        for operation, args in (
                (pc.transform_points, (raw, np.diag([-1., 1., 1., 1.]))),
                (pc.height_profile, (raw, 2, 3)),
                (pc.height_profile, (raw, 1, 129)),
                (pc.fit_line, (raw + [[np.inf, 0., 0.]],)),
                (pc.estimate_clearance, (0, .015)),
                (pc.cloud, (self.frame, np.ones((1, 3), dtype=bool))),
                (pc.estimate_alignment, ([1, 2], [3, 4]))):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                operation(*args)

    def test_registry_can_be_composed_with_camera_tools(self):
        catalog = Catalog()
        pc.register(catalog)
        self.assertEqual(len(catalog.specs), 18)
        self.assertFalse(any(spec.writes for spec in catalog.specs.values()))
        log = Journal(":memory:")
        self.addCleanup(log.close)
        with Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=log)
            result = session.run_task({
                "goal": "Fit a plane to the red target point cloud.",
                "steps": [
                    {"tool": "capture", "as": "frame"},
                    {"tool": "color_mask", "args": {"image": "$frame.rgb", "lower": [150, 0, 0],
                                                    "upper": [255, 120, 120]}},
                    {"tool": "cloud", "args": {"frame": "$frame", "mask": "$color_mask"}},
                    {"tool": "fit_plane", "args": {"cloud": "$cloud"}},
                ],
                "verification": {"id": "near", "value": "$fit_plane.center.2",
                                 "target": .4, "atol": 1e-6},
            })
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertFalse(result.actions)


class PrealignmentGeometry(TestCase):
    def test_clearance_is_signed_and_accounts_for_the_full_supplied_sweep(self):
        result = pc.projected_clearance([[0, 0, .04], [0, 0, .012]], [[0, 0, 0], [0, 0, .01]], [0, 0, 2], .003)
        self.assertAlmostEqual(result["clearance_m"], -.001)
        self.assertEqual(result["scope"], "supplied_samples")
        self.assertIn("gaps", pc.projected_clearance([], [[0, 0, 0]], [0, 0, 1], .003))
        with self.assertRaises(ValueError):
            pc.projected_clearance([[0, 0, 0]], [[0, 0, 0]], [0, 0, 0], 0)

    def test_end_correspondences_need_a_distinguishable_hypothesis(self):
        ends = [[-.03, 0, 0], [.03, 0, 0]]
        other = [[1, 1, 0], [1, 1.06, 0]]
        def compare(y, uncertainty):
            return pc.compare_axial_offsets(ends, [.005, 0, 0], other, [1, y, 0], uncertainty, .001)
        self.assertEqual(compare(1.035, .0001)["orientation"], "direct")
        self.assertEqual(compare(1.025, .0001)["orientation"], "reversed")
        self.assertIsNone(compare(1.025, .010)["orientation"])
        self.assertIsNone(compare(1.032, .0001)["orientation"])
        with self.assertRaises(ValueError):
            compare(1.025, -.001)
