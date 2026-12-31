"""Offline checks for finite segment distances and inter-arm gap matrices."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from harness.motion.capsules import capsule_clearances, segment_distances


def _reference(a, b, c, d):
    """Independent scalar oracle: four boundary optima and any interior optimum."""
    def point_to_segment(p, x, y):
        e = y - x
        t = np.clip((p - x) @ e / (e @ e), 0., 1.) if e @ e else 0.
        return np.linalg.norm(p - x - t * e)

    candidates = [point_to_segment(a, c, d), point_to_segment(b, c, d),
                  point_to_segment(c, a, b), point_to_segment(d, a, b)]
    mat = np.column_stack((b - a, c - d))
    st = np.linalg.lstsq(mat, c - a, rcond=None)[0]
    if np.all((0. <= st) & (st <= 1.)):
        candidates.append(np.linalg.norm(a - c + mat @ st))
    return min(candidates)


class CapsuleTest(unittest.TestCase):
    def test_parallel_crossing_and_degenerate(self):
        a, b = [0., 0., 0.], [1., 0., 0.]
        for c, d, expected in [
            ([.7, 0., 0.], [.3, 0., 0.], 0.),
            ([.8, 1., 0.], [2., 1., 0.], 1.),
            ([-1., 0., 0.], [-2., 0., 0.], 1.),
            ([.5, 1., 0.], [.5, -1., 0.], 0.),
            ([.5, 1., 3.], [.5, -1., 3.], 3.),
            ([.2, -1.e-10, 0.], [.8, 1.e-10, 0.], 0.),
            ([1., 0., 0.], [2., 3., 0.], 0.),
            ([.5, 0., 2.], [.5, 0., 2.], 2.),
            ([4., 0., 4.], [4., 0., 4.], 5.),
        ]:
            for args in ((a, b, c, d), (b, a, d, c), (c, d, a, b)):
                self.assertAlmostEqual(segment_distances(*args), expected, places=14)
        self.assertEqual(segment_distances(a, a, b, b), 1.)

    def test_broadcast_and_random_distance_oracle(self):
        rng = np.random.default_rng(417)
        a, b = rng.normal(size=(2, 32, 1, 3))
        c, d = rng.normal(size=(2, 13, 3))
        a[0] = b[0]
        c[1] = d[1]
        expected = [[_reference(x, y, z, w) for z, w in zip(c, d)]
                    for x, y in zip(a[:, 0], b[:, 0])]
        assert_allclose(segment_distances(a, b, c, d), expected, rtol=1.e-12, atol=1.e-14)
        assert_allclose(segment_distances(c, d, b, a), expected, rtol=1.e-12, atol=1.e-14)

    def test_clearance_sign_and_sample_order(self):
        first = [0, 0, 0, 1, 0, 0, .125]
        second = [0, 0, 1, 1, 0, 1, .25]
        side = [.5, -1, .25, .5, 1, .25, .125]
        gaps = capsule_clearances([[first, second], [second, first]], [first, side])
        assert_allclose(gaps, [[[-.25, 0.], [.625, .375]], [[.625, .375], [-.25, 0.]]])

    def test_invalid_input_never_returns_clearance(self):
        origin = [0, 0, 0]
        for point in (0, [0, 0], [0, np.inf, 1], [0, 1, 2, 3]):
            with self.assertRaises(ValueError):
                segment_distances(origin, point, origin, origin)
        with self.assertRaises(FloatingPointError):
            segment_distances(origin, origin, [1.e200, 0, 0], [1.e200, 0, 0])
        sphere = [0, 0, 0, 0, 0, 0, .1]
        for bad in (sphere[:-1], sphere + [1], [np.nan] + sphere[1:],
                    sphere[:-1] + [0], sphere[:-1] + [-.1], sphere[:-1] + [np.inf]):
            with self.assertRaises(ValueError):
                capsule_clearances([[bad]], [sphere])
            with self.assertRaises(ValueError):
                capsule_clearances([[sphere]], [bad])
        for moving, stationary in (([sphere], [sphere]), ([[sphere]], [[sphere]]),
                                   (np.zeros((0, 1, 7)), [sphere]), ([[sphere]], np.zeros((0, 7)))):
            with self.assertRaises(ValueError):
                capsule_clearances(moving, stationary)
