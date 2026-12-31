"""Pure geometry regressions. The DH examples are generic mathematical chains."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from harness.perception.geometry import look_at, relative_pose, solve_fk, solve_ik


class GeometryTest(unittest.TestCase):
    def test_look_at_axes_and_target(self):
        T = np.asarray(look_at([1, 0, 1], [1, 2, 1]))
        assert_allclose(T[:3, 0], [1, 0, 0])
        assert_allclose(T[:3, 1], [0, 0, -1])
        assert_allclose(T @ [0, 0, 2, 1], [1, 2, 1, 1])

    def test_vertical_look_at(self):
        T = np.asarray(look_at([.3, .2, 1], [.3, .2, 0]))
        assert_allclose(T[:3, 2], [0, 0, -1])
        assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))
        self.assertAlmostEqual(np.linalg.det(T), 1)

    def test_translation_in_initial_tcp_axes(self):
        start = relative_pose(np.eye(4), rotvec_rad=[0, 0, np.pi/2])
        body = relative_pose(start, [1, 0, 0], [np.pi/2, 0, 0], reference="tcp")
        world = relative_pose(start, [1, 0, 0], [np.pi/2, 0, 0])
        assert_allclose(np.asarray(body)[:3, 3], [0, 1, 0], atol=1e-12)
        assert_allclose(np.asarray(body)[:3, 2], [1, 0, 0], atol=1e-12)
        assert_allclose(np.asarray(world)[:3, 3], [1, 0, 0], atol=1e-12)
        assert_allclose(np.asarray(world)[:3, 2], [0, -1, 0], atol=1e-12)

    def test_named_reference_and_pivot(self):
        camera = relative_pose(np.eye(4), [1, 0, 0], [0, 0, np.pi/2])
        start = relative_pose(np.eye(4), [2, 0, 0])
        rotated = relative_pose(start, rotvec_rad=[0, 0, np.pi/2])
        assert_allclose(np.asarray(rotated)[:3, 3], [2, 0, 0])
        orbit = relative_pose(start, [1, 0, 0], [0, 0, np.pi/2], center_m=[0, 0, 0],
                              reference="camera", T_base_reference=camera)
        assert_allclose(np.asarray(orbit)[:3, 3], [1, 2, 0], atol=1e-12)

    def test_standard_dh_and_tool(self):
        dh = [[.2, np.pi/2, .1, np.pi/2]]
        tool = relative_pose(np.eye(4), [0, 0, .04])
        T = solve_fk(dh, [0], tool)
        assert_allclose(T, [[0, 0, 1, .04], [1, 0, 0, .2], [0, 1, 0, .1], [0, 0, 0, 1]],
                        atol=1e-12)
        assert_allclose(solve_fk(dh, [-np.pi/2])[0], [1, 0, 0, .2], atol=1e-12)

    def test_ik_recovers_pose_with_tool(self):
        dh = [[.3, np.pi/2, .1, 0], [.2, 0, .01, .25], [.1, 0, 0, 0]]
        tool = relative_pose(np.eye(4), [0, .01, .05], [.02, 0, 0])
        goal = solve_fk(dh, [.1, .2, -.3], tool)
        fit = solve_ik(dh, goal, [0, 0, 0], tool)
        assert_allclose(fit["T_base_tcp"], goal, atol=1e-6)
        assert_allclose(solve_fk(dh, fit["q_rad"], tool), fit["T_base_tcp"])
        self.assertLess(fit["position_error_m"], 1e-6)
        self.assertLess(fit["rotation_error_rad"], 1e-6)

    def test_unreachable_goal_is_returned_as_fit(self):
        target = relative_pose(np.eye(4), [.1, 0, .4])
        fit = solve_ik([[.1, 0, 0, 0]], target, [0])
        self.assertAlmostEqual(fit["position_error_m"], .4)
        self.assertAlmostEqual(fit["rotation_error_rad"], 0)
        self.assertEqual(fit["T_base_tcp"][2][3], 0)
