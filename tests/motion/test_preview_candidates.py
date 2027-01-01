"""Read-only preview accounting with scripted IK outcomes."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness.motion.motion_planner import plan_nearby


class PreviewAccounting(TestCase):
    def setUp(self):
        self.cell = SimpleNamespace(backend=Mock())
        self.start = np.eye(4)
        self.goal = np.eye(4)
        self.goal[0, 3] = .01
        self.q = np.zeros(6)
        self.ok = dict(q_rad=self.q.tolist(), gaps=[], position_error_m=0., rotation_error_rad=0.)
        self.failure = dict(gaps=["ik_solution_not_found"], position_error_m=.01, rotation_error_rad=.02)

    def preview(self, outcomes, **kwargs):
        limits = dict(arm="demo", gaps=[]), -np.ones(6), np.ones(6)
        with patch("harness.motion.motion_planner._limits", return_value=limits), \
                patch("harness.motion.kinematics.robot_fk", return_value=dict(T_base_tcp=self.start)), \
                patch("harness.motion.kinematics.robot_ik", side_effect=outcomes) as solve:
            result = plan_nearby(self.cell, "demo", self.goal, self.q, **kwargs)
        self.cell.backend.call.assert_not_called()
        self.assertEqual(result["seed_attempts"], solve.call_count)
        return result

    def test_many_initializers_one_target_one_failing_sample(self):
        plan = self.preview([self.ok] * 43 + [self.failure] * 4,
                            samples=45, seeds_rad=[self.q + .1, self.q + .2])
        self.assertIsNone(plan["reachable"])
        self.assertEqual(plan["distinct_targets"], 1)
        self.assertEqual(plan["seed_attempts"], 47)
        summary = plan["first_failed_path"]
        self.assertEqual(summary["failed_sample"], 44)
        self.assertEqual(summary["failed_sample_seed_attempts"], 4)
        self.assertEqual(summary["gaps"], ["ik_solution_not_found"])

    def test_permitted_alternative_keeps_original_failure_and_total_counts(self):
        plan = self.preview([self.failure, self.failure, self.ok],
                            samples=2, translation_tolerance_m=[.002, 0, 0])
        self.assertEqual(plan["selected"], 1)
        self.assertEqual(plan["distinct_targets"], 2)
        self.assertEqual(plan["first_failed_path"]["index"], 0)
        self.assertEqual([c["seed_attempts"] for c in plan["candidates"]], [2, 1])
        self.assertEqual(plan["seed_attempts"], 3)
