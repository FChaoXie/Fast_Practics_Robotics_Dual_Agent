"""Portable readback-based skills exercised only against synthetic devices."""
from unittest import TestCase

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell


def target(x, z):
    T = np.eye(4)
    T[:3, 3] = [x, 0, z]
    return T.tolist()


class VirtualSkillTests(TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        cell = Workcell(*read_cell("sim"))
        self.backend = cell.backend
        self.addCleanup(self.backend.close)
        self.session = ToolSession(cell, journal=self.db)
        self.probe = dict(arm="left", T_base_probe=target(.01, .013),
                          T_base_retreat=target(.01, .03),
                          contact={"plane_z_m": .015, "stiffness_n_m": 500.,
                                   "center_xy_m": [0, 0], "lateral_stiffness_n_m": 10.})
        self.reframe = dict(camera="left_wrist", T_base_camera=target(.25, .5),
                            selector={"lower": [200, 0, 0]})

    def test_explicit_probe_and_retreat_remeasure_actual_tcp(self):
        self.assertTrue(self.session.resolve("probe_sim")["writes"])
        result = self.session.call_tool("probe_sim", **self.probe)
        self.assertEqual([w[1] for w in self.backend.writes], ["move_l", "move_l"])
        self.assertTrue(result["virtual"])
        self.assertEqual(result["probe"]["source"], "virtual_spring")
        self.assertAlmostEqual(result["probe"]["normal_n"], 1.)
        self.assertEqual(result["probe"]["lateral_n"], [-.1, 0.])
        self.assertEqual(result["returned"]["normal_n"], 0.)
        self.assertEqual(result["retreat_error_m"], 0.)
        self.assertTrue(result["contact_observed"])
        self.assertTrue(result["release_observed"])
        self.assertEqual(result["gaps"], [])

    def test_accepted_commands_never_count_as_return_evidence(self):
        original = self.backend.call

        def ignore_retreat(arm, operation, **args):
            if operation == "move_l" and self.backend.writes:
                return {"state": "IN_FLIGHT"}
            return original(arm, operation, **args)

        self.backend.call = ignore_retreat
        result = self.session.call_tool("probe_sim", **self.probe)
        self.assertFalse(result["release_observed"])
        self.assertAlmostEqual(result["retreat_error_m"], .017)
        self.assertIn("release_not_observed", result["gaps"])

    def test_explicit_sensor_failure_preserves_requested_retreat(self):
        @self.session.catalog.register("unavailable_sensor")
        def unavailable(arm):
            raise OSError("contact unavailable")

        result = self.session.call_tool("probe_sim", **dict(self.probe, contact="unavailable_sensor"))
        self.assertEqual(len(self.backend.writes), 2)
        self.assertIn("contact_not_observed", result["gaps"])
        self.assertIn("release_not_observed", result["gaps"])
        self.assertEqual(result["returned"]["T_base_tcp"], self.probe["T_base_retreat"])

    def test_resume_at_release_reuses_prior_contact_and_both_commands(self):
        readings = iter([np.bool_(True), None, np.bool_(False)])

        @self.session.catalog.register("contact_port")
        def contact_port(arm):
            return {"contact": next(readings), "virtual": True}

        task = dict(goal="Collect probing and release samples.",
                    steps=[{"tool": "probe_sim", "args": dict(self.probe, contact="contact_port")}],
                    verification={"id": "equals", "value": "$probe_sim.release_observed", "target": True})
        first = self.session.run_task(task)
        self.assertEqual(first.status, "WAITING_INPUT")
        second = self.session.resume(first.job_id)
        self.assertEqual(second.status, "SUCCEEDED", second.reason)
        self.assertEqual(first.actions, second.actions)
        self.assertTrue(second.facts["probe_sim"]["contact_observed"])
        self.assertEqual(len(self.backend.writes), 2)

    def test_lost_receipt_enters_reconciliation_without_extra_writes(self):
        original = self.backend.call

        def disconnect(arm, operation, **args):
            original(arm, operation, **args)
            raise OSError("lost receipt")

        self.backend.call = disconnect
        result = self.session.run_task(dict(goal="Probe.", steps=[{"tool": "probe_sim", "args": self.probe}]))
        self.assertEqual(result.status, "RECONCILE")
        self.assertEqual(len(self.backend.writes), 1)

    def test_reframe_reports_actual_centroid_and_after_frame(self):
        self.assertTrue(self.session.resolve("reframe_sim")["writes"])
        result = self.session.call_tool("reframe_sim", **self.reframe)
        self.assertNotEqual(result["initial"]["measurement"]["frame_id"], result["frame_id"])
        self.assertTrue(result["move_requested"])
        self.assertEqual(len(self.backend.writes), 1)
        self.assertEqual(result["offset_px"], [-6., -1.])
        self.assertAlmostEqual(result["center_error_px"], np.sqrt(37.))
        self.assertIsNone(result["exposure_after_completion"])

    def test_centered_target_is_reobserved_without_motion(self):
        result = self.session.call_tool("reframe_sim", **self.reframe, target_px=[5.5, 4.5])
        self.assertEqual(result["center_error_px"], 0.)
        self.assertFalse(result["move_requested"])
        self.assertEqual(self.backend.writes, [])
        self.assertEqual(self.backend.counts["left_wrist"], 2)

    def test_feedback_selects_closest_untried_pose_after_release(self):
        result = self.session.call_tool("probe_sim", **self.probe, max_lateral_n=.01,
                                        min_normal_n=.5,
                                        candidate_poses=[target(.009, .013), target(0, .013)])
        self.assertEqual(result["candidate"], 2)
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["previous_trials"][0]["gaps"], ["max_lateral_n"])
        self.assertEqual([w[2]["T_base_tcp"] for w in self.backend.writes],
                         [self.probe["T_base_probe"], self.probe["T_base_retreat"],
                          target(0, .013), self.probe["T_base_retreat"]])

    def test_no_automatic_step_during_pending_or_unreleased_probe(self):
        original = self.backend.call

        def pending(arm, operation, **args):
            result = original(arm, operation, **args)
            return {"state": "IN_FLIGHT"} if operation == "move_l" else result

        self.backend.call = pending
        result = self.session.call_tool("probe_sim", **self.probe, candidate_poses=[target(0, .013)])
        self.assertIn("probe_not_completed", result["gaps"])
        self.assertEqual(len(self.backend.writes), 1)
        self.db.reconcile(result["probe_receipt"]["action_id"], "COMPLETED", "test", "simulated completion")
        self.backend.call = original
        probe = dict(self.probe, T_base_retreat=target(0., .012))
        result = self.session.call_tool("probe_sim", **probe, candidate_poses=[target(0, .013)])
        self.assertIn("release_not_observed", result["gaps"])
        self.assertEqual(len(self.backend.writes), 3)

    def test_reentry_after_exhausted_candidates_does_not_repeat_probe(self):
        task = dict(goal="Wait for valid feedback.", steps=[dict(tool="probe_sim", args=dict(
            self.probe, max_lateral_n=.001, candidate_poses=[target(.007, .013)]))])
        first = self.session.run_task(task)
        self.assertEqual(first.status, "WAITING_INPUT")
        self.assertIn("max_lateral_n", first.reason)
        resumed = self.session.resume(first.job_id)
        self.assertEqual(first.actions, resumed.actions)
        self.assertEqual(len(self.backend.writes), 4)

    def test_probe_budget_and_quality_requirements_checked_before_motion(self):
        @self.session.catalog.register("contact_port")
        def contact_port(arm):
            return {"contact": True}

        for contact, extra in (
            (self.probe["contact"], {"budget": {"calls": 3}}),
            ("contact_port", {"budget": {"calls": 5}}),
            ("contact_port", {"constraints": {"quality_before_motion": {"criteria": {"min_pixels": 10}}}}),
        ):
            result = self.session.run_task(dict(goal="Probe within the limits.", **extra, steps=[
                {"tool": "probe_sim", "args": dict(self.probe, contact=contact)}]))
            self.assertEqual(result.status, "WAITING_INPUT")
            self.assertFalse(result.actions)
        self.assertFalse(self.backend.writes)

    def test_no_physical_commands_for_virtual_feedback_or_sensor_side_effects(self):
        with self.assertRaises(ValueError):
            self.session.call_tool("probe_sim", **dict(self.probe, contact="enable_arm"))
        self.assertFalse(self.backend.writes)
        with Workcell(*read_cell("piper")) as cell:
            session = ToolSession(cell, journal=self.db)
            self.assertIn("simulation", session.resolve("probe_sim")["missing"])
            self.assertTrue(self.session.resolve("probe_sim")["bound"])
            info = session.call_tool("get_workcell")
            self.assertNotIn("probe_sim", info["motion_tools"])
            self.assertIn("simulation", info["unbound_motion_tools"]["probe_sim"])
            with self.assertRaisesRegex(ValueError, "supports simulation only"):
                session.call_tool("probe_sim", **self.probe)
            self.assertFalse(cell.backend._open)

    def test_simulated_view_change_stops_at_first_sufficient_view(self):
        original = self.backend.call

        def shifted(arm, operation, **args):
            result = original(arm, operation, **args)
            if operation == "capture" and len(self.backend.writes) == 2:
                for key in ("rgb", "depth"):
                    result[key] = np.roll(result[key], (1, 6), axis=(0, 1))
            return result

        self.backend.call = shifted
        result = self.session.call_tool("reframe_sim", **self.reframe, max_center_error_px=.2,
                                        candidate_poses=[target(.1, .5), target(.2, .5)])
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["center_error_px"], 0.)
        self.assertEqual(result["previous_views"][0]["gaps"], ["max_center_error_px"])
        self.assertEqual(len(self.backend.writes), 2)
