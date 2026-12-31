"""Offline parameter edits on pending steps. No backend or device access."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from harness import Workcell, build_catalog, read_cell
from harness.motion.action_feedback import policy_for
from harness.operator.operator_parameters import apply_parameters


class OperatorParameterTests(TestCase):
    def setUp(self):
        # The real configuration supplies field names and units. No driver is instantiated.
        cell = Workcell(*read_cell("piper"), backend=object())
        self.session = SimpleNamespace(cell=cell, catalog=build_catalog())
        target = dict(instance_id="one", target="component")
        self.trial = dict(target=target, tolerance_m=.004, threshold=None,
                          calibration=cell.revision, action_id="close", recheck="pending")
        self.job = dict(task={}, facts={"grasp": {"target": target}}, grasp_baselines={"rear": self.trial})
        self.step = dict(tool="probe_lift", args=dict(arm="$roles.operator", camera="fixed",
                         target="$grasp.target", tolerance_m=.003, grasp_offset_m="$other.offset"))

    def edit(self, **values):
        return apply_parameters(self.session, self.job, self.step, "v52/0", values)

    def reject(self, reason, **values):
        before = deepcopy((self.job, self.step))
        with self.assertRaisesRegex(ValueError, reason):
            self.edit(**values)
        self.assertEqual(before, (self.job, self.step))

    def test_localization_is_scoped_to_the_original_closure_and_path(self):
        trial = deepcopy(self.trial)
        change = self.edit(camera="left_wrist", tolerance_m="original", speed_percent=15)
        self.assertEqual((change["requested_m"], change["effective_m"]), (.004, .004))
        self.assertEqual(change["camera"], "left_wrist")
        self.assertEqual(self.step["args"]["speed_percent"], 15)
        self.assertEqual(self.step["args"]["camera"], "left_wrist")
        self.assertEqual(self.step["args"]["tolerance_m"], .003)  # co-motion
        self.assertEqual(self.job["operator_localization"], dict(
            path="v52/0", arm="rear", action_id="close", tolerance_m=.004))
        self.assertEqual(self.trial, trial)
        edited = self.edit(tolerance_m=.005)
        self.assertEqual((edited["effective_m"], edited["original_m"]), (.005, .004))
        self.assertEqual(self.trial, trial)
        self.reject("camera", tolerance_m=.002, camera="unavailable")
        self.edit(tolerance_m=.002)
        self.assertEqual(self.job["operator_localization"]["tolerance_m"], .002)

    def test_identity_and_role_binding(self):
        self.step["roles"] = {"operator": "left"}
        self.reject("matching", tolerance_m=.003)
        self.step["args"]["arm"] = "rear"
        self.step["args"]["target"] = "$unknown.instance"
        self.reject("resolve", tolerance_m=.003)
        self.step["args"]["target"] = dict(instance_id="two", target="component")
        self.reject("matching", tolerance_m=.003)
        self.step = dict(tool="check_holding", args=dict(arm="operator"))
        self.edit(tolerance_m=.003)
        self.trial["lift"] = {"frame_id": "observed"}
        self.reject("pre-lift", tolerance_m=.002)

    def test_stationarity_settings_are_separate_from_motion_speed(self):
        station = self.session.cell.config["feedback_monitor"]
        original = deepcopy(station)
        self.edit(speed_percent=12, max_speed_rad_s=.01, position_tol_m=.001)
        self.edit(max_speed_rad_s=station["max_speed_rad_s"])
        self.assertEqual(self.step["args"]["speed_percent"], 12)
        self.assertNotIn("max_speed_rad_s", self.step["args"])
        self.assertEqual(self.job["task"]["feedback_monitor"],
                         dict(max_speed_rad_s=station["max_speed_rad_s"], position_tol_m=.001))
        self.reject("station limit", speed_percent=14, max_speed_rad_s=station["max_speed_rad_s"] + .01)
        self.edit(position_tol_m=.005)
        self.assertEqual(policy_for(self.session.cell, self.job["task"])["position_tol_m"], .005)
        self.assertEqual(station, original)

    def test_measured_contact_and_gripper_setpoint_are_independent(self):
        self.session.cell.config["feedback_monitor"]["contact_effort_nm"] = .2
        self.trial["threshold"] = .3
        self.reject("at least", contact_effort_nm=.25)
        self.edit(contact_effort_nm=.34)
        self.assertEqual(self.step["args"]["contact_effort_nm"], .34)
        self.assertEqual(self.trial["threshold"], .3)
        self.reject("effort_nm", effort_nm=.4)
        self.step = dict(tool="set_width", args={"width_m": .01, "grip_effort_mNm": 500})
        self.reject("at least", effort_nm=1., contact_effort_nm=.1)
        self.edit(effort_nm=.7, contact_effort_nm=.25)
        self.assertEqual(self.step["args"], dict(width_m=.01, effort_nm=.7, contact_effort_nm=.25))
        self.assertEqual(policy_for(self.session.cell, self.job["task"])["contact_effort_nm"], .2)
        self.reject("effort_nm", effort_nm=6.)

    def test_match_parameter_to_tool_and_validate_units(self):
        self.reject("speed_percent", speed_percent=102)
        self.reject("speed_percent", speed_percent=30.5)
        self.reject("tolerance_m", tolerance_m=float("nan"))
        self.reject("speed_percent", speed_percent=True)
        self.reject("threshold", threshold=.8)
        self.step = dict(tool="move_j", args=dict(q_rad="$q"))
        self.edit(speed_percent=40)
        self.assertEqual(self.step["args"], dict(q_rad="$q", speed_percent=40))
        self.reject("localization", tolerance_m=.003)
        self.reject("camera", camera="fixed")
        for tool in ("segment", "locate"):
            self.step = dict(tool=tool, args=dict(frame="$current", target="part"))
            self.edit(threshold=.65)
            self.assertEqual(self.step["args"]["threshold"], .65)
            self.reject("threshold", threshold=1.)
            self.reject("camera", camera="left_wrist")
        self.step = dict(tool="capture")
        self.edit(camera="fixed")
        self.assertEqual(self.step["args"], dict(camera="fixed"))

    def test_review_new_close_and_recheck_do_not_share_a_grasp_baseline(self):
        self.job["task"]["feedback_monitor"] = {"grasp_localization_tol_m": .003}
        step = dict(tool="probe_grasp", args={"arm": "rear", "target": "another"})
        request = dict(tolerance_m=.005)
        report = apply_parameters(self.session, self.job, step, "v53/0", request, review=True)
        self.assertEqual(report["decision"], "confirm")
        self.assertIn("3 mm", report["message"])
        self.assertNotIn("tolerance_m", step["args"])
        report = apply_parameters(self.session, self.job, step, "v53/0", request, review=True, confirmation=report)
        self.assertEqual(report["effective_m"], .005)
        self.assertEqual(step["args"]["tolerance_m"], .005)
        self.assertNotIn("operator_localization", self.job)
        self.assertEqual(self.trial["tolerance_m"], .004)

    def test_editing_quality_threshold_keeps_the_recheck_pending(self):
        step = dict(tool="check_quality", args=dict(measurement="$depth_result", min_pixels=120))
        self.job["quality_hold"] = deepcopy(step)
        report = apply_parameters(self.session, self.job, step, "v55/0", {"min_pixels": 90}, review=True)
        self.assertEqual(report["decision"], "confirm")
        self.assertEqual(self.job["quality_hold"]["args"]["min_pixels"], 120)
        apply_parameters(self.session, self.job, step, "v55/0", {"min_pixels": 90}, review=True, confirmation=report)
        self.assertEqual(self.job["quality_hold"], step)
        self.assertEqual(step["args"], {"measurement": "$depth_result", "min_pixels": 90})
