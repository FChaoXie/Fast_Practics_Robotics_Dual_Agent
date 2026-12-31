"""Numeric regressions only. The SDK comparison loads its standalone math file."""
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.cell import ROOT
from harness.perception.geometry import solve_fk
from harness.motion.kinematics import firmware_model, piper_mdh, robot_fk, robot_ik
from tools.check_piper_dh import inspect

SDK_ROOT = ROOT / ".vendor" / "piper"
SDK_FK = SDK_ROOT / "piper_sdk" / "kinematics" / "piper_fk.py"


class PiperKinematics(unittest.TestCase):
    def setUp(self):
        self.config, self.cal = read_cell("piper")
        self.q = np.array([.15, .7, -.8, .12, .47, .25])

    def test_known_link6_zero_and_mixed_conventions(self):
        for flag, xyz_mm in [(0, [54.95296916670, 0., 203.38692428193]),
                             (1, [56.12751216467, 0., 213.26626810155])]:
            table = piper_mdh(flag)
            T = np.array(solve_fk(table, [0.] * 6, convention="modified"))
            assert_allclose(T[:3, 3] * 1000, xyz_mm, atol=1e-9, rtol=0)
            assert_allclose(T[:3, :3], Rotation.from_euler("y", 85, degrees=True).as_matrix(), atol=1e-12)
            wrong = np.array(solve_fk(table, [0.] * 6))
            self.assertGreater(np.linalg.norm(wrong[:3, 3] - T[:3, 3]), .37)
        with self.assertRaises(ValueError):
            solve_fk(table, self.q, convention="typo")
        for bad in (None, "1", True, -1, 2):
            with self.assertRaises(ValueError):
                piper_mdh(bad)

    @unittest.skipUnless(SDK_FK.is_file(), "Optional bundled PiPER SDK")
    def test_vendor_kinematics_both_variants(self):
        with patch.object(sys, "path", [*sys.path, str(SDK_ROOT)]):
            reference = runpy.run_path(str(SDK_FK))["C_PiperForwardKinematics"]
        for flag in (0, 1):
            sdk = reference(flag)
            for q in np.random.default_rng(98).uniform(-1, 1, (100, 6)):
                result = np.array(solve_fk(piper_mdh(flag), q, convention="modified"))
                pose = sdk.CalFK(q)[-1]
                assert_allclose(result[:3, 3], np.array(pose[:3])/1000, atol=1e-12, rtol=0)
                # SDK rounds Euler angles near gimbal lock.
                if abs(result[2, 0]) < .9999:
                    R = Rotation.from_euler("xyz", pose[3:], degrees=True).as_matrix()
                    assert_allclose(result[:3, :3], R, atol=1e-12, rtol=0)

    def test_installed_profiles_round_trip_in_task(self):
        for platform, arm in (("piper", "left"), ("piper", "rear"), ("piper_left", "operator")):
            with self.subTest(platform=platform, arm=arm), Workcell(*read_cell(platform)) as cell:
                db = Journal(":memory:")
                self.addCleanup(db.close)
                result = ToolSession(cell, journal=db).run_task({
                    "goal": "offline PiPER round trip",
                    "steps": [
                        {"tool": "robot_fk", "as": "fk", "args": {"arm": arm, "q_rad": self.q.tolist()}},
                        {"tool": "robot_ik", "as": "ik", "args": {
                            "arm": arm, "T_base_tcp": "$fk.T_base_tcp", "seed_rad": (self.q+.03).tolist()}},
                    ],
                    "verification": {"id": "near", "value": "$ik.T_base_tcp",
                                     "target": "$fk.T_base_tcp", "atol": 1e-8},
                })
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                self.assertEqual(result.facts["fk"]["firmware"], "S-V1.9-1")
                self.assertEqual(result.facts["ik"]["dh_is_offset"], 1)
                self.assertFalse(result.actions)
                self.assertFalse(cell.backend._open)

    def test_separate_arms_and_tool_mount(self):
        for device in self.config["devices"]:
            if device["kind"] == "arm":
                device["kinematics"].update(dh_is_offset=int(device["id"] == "left"),
                                            firmware="S-V1.9-1" if device["id"] == "left" else "S-V1.6-2")
        with Workcell(self.config, self.cal) as cell:
            db = Journal(":memory:")
            self.addCleanup(db.close)
            session = ToolSession(cell, journal=db)
            positions = []
            for alias in ("operator", "observer"):
                key = self.config["aliases"][alias]
                flag = int(key == "left")
                target = session.call_tool("robot_fk", arm=alias, q_rad=self.q)
                self.assertEqual((target["arm"], target["dh_is_offset"], target["gaps"]), (key, flag, []))
                T = np.array(target["T_base_link6"])
                tcp = np.array(target["T_base_tcp"])
                positions.append(T[:3, 3])
                assert_allclose(tcp[:3, 3], T[:3, 3] + .1425*T[:3, 2], atol=1e-12)
                fit = session.call_tool("robot_ik", arm=alias, T_base_tcp=tcp, seed_rad=self.q+.03)
                self.assertEqual(fit["gaps"], [])
                assert_allclose(fit["q_rad"], self.q, atol=1e-7)
                assert_allclose(fit["T_base_tcp"], tcp, atol=1e-9)
            self.assertAlmostEqual(np.linalg.norm(positions[0]-positions[1]), 2*.28503*np.sin(np.deg2rad(1)))
            self.assertFalse(cell.backend._open)

    def test_only_configured_arm_and_valid_inputs(self):
        with Workcell(*read_cell("piper_left")) as cell:
            for alias in ("rear", "observer", "left_wrist", "unknown"):
                with self.assertRaises(LookupError):
                    robot_fk(cell, alias, self.q)
            for bad in ([0.]*5, [np.nan]*6, [np.inf]*6):
                with self.assertRaises(ValueError):
                    robot_fk(cell, "left", bad)
            with self.assertRaises(ValueError):
                robot_ik(cell, "left", np.diag([-1., 1., 1., 1.]), self.q)
            self.assertFalse(cell.backend._open)
        with Workcell(*read_cell("sim")) as cell:
            with self.assertRaises(LookupError):
                robot_fk(cell, "left", self.q)

    def test_compensate_only_at_adapter_boundary(self):
        sdk = Mock()
        bus = sdk.C_PiperInterface_V2.return_value
        raw = [0, 38000, -47000, 7000, 19000, -9000]
        bus.GetArmJointMsgs.return_value = NS(time_stamp=1, joint_state=NS(
            **{f"joint_{i}": n for i, n in enumerate(raw, 1)}))
        for key in ("left", "rear"):
            dev = next(d for d in self.config["devices"] if d["id"] == key)
            dev.update(can_name="mock", T_link6_tcp=np.eye(4).tolist())
            for mode in ("raw", "corrected"):
                dev["joint_coordinates"] = mode
                with patch.dict(sys.modules, piper_sdk=sdk), Workcell(self.config, self.cal) as cell:
                    q = cell.backend.call(key, "get_joints")["q_rad"]
                    expected = np.deg2rad(np.array(raw)/1000)
                    if mode == "raw":
                        expected += np.deg2rad(self.cal["joint_offset_deg"][key])
                    result = robot_fk(cell, key, q)
                    nominal = piper_mdh(dev["kinematics"]["dh_is_offset"])
                    assert_allclose(result["T_base_tcp"], solve_fk(nominal, expected, convention="modified"),
                                    atol=1e-12)
                    assert_allclose(result["T_base_link6"], result["T_base_tcp"])
        bus.JointCtrl.assert_not_called()
        bus.EnableArm.assert_not_called()

    def test_unknown_firmware_stops_plan_and_bad_ik_is_reported(self):
        left = next(d for d in self.config["devices"] if d["id"] == "left")
        left["kinematics"]["firmware"] = "unknown"
        with Workcell(self.config, self.cal) as cell:
            db = Journal(":memory:")
            self.addCleanup(db.close)
            session = ToolSession(cell, journal=db)
            result = session.run_task(dict(goal="offline", steps=[
                dict(tool="robot_fk", args=dict(arm="left", q_rad=self.q.tolist())),
                dict(tool="remember", args=dict(name="advanced", value=True))]))
            self.assertIn("unknown_piper_firmware", result.reason)
            self.assertNotIn("advanced", result.facts)
            far = np.eye(4)
            far[0, 3] = 3.
            fit = robot_ik(cell, "left", far, self.q)
            self.assertIn("ik_residual_too_large", fit["gaps"])
            self.assertFalse(cell.backend._open)

    def test_shared_profile_and_revision(self):
        single, _ = read_cell("piper_left")
        def left(cfg):
            return next(d for d in cfg["devices"] if d["id"] == "left")["kinematics"]
        self.assertEqual(left(single), left(self.config))
        with Workcell(self.config, self.cal) as cell:
            previous = cell.revision
        left(self.config)["dh_is_offset"] ^= 1
        with Workcell(self.config, self.cal) as cell:
            self.assertNotEqual(previous, cell.revision)
            with self.assertRaisesRegex(ValueError, "requires dh_is_offset"):
                robot_fk(cell, "left", self.q)

    def test_offline_comparison_uses_raw_angles_and_independent_tcp_reference(self):
        # Model zero using the known SDK link6 pose and the measured 142.5 mm mount.
        zero = [0.198085256642744, 0., 0.225685961443093]
        raw = -np.deg2rad(self.cal["joint_offset_deg"]["left"])
        data = [{"arm": "left", "q_raw_rad": raw.tolist(), "tcp_base_m": zero},
                {"arm": "rear", "q_raw_rad": [0.]*6, "tcp_base_m": zero}]
        with patch("tools.check_piper_dh.Piper") as driver:
            rows = inspect("piper", samples=data)
            left = rows["left"]["tcp_position_error"]
            rear = rows["rear"]["tcp_position_error"]
            self.assertLess(left["with_offsets"]["max_mm"], 1e-9)
            self.assertGreater(left["without_offsets"]["median_mm"], 1.)
            self.assertLess(rear["without_offsets"]["p90_mm"], 1e-9)
            self.assertGreater(rear["with_offsets"]["median_mm"], 1.)
            for invalid in ([], [dict(data[0], arm="unknown")], [dict(data[0], tcp_base_m=[np.nan]*3)]):
                with self.assertRaises(ValueError):
                    inspect("piper", samples=invalid)
            driver.assert_not_called()

    def test_diagnostic_never_opens_can_by_default(self):
        for version, expected in [("S-V1.6-2", 0), ("S-V1.6-3", 1), ("1.9-1", 1),
                                  ("S-V1.9-1", 1), ("?", None), (None, None)]:
            self.assertEqual(firmware_model(version), expected)
        with patch("tools.check_piper_dh.Piper") as driver:
            self.assertEqual(set(inspect("piper")), {"left", "rear"})
            driver.assert_not_called()
            driver.return_value.bus.GetPiperFirmwareVersion.side_effect = [-0x4AF, "S-V1.", "S-V1.6-2"]
            report = inspect("piper", "operator", True)[self.config["aliases"]["operator"]]
            self.assertEqual(report["firmware_nominal_dh_is_offset"], 0)
            self.assertTrue(report["configured_model_matches_firmware"])
            self.assertFalse(report["same_nominal_model"])
            driver.return_value.close.assert_called_once_with()
            driver.return_value.bus.EnableArm.assert_not_called()
