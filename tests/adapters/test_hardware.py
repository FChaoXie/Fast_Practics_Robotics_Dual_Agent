"""Offline device contract tests. No vendor packages or hardware are used."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from harness.adapters.hardware import Hardware, NotSent, _can_name
from harness.runtime.cell import read_cell


class HardwareTests(unittest.TestCase):
    def setUp(self):
        config, self.cal = read_cell("piper")
        self.config = config
        self.arm = next(dev for dev in config["devices"] if dev["id"] == "left")
        self.arm["can_name"] = "mockCAN"
        self.sdk = Mock()
        self.bus = self.sdk.C_PiperInterface_V2.return_value
        self.rs, self.ob = Mock(), Mock()
        modules = patch.dict("sys.modules", piper_sdk=self.sdk,
                             pyrealsense2=self.rs, pyorbbecsdk=self.ob)
        modules.start()
        self.addCleanup(modules.stop)
        self.hw = Hardware(config, self.cal)
        self.addCleanup(self.hw.close)

    def test_serial_is_an_adapter_not_an_arm_or_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for interface, name in [("can0", "rear"), ("piper2", "left")]:
                dev = root / interface / "device"
                dev.mkdir(parents=True)
                (dev / "serial").write_text(self.cal["arms"][name]["usb_can_serial"] + "\n")
            self.assertEqual(_can_name(self.cal["arms"]["left"]["usb_can_serial"], root), "piper2")
            with self.assertRaises(LookupError):
                _can_name("different", root)

    def test_usb_can_resolution_excludes_other_interfaces_and_rejects_ambiguity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, kind in (("eth0", "1"), ("can0", "280"), ("can1", "280")):
                dev = root / name / "device"
                dev.mkdir(parents=True)
                (dev / "serial").write_text("same")
                (dev.parent / "type").write_text(kind)
            with self.assertRaisesRegex(LookupError, "Ambiguous"):
                _can_name("same", root)
            (root / "can0" / "device" / "serial").write_text("other")
            self.assertEqual(_can_name("same", root), "can1")

    def test_stop_only_requests_stop_no_reset_or_enable(self):
        receipt = self.hw.call("left", "stop_motion")
        self.bus.EmergencyStop.assert_called_once_with(1)
        self.bus.ResetPiper.assert_not_called()
        self.bus.EnableArm.assert_not_called()
        self.bus.MotionCtrl_2.assert_not_called()
        self.assertEqual(receipt["state"], "IN_FLIGHT")
        self.assertFalse(receipt["delivery_confirmed"])
        self.bus.EmergencyStop.side_effect = OSError("lost CAN")
        with self.assertRaises(OSError):
            self.hw.call("left", "stop_motion")

    def test_stop_receipt_requires_reconciliation_before_software_unlock(self):
        from harness import Journal, ToolSession, Workcell
        from harness.runtime.journal import MotionLocked, Unresolved

        db = Journal(":memory:")
        self.addCleanup(db.close)
        with Workcell(self.config, self.cal, backend=self.hw) as cell:
            call = ToolSession(cell, journal=db).call_tool
            stop = call("stop_motion", arm="left")
            receipt = stop["receipts"]["left"]
            self.assertEqual(receipt["state"], "IN_FLIGHT")
            self.assertFalse(stop["physical_stop_confirmed"])
            with self.assertRaises(Unresolved):
                db.unlock_motion(cell.id, stop["lock_id"], "operator", "attempt")
            db.reconcile(receipt["action_id"], "COMPLETED", "operator", "controller log")
            with self.assertRaises(MotionLocked):
                call("enable_arm", arm="left")
            db.unlock_motion(cell.id, stop["lock_id"], "operator", "site verified")
            self.assertIsNone(db.motion_lock(cell.id))
            self.bus.EmergencyStop.assert_called_once_with(1)
            self.bus.ResetPiper.assert_not_called()
            self.bus.EnableArm.assert_not_called()

    def test_unencodable_targets_rejected_before_first_write(self):
        for op, options in (
            ("move_j", dict(q_rad=[float("nan")] * 6, speed_percent=10)),
            ("move_j", dict(q_rad=[0.] * 6, speed_percent=2.1)),
            ("move_j", dict(q_rad=[0.] * 6, speed_percent=101)),
            ("move_j", dict(q_rad=[0.] * 6, speed_percent=True)),
            ("move_j", dict(q_rad=[0.] * 6, speed=10)),
            ("move_l", dict(T_base_tcp=np.eye(4), speed_percent=10, nearby={})),
            ("move_l", dict(T_base_tcp=np.diag([1, 1, -1, 1]), speed_percent=10)),
            ("move_l", dict(T_base_tcp=np.zeros((4, 4)), speed_percent=10)),
            ("set_gripper_width", dict(width_m=-.001, effort_nm=.1)),
            ("set_gripper_width", dict(width_m=.001, effort_nm=5.01)),
        ):
            with self.subTest(operation=op), self.assertRaises(NotSent):
                self.hw.call("left", op, **options)
        self.bus.MotionCtrl_2.assert_not_called()
        self.bus.GripperCtrl.assert_not_called()

    def test_joint_roundtrip_lazy_device_cache(self):
        self.sdk.C_PiperInterface_V2.assert_not_called()
        values = [-500, 2000, -3100, 4000, -53000, 60000]
        self.bus.GetArmJointMsgs.return_value = NS(
            joint_state=NS(**{f"joint_{i}": n for i, n in enumerate(values, 1)}), time_stamp=1)
        q = self.hw.call("left", "get_joints")["q_rad"]
        offsets = self.cal["joint_offset_deg"]["left"]
        np.testing.assert_allclose(np.rad2deg(q), np.asarray(values) / 1000 + offsets)
        receipt = self.hw.call("left", "move_j", q_rad=q, speed_percent=17)
        self.assertEqual(receipt["state"], "IN_FLIGHT")
        self.bus.MotionCtrl_2.assert_called_once_with(1, 1, 17, 0)
        self.bus.JointCtrl.assert_called_once_with(*values)
        self.sdk.C_PiperInterface_V2.assert_called_once_with(can_name="mockCAN", dh_is_offset=1)
        self.bus.ConnectPort.assert_called_once_with()
        self.bus.EnableArm.assert_not_called()
        self.hw.close()
        self.hw.close()
        self.bus.DisconnectPort.assert_called_once_with()

    def test_already_corrected_and_no_fake_first_feedback(self):
        self.arm["joint_coordinates"] = "corrected"
        self.bus.GetArmJointMsgs.return_value = NS(time_stamp=0)
        with self.assertRaises(LookupError):
            self.hw.call("left", "get_joints")
        self.arm["speed_percent"] = 27
        self.hw.call("left", "move_j", q_rad=np.zeros(6))
        self.bus.JointCtrl.assert_called_once_with(*([0] * 6))

    def test_feedback_units_and_enable(self):
        self.bus.GetArmHighSpdInfoMsgs.return_value = NS(
            time_stamp=24, **{f"motor_{i}": NS(motor_speed=-100 * i) for i in range(1, 7)})
        velocities = self.hw.call("left", "get_joint_velocities")["qd_rad_s"]
        np.testing.assert_allclose(velocities, -np.arange(1, 7) / 10)
        self.bus.GetArmGripperMsgs.return_value = NS(
            time_stamp=25, gripper_state=NS(grippers_angle=15000, grippers_effort=860))
        info = self.hw.call("left", "get_gripper_feedback")
        self.assertEqual((info["width_m"], info["effort_nm"]), (0.015, 0.86))
        self.hw.call("left", "set_gripper_width", width_m=0.015, effort_nm=0.86)
        self.bus.GripperCtrl.assert_called_once_with(15000, 860, 1, 0)
        receipt = self.hw.call("left", "enable_arm")
        self.assertEqual(receipt["state"], "IN_FLIGHT")
        self.bus.EnableArm.assert_called_once_with(7)

    def test_tcp_mount_follows_local_z_and_roundtrips(self):
        self.bus.GetArmEndPoseMsgs.return_value = NS(
            time_stamp=25, end_pose=NS(X_axis=200000, Y_axis=-11000, Z_axis=123000,
                                      RX_axis=90000, RY_axis=0, RZ_axis=0))
        pose = self.hw.call("left", "get_end_pose")
        np.testing.assert_allclose(np.array(pose["T_base_link6"])[:3, 3], [.2, -.011, .123])
        np.testing.assert_allclose(np.array(pose["T_base_tcp"])[:3, 3], [.2, -.1535, .123])
        self.hw.call("left", "move_l", T_base_tcp=pose["T_base_tcp"], speed_percent=21)
        self.bus.MotionCtrl_2.assert_called_once_with(1, 2, 21, 0)
        self.bus.EndPoseCtrl.assert_called_once_with(200000, -11000, 123000, 90000, 0, 0)
        self.arm["pose_frame"] = "tcp"
        pose = self.hw.call("left", "get_end_pose")
        np.testing.assert_allclose(np.array(pose["T_base_tcp"])[:3, 3], [.2, -.011, .123])

    def test_dispatch_boundary_is_distinct_from_setup(self):
        self.arm.pop("speed_percent", None)  # A custom device without a station default.
        with self.assertRaises(NotSent):
            self.hw.call("left", "move_j", q_rad=np.zeros(6))
        self.bus.MotionCtrl_2.assert_not_called()
        self.bus.JointCtrl.side_effect = OSError("lost bus")
        with self.assertRaises(OSError):
            self.hw.call("left", "move_j", q_rad=np.zeros(6), speed_percent=42)
        self.bus.JointCtrl.assert_called_once()
        failure = Hardware(self.config, self.cal, factories={"piper": Mock(side_effect=OSError())})
        with self.assertRaises(NotSent):
            failure.call("left", "enable_arm")

    def test_realsense_alignment_and_frame_ownership(self):
        frames = self.rs.align.return_value.process.return_value
        data = np.array([[[50, 25, 90]]], dtype=np.uint8)
        frames.get_color_frame.return_value.get_data.return_value = data
        depth = frames.get_depth_frame.return_value
        depth.get_data.return_value = np.array([[200]], dtype=np.uint16)
        depth.get_units.return_value = 0.002
        first = self.hw.call("fixed", "capture")
        data[:] = 0
        second = self.hw.call("fixed", "capture")
        self.assertNotEqual(first["frame_id"], second["frame_id"])
        self.assertEqual(first["rgb"].tolist(), [[[50, 25, 90]]])
        np.testing.assert_allclose(first["depth"], [[0.4]])
        self.assertEqual(first["K"], self.cal["cameras"]["fixed"]["K"])
        self.rs.config.return_value.enable_device.assert_called_once_with("337122072504")
        self.rs.align.assert_called_once_with(self.rs.stream.color)
        self.hw.close()
        self.rs.pipeline.return_value.stop.assert_called_once()
        self.sdk.C_PiperInterface_V2.assert_not_called()

    def test_orbbec_per_serial_and_fixed_optical_units(self):
        frames = self.ob.AlignFilter.return_value.process.return_value.as_frame_set.return_value
        color = frames.get_color_frame.return_value
        depth = frames.get_depth_frame.return_value
        for frame in [color, depth]:
            frame.get_height.return_value = 1
            frame.get_width.return_value = 2
        color.get_data.return_value = bytes([10, 20, 30, 40, 50, 60])
        depth.get_data.return_value = np.array([0, 800], dtype=np.uint16)
        depth.get_depth_scale.return_value = 0.5
        result = self.hw.call("left_wrist", "capture")
        self.assertEqual(result["rgb"].shape, (1, 2, 3))
        self.assertEqual(result["sync"], "unsynchronized")
        self.assertEqual(result["D"], self.cal["cameras"]["left_wrist"]["D"])
        np.testing.assert_allclose(result["depth"], [[0, 0.4]])
        devices = self.ob.Context.return_value.query_devices.return_value
        devices.get_device_by_serial_number.assert_called_once_with("CV2B9610000F")
        self.hw.call("rear_wrist", "capture")
        devices.get_device_by_serial_number.assert_called_with("CV2B9610004M")
        self.ob.AlignFilter.assert_called_with(align_to_stream=self.ob.OBStreamType.COLOR_STREAM)
        self.sdk.C_PiperInterface_V2.assert_not_called()
