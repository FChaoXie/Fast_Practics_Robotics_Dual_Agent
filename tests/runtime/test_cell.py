"""Workcell and calibration regressions. No physical backend is opened."""
import unittest
from unittest.mock import Mock, call

import numpy as np
from numpy.testing import assert_allclose

from harness.runtime.cell import Frames, Inventory, Workcell, read_cell


class InventoryTests(unittest.TestCase):
    def test_execution_profile_separates_shared_lock_configurations(self):
        backend = Mock()
        dual = Workcell(*read_cell("piper"), backend=backend)
        single = Workcell(*read_cell("piper_left"), backend=backend)
        self.assertEqual(dual.id, single.id)
        saved = dual.execution_profile()
        self.assertNotEqual(saved["fingerprint"], single.execution_profile()["fingerprint"])
        self.assertEqual(saved, Workcell(*read_cell("piper"), backend=backend).execution_profile())
        self.assertNotEqual(saved, Workcell(*read_cell("piper"), backend=object()).execution_profile())
        self.assertEqual(saved["roles"], {"operator": "rear", "observer": "left"})
        dual.inventory.aliases.update(operator="left", observer="rear")
        self.assertNotEqual(saved["fingerprint"], dual.execution_profile()["fingerprint"])
        dual.inventory.aliases.update(saved["roles"])
        self.assertEqual(saved, dual.execution_profile())
        dual.config["devices"][0]["can_name"] = "mock"
        self.assertNotEqual(saved, dual.execution_profile())
        del dual.config["devices"][0]["can_name"]
        dual.inventory.devices["rear"]["speed_percent"] = 15
        self.assertNotEqual(saved["fingerprint"], dual.execution_profile()["fingerprint"])
        backend.call.assert_not_called()

    def test_piper_defaults_follow_roles_even_when_device_order_changes(self):
        config, calibration = read_cell("piper")
        self.assertIs(config["allow_image_upload"], True)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                devices = config["devices"][::-1] if reverse else config["devices"]
                inventory = Inventory(dict(config, devices=devices), calibration)
                self.assertEqual(inventory.choose("arm"), "rear")
                self.assertEqual(inventory.choose("arm", gripper=True), "rear")
                self.assertEqual(inventory.choose("arm", "operator"), "rear")
                self.assertEqual(inventory.choose("arm", "observer"), "left")
                self.assertEqual(inventory.choose("arm", "left"), "left")
                arm = {"kind": "arm"}
                self.assertEqual(inventory.bind({"operator": arm, "observer": arm}),
                                 {"operator": "rear", "observer": "left"})
                self.assertEqual(inventory.bind({"worker": arm}), {"worker": "rear"})
                self.assertEqual(inventory.bind({"worker": arm, "operator": arm}),
                                 {"worker": "left", "operator": "rear"})
                self.assertEqual(inventory.bind({"operator": "left", "observer": "rear"}),
                                 {"operator": "left", "observer": "rear"})

    def test_role_preferences_allow_constraints_and_backtracking(self):
        station = {"devices": [{"kind": "arm", "id": "a", "gripper": False},
                               {"kind": "arm", "id": "b", "gripper": True}]}
        inventory = Inventory(station, {})
        self.assertEqual(inventory.choose("arm"), "a")
        self.assertEqual(inventory.bind({"worker": {"kind": "arm"}}), {"worker": "a"})
        station["aliases"] = {"operator": "b", "observer": "a"}
        inventory = Inventory(station, {})
        self.assertEqual(inventory.choose("arm", gripper=False), "a")
        self.assertEqual(inventory.bind({"operator": {"kind": "arm"}, "holder": {"kind": "arm", "gripper": True}}),
                         {"operator": "a", "holder": "b"})
        self.assertEqual(inventory.bind({"operator": {"kind": "arm", "id": "a"}}), {"operator": "a"})
        self.assertEqual(inventory.bind({"observer": {"kind": "arm", "gripper": True}}), {"observer": "b"})
        single = Inventory(*read_cell("piper_left"))
        self.assertEqual(single.choose("arm"), "left")
        self.assertEqual(single.bind({"worker": {"kind": "arm"}}), {"worker": "left"})

    def test_calibrated_aliases_do_not_depend_on_device_order(self):
        config, calibration = read_cell("piper")
        config["devices"].reverse()
        inventory = Inventory(config, calibration)
        self.assertEqual(inventory.bind({"worker": "operator", "viewer": "observer"}),
                         {"worker": config["aliases"]["operator"], "viewer": config["aliases"]["observer"]})
        self.assertEqual(inventory.choose("arm", "piper_new"), "left")
        self.assertEqual(inventory.choose("arm", "piper_old"), "rear")
        for arm, alias, serial in [("left", "gemini305_2", "CV2B9610000F"),
                                   ("rear", "gemini305", "CV2B9610004M")]:
            wrist = inventory.choose("camera", alias)
            self.assertEqual(wrist, f"{arm}_wrist")
            self.assertEqual(inventory.devices[arm]["wrist_camera"], wrist)
            self.assertEqual(inventory.candidates("camera", mounted_on=arm), [wrist])
            self.assertEqual(inventory.devices[wrist]["serial"], serial)
            self.assertEqual(inventory.devices[wrist]["K"], calibration["cameras"][wrist]["K"])
            self.assertEqual(len(inventory.devices[wrist]["D"]), 8)
        self.assertEqual(inventory.choose("camera", "d435i"), "fixed")

    def test_heterogeneous_assignment_requires_backtracking(self):
        inventory = Inventory({"devices": [
            {"id": "a", "kind": "arm", "dof": 6, "gripper": True},
            {"id": "b", "kind": "arm", "dof": 7, "gripper": True},
            {"id": "c", "kind": "arm", "dof": 6, "gripper": False},
            {"id": "eye", "kind": "camera", "mounted_on": "b"},
        ]}, {})
        # Assigning 'a' to the holder leaves only 'c' for both six-axis roles.
        binding = inventory.bind({
            "holder": {"kind": "arm", "gripper": True},
            "first": {"kind": "arm", "dof": 6},
            "second": {"kind": "arm", "dof": 6},
            "sensor": {"kind": "camera", "mounted_on": "b"},
        })
        self.assertEqual(next(iter(binding)), "sensor")  # only one candidate
        self.assertEqual(binding["holder"], "b")
        self.assertEqual({binding["first"], binding["second"]}, {"a", "c"})
        self.assertEqual(binding["sensor"], "eye")

    def test_exclusivity_applies_only_within_a_phase(self):
        inventory = Inventory({"devices": [{"id": "one", "kind": "arm"}]}, {})
        with self.assertRaises(LookupError):
            inventory.bind({"holder": "one", "worker": {"kind": "arm"}})
        for role in ("worker", "holder"):
            self.assertEqual(inventory.bind({role: {"kind": "arm"}}), {role: "one"})

    def test_no_arm_needed_for_replay(self):
        with Workcell(*read_cell("replay")) as cell:
            self.assertEqual(cell.inventory.candidates("arm"), [])
            sensor = cell.inventory.bind({"view": {"kind": "camera"}})["view"]
            frame = cell.capture(sensor)
            self.assertEqual(frame["camera"], sensor)
            self.assertEqual(frame["depth"].shape, frame["rgb"].shape[:2])
            with self.assertRaises(LookupError):
                cell.inventory.choose("arm")


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.config, self.cal = read_cell("piper")
        self.graph = Frames(self.config, self.cal)
        self.raw = {k: np.array(v) for k, v in self.cal["transforms_m"].items()}

    def test_direct_inverse_and_chained_fixed_camera_paths(self):
        left_from_rear = self.raw["T_left_base_rear_base"]
        left_from_fixed = self.raw["T_left_base_fixed"]
        rear_from_fixed = self.raw["T_rear_base_fixed"]
        assert_allclose(self.graph.lookup("world", "left_base"), np.eye(4))
        assert_allclose(self.graph.lookup("world", "rear_base"), left_from_rear)
        assert_allclose(self.graph.lookup("rear_base", "left_base"), np.linalg.inv(left_from_rear))
        assert_allclose(self.graph.lookup("world", "fixed"), left_from_fixed)
        assert_allclose(self.graph.lookup("rear_base", "fixed"), rear_from_fixed)
        xyz = np.array([.011, -.032, .48, 1.])
        assert_allclose(left_from_rear @ rear_from_fixed @ xyz, left_from_fixed @ xyz)
        # Drop a redundant edge in a copy to require the two-hop route.
        reduced = dict(self.raw)
        del reduced["T_left_base_fixed"]
        graph = Frames(self.config, dict(self.cal, transforms_m=reduced))
        assert_allclose(graph.lookup("world", "fixed"), left_from_fixed)

    def test_flange_and_tcp_extrinsics_apply_the_offset_exactly_once(self):
        flange_from_tcp = np.eye(4)
        flange_from_tcp[2, 3] = .1425
        # Local Z points along base X, so adding to base Z would also be detected.
        base_from_flange = np.array([[0., 0., 1., .2], [0., 1., 0., -.1],
                                     [-1., 0., 0., .3], [0., 0., 0., 1.]])
        base_from_tcp = base_from_flange @ flange_from_tcp
        for arm in ("left", "rear"):
            with self.subTest(arm=arm):
                wrist = f"{arm}_wrist"
                flange_from_eye = self.raw[f"T_{arm}_link6_{wrist}"]
                tcp_from_eye = self.raw[f"T_{arm}_tcp_{wrist}"]
                assert_allclose(self.graph.lookup(f"{arm}_link6", f"{arm}_tcp"),
                                flange_from_tcp, atol=1e-14)
                assert_allclose(flange_from_tcp @ tcp_from_eye, flange_from_eye)
                expected = base_from_flange @ flange_from_eye
                for feedback in [{"T_base_link6": base_from_flange}, {"T_base_tcp": base_from_tcp},
                                 {"T_base_link6": base_from_flange, "T_base_tcp": base_from_tcp}]:
                    pose = self.graph.lookup(f"{arm}_base", wrist, poses={arm: feedback})
                    assert_allclose(pose, expected, atol=1e-14)

    def test_cross_wrist_pose_is_local_to_the_observation(self):
        left = np.eye(4)
        left[:3, 3] = [.21, .17, .12]
        rear = np.eye(4)
        rear[:3, 3] = [.18, -.09, .28]
        poses = {"left": {"T_base_tcp": left}, "rear": {"T_base_link6": rear}}
        world_from_left = left @ self.raw["T_left_tcp_left_wrist"]
        world_from_rear = (self.raw["T_left_base_rear_base"] @ rear
                           @ self.raw["T_rear_link6_rear_wrist"])
        measured = self.graph.lookup("left_wrist", "rear_wrist", poses=poses)
        assert_allclose(measured, np.linalg.inv(world_from_left) @ world_from_rear)
        assert_allclose(self.graph.lookup("world", "rear_wrist", poses=poses), world_from_rear)
        rear[0, 3] += .05
        updated = self.graph.lookup("world", "rear_wrist", poses=poses)
        assert_allclose(updated[:3, 3] - world_from_rear[:3, 3],
                        self.raw["T_left_base_rear_base"][:3, 0] * .05)
        with self.assertRaises(LookupError):
            self.graph.lookup("world", "rear_wrist")

    def test_explicit_exposure_pose_and_backend_lifecycle(self):
        backend = Mock()
        exposure = np.eye(4)
        exposure[:3, 3] = [1., 2., 3.]
        backend.call.side_effect = [{"frame_id": "a"}, {"frame_id": "b"},
                                    {"frame_id": "c", "T_world_camera": exposure}]
        with Workcell(self.config, self.cal, backend=backend) as cell:
            fixed = cell.capture("d435i")
            assert_allclose(fixed["T_world_camera"], self.raw["T_left_base_fixed"])
            self.assertEqual(fixed["calibration_version"], cell.revision)
            wrist = cell.capture("gemini305_2")
            self.assertNotIn("T_world_camera", wrist)
            observed = cell.capture("gemini305")
            assert_allclose(cell.frames.lookup("world", "rear_wrist", frame=observed), exposure)
            with self.assertRaises(LookupError):
                cell.frames.lookup("world", "rear_wrist")
            self.assertEqual(backend.call.call_args_list, [
                call("fixed", "capture"), call("left_wrist", "capture"), call("rear_wrist", "capture")
            ])
        backend.close.assert_called_once_with()

    def test_dynamic_mount_on_a_new_model(self):
        graph = Frames({}, {})
        world_from_base = np.eye(4)
        world_from_base[0, 3] = .7
        base_from_tcp = np.eye(4)
        base_from_tcp[1, 3] = .33
        poses = {"arm_7": {"T_world_base": world_from_base, "T_base_tcp": base_from_tcp}}
        assert_allclose(graph.lookup("world", "arm_7_tcp", poses=poses), world_from_base @ base_from_tcp)


if __name__ == "__main__":
    unittest.main()


class FileInputTests(unittest.TestCase):
    def test_short_name_and_path(self):
        from harness.runtime.cell import ROOT
        self.assertEqual(read_cell("piper"), read_cell("piper.json"))
        self.assertEqual(read_cell("piper"), read_cell(ROOT / "configs/piper.json"))

    def test_explain_missing_field_or_duplicate_id(self):
        from pathlib import Path
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text('{"platform":"sim"}')
            with self.assertRaisesRegex(ValueError, "workcell_id, devices"):
                read_cell(path)
            path.write_text(json.dumps({"platform":"sim", "workcell_id":"duplicate",
                                        "devices":[{"kind":"camera", "id":"fixed"}]*2}))
            with self.assertRaisesRegex(ValueError, "fixed"):
                read_cell(path)
