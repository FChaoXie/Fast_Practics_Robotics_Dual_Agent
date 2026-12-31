"""Exercise both the portable motion API and old-plan argument forms on local fixtures."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np
from numpy.testing import assert_allclose

from tests.piper_fixture import read_test_cell
from harness import Journal, Workcell, ToolSession, build_catalog, read_cell
from harness.adapters.synthetic import Sim
from harness.perception.geometry import look_at


class MovementTools(TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.config, self.calibration = read_cell("sim")
        self.cell = Workcell(self.config, self.calibration)
        self.addCleanup(self.cell.backend.close)
        self.s = self.session(self.cell)
        self.call = self.s.call_tool

    def session(self, cell):
        catalog = build_catalog()
        return ToolSession(cell, journal=self.db, catalog=catalog)

    def test_look_at_geometry_does_not_dispatch(self):
        args = {"eye_m": [1., 2., .5], "target_m": [.7, 1., .4]}
        for name in ("look_at", "propose_view"):
            assert_allclose(self.call(name, **args), look_at(**args))
        self.assertFalse(self.s.resolve("propose_view")["writes"])
        self.assertTrue(self.s.resolve("look_at")["writes"])
        for effect in ("look_at", "propose_view", "aim_camera", "legacy_look_at"):
            matches = self.s.catalog.effect_providers(self.cell.inventory, effect=effect)["matches"]
            expected = {"look_at": "propose_view", "legacy_look_at": "look_at"}.get(effect, effect)
            self.assertEqual([row["name"] for row in matches], [expected])
        self.assertFalse(self.cell.backend.writes)

    def test_conflicting_motion_arguments_do_not_dispatch(self):
        T = np.eye(4)
        T2 = T.copy()
        T2[0, 3] = .001
        for name, kw in (
            ("move_j", dict(q_rad=[.1]*6, target=[-.1]*6)),
            ("move_j", dict(q=[.1]*6, target=[-.1]*6)),
            ("move_j", dict(q_rad=[0.]*6, T_base_tcp=T)),
            ("move_l", dict(T_base_tcp=T, q=[0.]*6)),
            ("set_gripper_width", dict(width_m=.1, width=.01)),
            ("enable_arm", dict(disable=True)),
            ("move_l", dict(T_base_tcp=T, base_T_tcp=T2)),
            ("move_relative", dict(delta_m=[0, 0, .1], delta=[0, 0, -.1])),
            ("rotate_relative", dict(rotvec_rad=[0, .1, 0], rotvec=[0, -.1, 0])),
            ("adjust_view", dict(camera="left_wrist", arm="rear", delta_rad=.1)),
            ("adjust_view", dict(camera="left_wrist", arm="rear", T_base_camera=T)),
            ("adjust_view", dict(camera="left_wrist", T_base_camera=T, delta_rad=.1)),
            ("aim_camera", dict(camera="left_wrist", arm="rear", xyz=[0., 0., .3])),
            ("look_at", dict(camera="left_wrist", arm="rear", xyz=[0., 0., .3])),
            ("look_at", dict(eye_m=[0., 0., 0.], target_m=[0., 0., .3], xyz=[.1, 0., .1])),
            ("move_j", dict(arm="fixed", q_rad=[0.]*6)),
        ):
            with self.subTest(name=name), self.assertRaises((ValueError, LookupError)):
                self.call(name, **kw)
            self.assertFalse(self.db.actions(self.s.active_job_id))
        self.assertFalse(self.cell.backend.writes)

    def test_equivalent_aliases_and_explicit_aim_camera(self):
        self.call("move_j", target={"q_rad": np.zeros(6)}, q_rad=[0]*6)
        self.assertTrue(self.s.resolve("aim_camera")["writes"])
        moved = self.call("aim_camera", camera="left_wrist", arm="operator", xyz=[.1, 0, .3])
        self.assertEqual((moved["arm"], moved["state"]), ("left", "COMPLETED"))
        self.assertEqual([entry[:2] for entry in self.cell.backend.writes], [("left", "move_j"), ("left", "move_l")])

    def test_stop_all_latches_new_writes_even_in_new_session(self):
        from harness.runtime.journal import MotionLocked

        out = self.call("stop_motion")
        self.assertEqual(out["status"], "latched")
        self.assertTrue(out["restart_required"])
        self.assertFalse(out["physical_stop_confirmed"])
        self.assertEqual(set(out["receipts"]), {"left", "rear"})
        self.assertEqual(len({r["action_id"] for r in out["receipts"].values()}), 2)
        self.assertEqual([r[:2] for r in self.cell.backend.writes],
                         [("left", "stop_motion"), ("rear", "stop_motion")])
        fresh = self.session(self.cell)
        for command, args in (("enable_arm", {}), ("move_relative", {"delta_m": [.01, 0, 0]}),
                              ("grip", {"width": .02})):
            with self.subTest(command=command), self.assertRaises(MotionLocked):
                fresh.call_tool(command, **args)
        self.assertEqual(fresh.call_tool("get_joints")["q_rad"], [0.] * 6)
        self.db.unlock_motion(self.cell.id, out["lock_id"], "operator", "inspected simulated arm")
        self.assertEqual(len(self.cell.backend.writes), 2)
        self.assertEqual(self.session(self.cell).call_tool("move_j", q_rad=[.1]*6)["state"], "COMPLETED")

    def test_stop_on_failed_first_arm_still_addresses_second(self):
        from harness.runtime.journal import Unresolved

        original = self.cell.backend.call
        def fault(arm, operation, **args):
            if arm == "left" and operation == "stop_motion":
                raise OSError("receipt lost")
            return original(arm, operation, **args)

        self.cell.backend.call = fault
        with self.assertRaises(Unresolved):
            self.call("stop_motion")
        self.assertEqual(self.cell.backend.writes, [("rear", "stop_motion", {})])
        self.assertIsNotNone(self.db.motion_lock(self.cell.id))

    def test_stop_validates_device_and_can_target_an_alias(self):
        with self.assertRaises(LookupError):
            self.call("stop_motion", arm="fixed")
        self.assertFalse(self.cell.backend.writes)
        out = self.call("stop_motion", arm="observer")
        self.assertEqual(list(out["receipts"]), ["rear"])
        self.assertEqual(self.cell.backend.writes, [("rear", "stop_motion", {})])

    @skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_mujoco_stop_holds_pose_without_integrating(self):
        with Workcell(*read_cell("mujoco_dual")) as cell:
            call = self.session(cell).call_tool
            call("move_j", arm="rear", q_rad=[.1]*7, trajectory_steps=8, settle_steps=1)
            before = call("get_joints", arm="rear")["q_rad"]
            now = cell.backend.data.time
            out = call("stop_motion")
            self.assertEqual(set(out["receipts"]), {"left", "rear"})
            self.assertEqual(cell.backend.data.time, now)
            assert_allclose(call("get_joints", arm="rear")["q_rad"], before)
            assert_allclose(call("get_joint_velocities", arm="rear")["qd_rad_s"], 0)

    def test_adjust_view_targets_first_joint_only(self):
        self.call("move_j", arm="observer", q=[.1] * 7)
        out = self.call("adjust_view", delta_rad=-.04, speed=.22)
        read = self.call("get_joints", arm="rear")
        assert_allclose(read["q_rad"], [.06] + [.1]*6)
        write = self.cell.backend.writes[-1]
        self.assertEqual(write[:2], ("rear", "move_j"))
        self.assertEqual(write[2]["speed"], .22)
        self.assertNotIn("speed_percent", write[2])
        self.assertEqual(out["state"], "COMPLETED")
        self.assertEqual(len(self.db.actions(out["job_id"])), 1)

    def test_legacy_targets_and_relative_motion(self):
        self.call("move_j", target=[.2]*6)
        assert_allclose(self.call("get_joints")["q_rad"], [.2]*6)
        for option in ("target", "base_T_tcp"):
            self.call("move_l", **{option: np.eye(4).tolist()})
            self.call("move_relative", delta=[.02,.01,0])
            self.call("rotate_relative", rotvec=[0,0,np.pi/2])
            actual = np.asarray(self.call("get_tcp"))
            assert_allclose(actual[:3, 3], [.02,.01,0])
            assert_allclose(actual[:3, 0], [0,1,0], atol=1e-12)

    def test_adjust_absolute_and_aim_from_current_eye(self):
        initial = np.eye(4)
        initial[:3, 3] = [.1, .02, .3]
        self.call("adjust_view", camera="left_wrist", T_base_camera=initial.tolist())
        target = [.1,.03,.3]
        result = self.call("look_at", xyz=target, camera="left_wrist")
        self.assertEqual(result["arm"], "left")
        after = np.asarray(self.call("get_tcp"))
        assert_allclose(after[:3, 3], initial[:3, 3])
        assert_allclose(after[:3, 2], [0,1,0], atol=1e-12)

    def test_aim_without_up_preserves_roll_and_rejects_ambiguous_directions(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.call("adjust_view", camera="left_wrist", T_base_camera=pose.tolist())
        out = self.call("look_at", camera="left_wrist", xyz=[0, 0, .25])
        assert_allclose(out["T_base_camera_goal"], pose, atol=1e-12)
        writes = len(self.cell.backend.writes)
        for target in ([0, 0, 0], [0, 0, -.25], [0, 0, np.nan]):
            with self.assertRaises(ValueError):
                self.call("look_at", camera="left_wrist", xyz=target)
        self.assertEqual(len(self.cell.backend.writes), writes)

    def test_single_wrist_binds_when_no_observer_alias(self):
        config, cal = read_cell("piper_left")
        config["platform"] = "sim"
        config.pop("motion_checks", None)  # Test camera transforms on ports without CAN telemetry.
        sim = Sim(config, cal)
        with Workcell(config, cal, backend=sim) as cell:
            call = self.session(cell).call_tool
            call("adjust_view", delta_rad=.01)
            call("adjust_view", T_base_camera=np.eye(4).tolist())
            out = call("look_at", xyz=[.2, .1, .25])
            self.assertEqual(out["camera"], "left_wrist")
            self.assertEqual([row[0] for row in sim.writes], ["left"] * 3)

    def test_dual_piper_calibrated_mount_without_sdk(self):
        config, cal = read_test_cell("piper")
        config["platform"] = "sim"
        config.pop("motion_checks", None)  # Test camera transforms on ports without CAN telemetry.
        sim = Sim(config, cal)
        # Provide the device port only, so camera extrinsics come from the real calibration.
        class Ports:
            call = sim.call
            close = sim.close

        with Workcell(config, cal, backend=Ports()) as cell:
            session = self.session(cell)
            target = np.array([.21,.04,.05])
            result = session.call_tool("look_at", xyz=target.tolist(), speed_percent=13)
            self.assertEqual(result["camera"], "rear_wrist")
            mount = np.asarray(cal["transforms_m"]["T_rear_tcp_rear_wrist"])
            rear = np.asarray(cal["transforms_m"]["T_left_base_rear_base"])
            after = rear @ session.call_tool("get_tcp", arm="rear") @ mount
            assert_allclose(after[:3, 3], (rear @ mount)[:3, 3], atol=1e-10)
            ray = target - after[:3, 3]
            assert_allclose(after[:3, 2], ray / np.linalg.norm(ray), atol=1e-10)
            self.assertEqual(sim.writes[0][2]["speed_percent"], 13)
            self.assertEqual(len(sim.writes), 1)

    def test_preview_read_only(self):
        target = np.eye(4)
        target[0,3] = .1
        pure = self.call("preview_motion", start=np.eye(4), end=target, samples=3)
        options = {"action": "move_l", "arm": "operator", "target": target, "samples": 3}
        motion = self.call("preview_motion", **options, speed=.02)
        assert_allclose(motion["path"], pure)
        self.assertAlmostEqual(motion["duration_s"], 5.)
        self.assertIsNone(self.call("preview_motion", **options)["duration_s"])
        joints = self.call("preview_motion", action="move_j", target=[.1]*6, speed=.25)
        self.assertAlmostEqual(joints["duration_s"], .4)
        self.assertEqual(joints["unit"], "rad")
        jaw = self.call("preview_motion", action="grip", target=.01, speed=.01)
        self.assertAlmostEqual(jaw["duration_s"], 3.)
        self.assertEqual(jaw["status"], "geometry_only")
        self.assertNotIn("contact_check", jaw)
        self.assertFalse(self.cell.backend.writes)

    @skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_preview_rollout_samples_contact_categories_without_mutating_scene(self):
        with Workcell(*read_cell("mujoco_dual")) as cell:
            call = self.session(cell).call_tool
            before, session = cell.backend.snapshot(), cell.backend.session_id
            for kind, q in (("environment", [0, 1, 0, 0, 0, 0]),
                            ("self", [0, 0, 2.9, 0, 0, 0]),
                            ("other_arm", [1.57, 0, 0, 0, 0, 0])):
                out = call("preview_motion", action="move_j", arm="operator", target=q, samples=3)
                self.assertEqual(out["status"], "mujoco_sampled")
                check = out["contact_check"]
                self.assertEqual(check["samples"], 381)
                self.assertEqual(len(out["path"]), 3)
                self.assertTrue(any(c["kind"] == kind and c["first_step"] > 0
                                    for c in check["contacts"]), check)
                self.assertEqual(cell.backend.snapshot(), before)
                self.assertEqual(cell.backend.session_id, session)
            self.assertFalse(any(self.db.actions(job["job_id"]) for job in self.db.jobs()))

    @skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_preview_includes_baseline_and_predicts_executed_gripper_and_tcp(self):
        with Workcell(*read_cell("mujoco")) as cell:
            call = self.session(cell).call_tool
            steps = dict(trajectory_steps=30, settle_steps=15)
            grip = call("preview_motion", action="grip", target=.02, **steps)["contact_check"]
            self.assertEqual(grip["samples"], 46)
            self.assertTrue(any(c["initial"] and c["finger_contact"] for c in grip["contacts"]))
            self.assertEqual(grip["new_pairs"], 0)
            self.assertEqual(cell.backend.data.time, 0)
            call("grip", width=.02, **steps)
            self.assertAlmostEqual(grip["predicted"]["width_m"], call("get_gripper"), places=12)
            pose = np.asarray(call("get_tcp"))
            pose[2, 3] += .005
            check = call("preview_motion", action="move_l", target=pose, **steps)["contact_check"]
            call("move_l", T_base_tcp=pose, **steps)
            assert_allclose(check["predicted"]["T_base_tcp"], call("get_tcp"), atol=1e-12)

    @skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_dual_mujoco_point_in_operator_base(self):
        with Workcell(*read_cell("mujoco_dual")) as cell:
            session = self.session(cell)
            pose = session.call_tool("get_end_pose", arm="rear")
            base = np.asarray(pose["T_world_base"])
            tcp = np.asarray(pose["T_base_tcp"])
            camera = base @ tcp @ np.linalg.inv(cell.backend.camera_mount("rear_wrist"))
            left = session.call_tool("get_end_pose", arm="left")
            initial = np.linalg.inv(left["T_world_base"]) @ camera
            point = initial @ [0, 0, .15, 1]
            result = session.call_tool("look_at", xyz=point[:3], up=-initial[:3, 1],
                                       trajectory_steps=20, settle_steps=20)
            self.assertEqual(result["camera"], "rear_wrist")
            self.assertEqual(result["state"], "COMPLETED")
            assert_allclose(base @ result["T_base_camera_goal"], camera, atol=1e-10)
