"""Optional MuJoCo integration tests. They run entirely in an offscreen simulator."""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from harness.adapters.mujoco import Mujoco


@unittest.skipUnless(find_spec("mujoco"), "MuJoCo is optional")
class TestMujoco(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((Path(__file__).parents[2] / "configs/mujoco.json").read_text())

    def scene(self):
        sim = Mujoco(self.cfg, {})
        self.addCleanup(sim.close)
        return sim

    def test_rgbd_measurement_and_exposure(self):
        from harness.perception.vision import measure_region

        self.cfg["devices"].append({"id": "wrist", "kind": "camera", "mounted_on": "left"})
        m = self.scene()
        frame = m.call("fixed", "capture")
        wrist = m.call("wrist", "capture")
        self.assertEqual(frame["sync_id"], wrist["sync_id"])
        self.assertEqual(frame["rgb"].shape, (240, 320, 3))
        self.assertEqual(frame["depth"].shape, (240, 320))
        region = measure_region(frame, [150, 0, 0], [255, 100, 100])
        self.assertFalse(region["gaps"])
        self.assertAlmostEqual(region["median_m"], .9, places=3)
        np.testing.assert_allclose(region["point_world_m"], [.38, -.17, .05], atol=.003)
        fixture = measure_region(frame, [0, 0, 150], [100, 100, 255])
        self.assertAlmostEqual(fixture["median_m"], .914, places=3)
        m.call("left", "move_j", q_rad=[.2, 0, 0, 0, 0, 0])
        moved = m.call("wrist", "capture")
        self.assertNotEqual(wrist["sync_id"], moved["sync_id"])
        self.assertNotEqual(wrist["frame_id"], moved["frame_id"])
        self.assertFalse(np.allclose(wrist["T_world_camera"], moved["T_world_camera"]))

    def test_two_arms_free_joint_and_different_dimensions(self):
        self.cfg["devices"].insert(0, {"id": "arm_b", "kind": "arm", "dof": 7,
                                       "pos": [0, .38, 0], "gripper": False})
        m = self.scene()
        joint = m.model.joint("left_j1")
        self.assertNotEqual(joint.qposadr[0], joint.dofadr[0])
        self.assertNotEqual(joint.qposadr[0], m.model.actuator("left_j1").id)
        target = [-.1, .08, .05, .1, -.07, .1, .03]
        m.call("arm_b", "move_j", q_rad=target)
        m.call("left", "set_gripper_width", width_m=.04)
        np.testing.assert_allclose(m.call("arm_b", "get_joints")["q_rad"], target, atol=.001)
        np.testing.assert_allclose(m.call("left", "get_joints")["q_rad"], [0]*6, atol=.001)
        self.assertEqual(len(m.call("arm_b", "get_joint_velocities")["qd_rad_s"]), 7)
        self.assertAlmostEqual(m.call("left", "get_gripper_feedback")["width_m"], .04, places=4)
        base = m.call("arm_b", "get_end_pose")["T_world_base"]
        self.assertAlmostEqual(base[1][3], .38)

    def test_enable_and_wrist_to_tcp_transform(self):
        self.cfg["devices"].append({"id": "left_wrist", "kind": "camera", "mounted_on": "left"})
        m = self.scene()
        enable = m.call("left", "enable_arm")
        self.assertEqual(enable["state"], "COMPLETED")
        self.assertTrue(enable["already_enabled"])
        mount = m.camera_mount("left_wrist")
        self.assertFalse(m.renderers)
        m.call("left", "move_j", q_rad=[.1, -.1, .1, .1, -.1, .1])
        np.testing.assert_allclose(m.camera_mount("left_wrist"), mount, atol=1e-10)
        optical = np.asarray(m.call("left_wrist", "capture")["T_world_camera"])
        pose = m.call("left", "get_end_pose")
        world_tcp = np.asarray(pose["T_world_base"]) @ pose["T_base_tcp"]
        np.testing.assert_allclose(optical @ mount, world_tcp, atol=1e-10)

    def test_cartesian_reference_in_rotated_base(self):
        self.cfg["devices"][0].update(pos=[.25, -.4, 0], quat=[1, 0, 0, 1])
        m = self.scene()
        pose = m.call("left", "get_end_pose")
        target = np.asarray(pose["T_base_tcp"])
        self.assertAlmostEqual(target[0, 3], .36)
        self.assertAlmostEqual(pose["T_base_link6"][2][3] - target[2, 3], .07)
        target[2, 3] += .02
        action = m.call("left", "move_l", T_base_tcp=target.tolist())
        self.assertEqual(action["state"], "COMPLETED")
        np.testing.assert_allclose(action["observed"]["T_base_tcp"], target, atol=.001)

    def test_restart_from_json_in_another_process(self):
        source = self.scene()
        source.call("left", "set_gripper_width", width_m=.03)
        source.call("left", "move_j", q_rad=[.1, .05, -.1, .15, .1, -.03],
                    trajectory_steps=30, settle_steps=1)
        state = source.snapshot()
        self.assertTrue({"time", "qpos", "qvel", "act", "ctrl", "warmstart"} <= state.keys())
        self.assertGreater(np.linalg.norm(state["qvel"]), 0)
        payload = json.dumps([self.cfg, state], allow_nan=False)
        child = subprocess.run(
            [sys.executable, "-c", """
import json, sys
from harness.adapters.mujoco import Mujoco
config, state = json.load(sys.stdin)
sim = Mujoco(config, {})
sim.restore(state)
before = sim.snapshot()
pose = sim.call('left', 'get_end_pose')
sim.mj.mj_step(sim.model, sim.data, nstep=50)
print(json.dumps([before, pose, sim.snapshot()], allow_nan=False))
sim.close()
"""], cwd=Path(__file__).parents[2], input=payload, text=True,
            stdout=subprocess.PIPE, check=True)
        restored, pose, continued = json.loads(child.stdout)
        self.assertEqual(restored, state)
        np.testing.assert_allclose(pose["T_base_tcp"], source.call("left", "get_end_pose")["T_base_tcp"])
        source.mj.mj_step(source.model, source.data, nstep=50)
        for field, values in source.snapshot().items():
            np.testing.assert_allclose(continued[field], values, atol=1e-12, err_msg=field)

    def test_resume_after_failed_wrist_capture_without_repeating_view_motion(self):
        from harness.runtime.cell import Workcell
        from harness.runtime.journal import Journal
        from harness.runtime.session import ToolSession

        self.cfg["devices"].append({"id": "wrist", "kind": "camera", "mounted_on": "left"})
        original = self.scene()
        goal = np.array(original.call("wrist", "capture")["T_world_camera"])
        goal[2, 3] += .02
        journal = Journal(":memory:")
        self.addCleanup(journal.close)
        session = ToolSession(Workcell(self.cfg, backend=original), journal=journal)
        with patch.object(original, "_capture", side_effect=RuntimeError("camera offline")):
            paused = session.run_task({
                "goal": "Capture a wrist image after the motion.",
                "steps": [
                    {"tool": "adjust_view", "args": {"camera": "wrist", "T_base_camera": goal.tolist()}},
                    {"tool": "capture_after_move", "args": {"camera": "wrist", "receipt": "$adjust_view"}}
                ],
                "verification": {"id": "near", "value": "$capture_after_move.frame.T_world_camera",
                                 "target": goal.tolist(), "atol": .001}
            })
        self.assertEqual(paused.status, "WAITING_INPUT", paused.reason)
        self.assertEqual(len(paused.actions), 1)
        resumed = self.scene()
        next_session = ToolSession(Workcell(self.cfg, backend=resumed), journal=journal)
        done = next_session.resume(paused.job_id)
        self.assertEqual(done.status, "SUCCEEDED", done.reason)
        self.assertEqual(done.actions, paused.actions)
        self.assertEqual(original.data.time, resumed.data.time)

    def test_no_arm(self):
        self.cfg["devices"] = self.cfg["devices"][1:]
        m = self.scene()
        self.assertEqual(m.model.nu, 0)
        self.assertEqual(m.call("fixed", "capture")["camera"], "fixed")

    def test_user_mjcf_reordered_actuators(self):
        xml = """<mujoco>
          <worldbody>
            <body name="floor">
              <body><joint name="one" damping="2" armature=".02"/>
                <geom type="sphere" size=".02"/>
                <body pos="0 0 .072">
                  <joint name="two" damping="2" armature=".02"/>
                  <geom type="sphere" size=".02"/>
                  <site name="tool" pos="0 0 .1"/><site name="plate"/>
                </body>
              </body>
            </body>
          </worldbody>
          <actuator>
            <position name="drive_b" joint="two" kp="100"/>
            <position name="drive_a" joint="one" kp="100"/>
          </actuator>
        </mujoco>"""
        with TemporaryDirectory() as directory:
            Path(directory, "custom.xml").write_text(xml)
            self.cfg.update(directory=directory, model_path="custom.xml", devices=[{
                "id": "custom", "kind": "arm", "dof": 2, "base": "floor",
                "joints": ["one", "two"], "actuators": ["drive_a", "drive_b"],
                "flange": "plate", "tcp": "tool"
            }])
            m = self.scene()
            m.call("custom", "move_j", q_rad=[.2, -.1])
            np.testing.assert_allclose(m.call("custom", "get_joints")["q_rad"],
                                       [.2, -.1], atol=.001)
            np.testing.assert_allclose(m.data.ctrl, [-.1, .2])


if __name__ == "__main__":
    unittest.main()
