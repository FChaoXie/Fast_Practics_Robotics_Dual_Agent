"""No hardware, motor SDKs, vision services or network required."""
import inspect
import json
import struct
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from assembly.hardware import HardwareCell, ArmSpec
from assembly.piper_feedback import IDS, decode, discover, piper_cell
from assembly.ports import ArmState, Frame
from dual_agent.reasoning import ChatPlanner
from dual_agent.system import DualAgent
from dual_agent.tool_specs import SPECS
from dual_agent.toolmaking import ToolError
from tools.run_piper_real import inspect as inspect_cell


def records(stamp=1.0):
    batch = {i: (stamp, bytes(8)) for i in IDS}
    batch[0x2A1] = stamp, bytes([2, 0, 0, 2, 0, 0, 0, 0])
    batch[0x2A2] = stamp, struct.pack(">ii", 120000, -35000)
    batch[0x2A3] = stamp, struct.pack(">ii", 210000, 0)
    batch[0x2A4] = stamp, struct.pack(">ii", 0, 90000)
    batch[0x2A5] = stamp, struct.pack(">ii", 90000, -45000)
    batch[0x2A8] = stamp, struct.pack(">ihBB", 21000, -27, 64, 0)
    for i in range(0x261, 0x267):
        batch[i] = stamp, bytes([0, 0, 0, 0, 0, 64, 0, 0])
    return batch


class TestPiperProtocol(unittest.TestCase):
    def test_si_units_and_modes(self):
        old = records(.98)
        old[0x2A5] = .98, struct.pack(">ii", 89000, -45000)
        s = decode(records(), 1.001, old)
        np.testing.assert_allclose(s.q[:2], [np.pi/2, -np.pi/4])
        np.testing.assert_allclose(s.dq, [np.deg2rad(50), 0, 0, 0, 0, 0])
        self.assertEqual(s.dq_source, "finite_difference")
        np.testing.assert_allclose(s.base_T_end[:3, 3], [.12, -.035, .21])
        np.testing.assert_allclose(s.base_T_end[:3, 0], [0, 1, 0], atol=1e-8)
        self.assertIsNone(s.base_T_tcp)
        self.assertEqual(s.width, .021)
        self.assertEqual(s.gripper.torque_nm, -.027)
        self.assertEqual(s.status["ctrl_mode"], 2)
        self.assertTrue(s.status["enabled"])

    def test_no_invented_speed_or_width(self):
        data = records()
        data[0x2A8] = 1., struct.pack(">ihBB", 45000, 2, 64, 1)
        s = decode(data, 1., records(.999))
        self.assertIsNone(s.dq)
        self.assertIsNone(s.width)
        self.assertAlmostEqual(s.gripper.angle_rad, np.pi/4)
        data[0x2A8] = 1., struct.pack(">ihBB", 45000, 2, 65, 0)
        s = decode(data, 1.)
        self.assertIsNone(s.width)
        self.assertEqual(s.gripper.fault_bits, 1)
        data[0x2A8] = 1., struct.pack(">ihBB", 45000, 2, 64, 2)
        with self.assertRaises(ValueError):
            decode(data, 1.)

    def test_missing_stale_future_and_skew(self):
        for i in IDS:
            data = records()
            del data[i]
            with self.subTest(ident=i), self.assertRaises(TimeoutError):
                decode(data, 1.)
        for stamp in (.7, .97, 1.1):
            data = records()
            data[0x2A2] = stamp, data[0x2A2][1]
            with self.assertRaises(TimeoutError):
                decode(data, 1.)

    def test_identity_follows_serial(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, sn in (("can8","B"), ("can3","A")):
                (root/name/"device").mkdir(parents=True)
                (root/name/"serial").write_text(sn)
            adapters = dict(operator="A", observer="B")
            self.assertEqual(discover(adapters,root), dict(operator="can3",observer="can8"))
            (root/"can8"/"serial").write_text("A")
            with self.assertRaises(RuntimeError):
                discover(adapters,root)
            with self.assertRaises(ValueError):
                discover(dict(operator="A", observer="A"), root)


class Feedback:
    def __init__(self):
        self.calls = []
        self.sample = decode(records(), 1., records(.98))

    def read(self, roles):
        self.calls.append(roles)
        return {role:self.sample for role in roles}


class TestCell(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.agent = DualAgent(planner="local", runs=tmp.name, monitor=False)
        self.feed = Feedback()
        self.cell = piper_cell(feedback=self.feed)
        self.s = self.agent.session(self.cell)
        self.addCleanup(self.s.close)
        self.call = self.s.call_tool

    def test_tools_and_single_batch(self):
        report = inspect_cell(self.s, False)
        self.assertEqual(self.feed.calls, [("operator","observer")])
        self.assertEqual(report["workcell"]["motion_tools"], [])
        for name, entry in self.s.registry.entries.items():
            self.assertEqual(set(inspect.signature(entry.fn).parameters), set(SPECS[name]["parameters"]))
        for role in ("operator", "observer"):
            state = report["state"][role]
            self.assertEqual(self.call("get_end_pose",arm=role),state["base_T_end"])
            self.assertEqual(self.call("get_joints",arm=role),state["q"])
            self.assertEqual(self.call("get_joint_velocities",arm=role)["dq"],state["dq"])
            self.assertEqual(self.call("get_gripper_feedback",arm=role),state["gripper"])
            self.assertEqual(self.call("get_gripper",arm=role),state["width"])
            self.assertIsNone(state["base_T_tcp"])
            with self.assertRaisesRegex(ToolError, "tcp_calibration"):
                self.call("get_tcp",arm=role)
        json.dumps(report, allow_nan=False)

    def test_b_end_and_wrist_in_both_bases(self):
        local = self.call("get_transform",source="observer_end",target="observer_base")
        np.testing.assert_allclose(local, self.feed.sample.base_T_end)
        info = self.cell.describe()
        base = np.asarray(info["arms"]["observer"]["operator_T_base"])
        wrist = np.asarray(info["mounts"]["right_wrist"])
        np.testing.assert_allclose(self.call("get_transform",source="observer_end"), base @ local)
        np.testing.assert_allclose(self.call("get_transform",source="right_wrist"), base @ local @ wrist)
        np.testing.assert_allclose(self.call("get_transform",source="right_wrist",target="observer_end"),
                                   wrist, atol=1e-8)
        expected = self.cell.describe()["mounts"]["left_wrist"]
        mount = self.call("get_transform",source="left_wrist",target="operator_end")
        np.testing.assert_allclose(mount,expected,atol=1e-8)
        np.testing.assert_allclose(self.call("get_transform",source="left_wrist"),
                                   self.feed.sample.base_T_end @ expected)

    def test_unavailable_transforms_without_mounts(self):
        from assembly.hardware import CameraSpec
        arms = {r: ArmSpec("other",6) for r in ("operator","observer")}
        cell = HardwareCell(self.feed, arms, mounts={"right_wrist": CameraSpec("observer",None)})
        with self.agent.session(cell) as s:
            with self.assertRaisesRegex(ToolError,"base_calibration"):
                s.call_tool("get_transform",source="observer_end")
            with self.assertRaisesRegex(ToolError,"camera_extrinsics"):
                s.call_tool("get_transform",source="right_wrist")

    def test_non_piper_seven_joint_adapter(self):
        tcp = np.eye(4)
        tcp[2,3] = .05
        base = np.eye(4)
        base[0,3] = .8
        self.feed.sample = ArmState(np.ones(7),None,None,None,2.,base_T_end=np.eye(4))
        arms = dict(operator=ArmSpec("other",7,end_T_tcp=tcp),
                    observer=ArmSpec("other",7,operator_T_base=base))
        cell = HardwareCell(self.feed,arms)
        with self.agent.session(cell) as s:
            self.assertEqual(len(s.call_tool("get_joints",arm="operator")),7)
            self.assertEqual(len(s.state.summary()["last"]),7)
            np.testing.assert_allclose(s.call_tool("get_tcp",arm="operator"),tcp)
            self.feed.calls.clear()
            t = s.call_tool("get_transform",source="operator_tcp",target="observer_end")
            np.testing.assert_allclose(t,np.linalg.inv(base) @ tcp)
            self.assertEqual(self.feed.calls,[("operator","observer")])
            for name in ("get_joint_velocities","get_gripper_feedback","get_gripper"):
                with self.assertRaisesRegex(ToolError,"unavailable"):
                    s.call_tool(name,arm="operator")
        with self.assertRaisesRegex(ValueError,"invalid_joint"):
            self.cell.states()

    def test_no_hardware_writes_or_oracles(self):
        with self.assertRaises(ToolError):
            self.agent.session(self.cell, allow_motion=True)
        for name in ("measure_assembly","check_ram_edges","preview_motion","move_j","grip",
                     "stop_motion","capture","publish_tool"):
            with self.assertRaisesRegex(ToolError,"tool_denied"):
                self.call("describe_tool",name=name)
            with self.assertRaisesRegex(ToolError,"tool_denied"):
                self.call(name)
        with self.assertRaisesRegex(ToolError,"tool_denied"):
            self.s.create_skill(name="sneaky",steps=[{"tool":"move_l"}])
        self.assertFalse(self.feed.calls)
        self.cell.close()
        with self.assertRaises(RuntimeError):
            self.call("get_robot_state")

    def test_no_legacy_prompt_or_restore(self):
        provider = ChatPlanner(official=True)
        with TemporaryDirectory() as tmp, patch("dual_agent.library.Library.restore") as restore, \
                patch("dual_agent.reasoning.KEY_FILE", Path(tmp)/"fake"), \
                patch("dual_agent.reasoning.post_json") as post:
            (Path(tmp)/"fake").write_text("test-only")
            post.return_value = {"choices":[{"message":{"content":json.dumps(
                {"global_plan":["读取机械臂反馈"],"answer":"ok"})}}]}
            with DualAgent(provider=provider,runs=tmp).session(self.cell, on_pause=None) as s:
                self.assertEqual(s.run("状态"),"ok")
            restore.assert_not_called()
            body = json.loads(post.call_args.args[2])
            prompt, ctx = [item["content"] for item in body["messages"]]
            self.assertIn("只读",prompt)
            for term in ("执行臂", "观察臂", "调整 observer"):
                self.assertIn(term, prompt)
            for token in ("内存条","measure_assembly","check_ram_edges","仿真台"):
                self.assertNotIn(token, prompt + ctx)
            self.assertEqual(json.loads(ctx)["session_kind"],"hardware")
            self.assertFalse(json.loads(ctx)["candidates"])

    def test_camera_only_frames_never_invent_world_pose_or_sync(self):
        cam = Mock()
        cell = piper_cell(feedback=self.feed,cameras=cam)
        main = np.array(cell.describe()["mounts"]["main"])
        f = Frame(np.zeros((4,4,3),np.uint8),np.ones((4,4),np.float32),
                  np.array([[4,0,2],[0,4,2],[0,0,1.]]),1.,main,False)
        cam.capture.return_value = {"main":f,"left_wrist":replace(f,operator_T_camera=None)}
        with self.agent.session(cell) as s:
            with self.assertRaisesRegex(ToolError,"unsynchronized"):
                s.call_tool("capture_multi")
            wrist = s.call_tool("capture",camera="left_wrist")
            self.assertIsNone(s.call_tool("get_camera",frame=wrist)["operator_T_camera"])
            self.assertTrue(s.call_tool("get_depth",frame=wrist))
            for name,args in (("cloud",{}),("to_world",dict(uv=[2,2]))):
                with self.assertRaisesRegex(ToolError,"camera_extrinsics"):
                    s.call_tool(name,frame=wrist,**args)
            frame = s.call_tool("capture",camera="main")
            xyz = s.call_tool("to_world",frame=frame,uv=[2,2])
            np.testing.assert_allclose(xyz,main[:3,3]+main[:3,2])
            cam.capture.return_value["right_wrist"] = f
            with self.assertRaisesRegex(ValueError,"inconsistent_camera"):
                s.call_tool("capture",camera="right_wrist")
