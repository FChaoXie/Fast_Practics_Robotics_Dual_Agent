"""Sim-only acceptance tests. No live model, controller or object state queries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import os

import numpy as np

from assembly.client import Sim
from dual_agent.reasoning import ChatPlanner, PlanError
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError


class Script:
    def __init__(self,*answers):
        self.answers = iter(answers)
        self.requests = []

    def choose(self,text):
        self.requests.append(json.loads(text))
        return json.dumps(next(self.answers))


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = Sim("ram",noise=False)
        cls.addClassCleanup(cls.cell.close)
        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        cls.agent = DualAgent(planner="local",runs=cls.root)

    def test_read_only_skill_reuse_does_not_require_motion_conclusion(self):
        p = Script({"steps":[{"tool":"overview"}],"reuse":True})
        with DualAgent(provider=p,runs=self.root)._session(self.cell,max_requests=1,
                on_pause=lambda _:self.fail("unexpected pause")) as s:
            s._call_tool("create_skill",name="overview",steps=[
                {"tool":"capture","as":"view","args":{"camera":"main"}},
                {"tool":"get_rgb","args":{"frame":"$view"}}])
            self.assertNotEqual(s.run("overview"),s.run("overview"))
            self.assertEqual(s.stats()["captures"],2)
            self.assertEqual(s.stats()["requests"],1)

    def test_permissions(self):
        with self.assertRaises(ToolError):
            self.agent._session(object(),allow_motion=True)
        with self.agent._session(self.cell) as s:
            self.assertFalse(s._call_tool("get_workcell")["motion_tools"])
            with self.assertRaises(ToolError):
                s._call_tool("move_j",arm="observer",q=[0]*6)
            with self.assertRaises(ToolError):
                s._call_tool("create_skill",name="move_l",steps=[dict(tool="capture_multi")])
        with self.agent._session(self.cell,allow_motion=True,allowed=["adjust_view"]) as s:
            with self.assertRaisesRegex(ToolError,"tool_denied_move_j"):
                s._call_tool("adjust_view",delta_rad=.01)
        with self.agent._session(self.cell,allow_motion=True) as s:
            start = self.cell.state("operator")
            with self.assertRaisesRegex(ToolError,"observer_no_grip"):
                s._call_tool("grip",arm="observer",width=.03)
            with self.assertRaisesRegex(ToolError,"motion_requires_explicit_step"):
                s._call_tool("create_tool",name="sneaky",outputs={"x":"scalar"},
                    inputs={"a":{"call_tool":"grip","args":{"arm":"operator","width":0}}},
                    code="def compute(s,a): return {'x':1}")
            s._call_tool("create_skill",name="hidden",steps=[dict(tool="grip",args=dict(arm="operator",width=0))])
            with self.assertRaisesRegex(ToolError,"motion_requires_explicit_step"):
                s._call_tool("remember",name="x",value={"call_tool":"hidden"})
            self.assertEqual(start.stamp,self.cell.state("operator").stamp)

    def test_ik_search_collision_details_and_no_commit(self):
        from dual_agent.tool_specs import SPECS
        import inspect
        with self.agent._session(self.cell,allow_motion=True,allow_images=True) as s:
            for name,entry in s.registry.entries.items():
                self.assertEqual(set(inspect.signature(entry.fn).parameters),set(SPECS[name]["parameters"]))
            before = self.cell.state("operator")
            p = before.base_T_tcp.copy()
            p[2,3] = .34
            with patch.object(self.cell,"commit",side_effect=AssertionError("unexpected motion")):
                with self.assertRaisesRegex(ToolError,"IK solution") as caught:
                    s._call_tool("preview_motion",action="move_l",arm="operator",target=p.tolist())
                self.assertTrue(caught.exception.candidates)
                for item in caught.exception.candidates:
                    self.assertTrue(item["preview_only"])
                    self.assertLessEqual(abs(item["delta_z_m"]),.070)
                    self.assertNotIn("ticket",item)
                with self.assertRaisesRegex(ToolError,"operator_link[78] / operator_link[78]"):
                    s._call_tool("preview_motion",action="grip",arm="operator",target=0.)
            self.assertEqual(self.cell.state("operator").stamp,before.stamp)

    def test_preview_and_one_use(self):
        with self.agent._session(self.cell,allow_motion=True) as s:
            before = self.cell.state("operator")
            info = s._call_tool("preview_motion",action="move_j",arm="operator",target=before.q.tolist())
            self.assertNotIn("ticket",info)
            self.assertEqual(before.stamp,self.cell.state("operator").stamp)
            for q in ([9]*6,[0,2,-1,0,1,0],[float("nan")]*6):
                with self.assertRaises(ToolError):
                    s._call_tool("move_j",arm="operator",q=q)
            with self.assertRaisesRegex(ToolError,"observer_too_low"):
                s._call_tool("move_j",arm="observer",q=[0,1.65,-.7,0,.1,0])
            self.assertEqual(before.stamp,self.cell.state("operator").stamp)
            ticket=self.cell.prepare("grip","operator",.043,None,False)["ticket"]
            self.cell.commit(ticket)
            with self.assertRaisesRegex(RuntimeError,"consumed"):
                self.cell.commit(ticket)
            ticket=self.cell.prepare("grip","operator",.04,None,False)["ticket"]
            self.cell.grip("operator",.044)
            with self.assertRaisesRegex(RuntimeError,"consumed"):
                self.cell.commit(ticket)

    def test_feedback_after_rejection(self):
        p=Script({"steps":[dict(tool="grip",args=dict(arm="observer",width=0))]},
                 {"answer":"stopped","decision":{"goal":"review"}})
        with DualAgent(provider=p,runs=self.root)._session(self.cell,allow_motion=True) as s:
            self.assertEqual(s.run("observe"),"stopped")
        self.assertEqual(p.requests[1]["feedback"]["status"],"rejected")
        self.assertEqual(p.requests[0]["workcell"]["cameras"]["right_wrist"],"observer")
        self.assertIn("operator",p.requests[0]["robot_state"])
        self.assertNotIn("part",p.requests[0]["workcell"])

    def test_skill_move_and_capture(self):
        with self.agent._session(self.cell,allow_motion=True) as s:
            first=s._call_tool("capture_multi")
            before=self.cell.state("operator")
            s._call_tool("create_skill",name="reobserve",steps=[dict(tool="adjust_view",args={"delta_rad":.08}),
                                                    dict(tool="capture_after_move")])
            second=s._call_tool("reobserve")
            np.testing.assert_allclose(before.q,self.cell.state("operator").q,atol=1e-6)
            old=s._call_tool("get_camera",frame=first["right_wrist"])
            new=s._call_tool("get_camera",frame=second["right_wrist"])
            self.assertTrue(old["stale"])
            self.assertFalse(new["stale"])
            self.assertFalse(np.allclose(old["operator_T_camera"],new["operator_T_camera"]))
            self.assertEqual(s.stats()["captures"],2)
            self.assertEqual(s.stats()["requests"],0)
            self.assertNotIn("reobserve",s._reusable)
            self.assertEqual(s._call_tool("compare_views",first=first["main"],second=second["main"])["first"]["stale"],True)
            pose=np.array(s._call_tool("get_transform",source="right_wrist"))
            xyz=pose[:3,3]+.35*pose[:3,2]+.002*pose[:3,0]
            s._call_tool("look_at",xyz=xyz.tolist())
            s._call_tool("move_relative",arm="operator",delta_m=[0,0,-.004])
            s._call_tool("rotate_relative",arm="operator",rotvec_rad=[0,0,.01])
            self.assertEqual(s.stats()["captures"],2)

    @patch.dict(os.environ,{"DUAL_CHAT_URL":"https://example.com","DUAL_CHAT_MODEL":"test","DUAL_CHAT_KEY":""})
    @patch("dual_agent.reasoning.http.client.HTTPSConnection")
    @patch("dual_agent.rate_limit.sleep")
    def test_y_retry_moves_only_once(self,sleep,connection):
        from unittest.mock import Mock
        def reply(result):
            r=Mock(status=200)
            r.read.return_value=json.dumps({"choices":[{"message":{"content":json.dumps(result)}}]}).encode()
            return r
        limited=Mock(status=429)
        limited.read.return_value=b'{"error":{"code":"rate_limit_exceeded"}}'
        limited.getheader.side_effect={"Retry-After":"2"}.get
        plan={"global_plan":["调整观察臂","核对位姿回执"],
              "steps":[dict(tool="adjust_view",args={"delta_rad":.03})],"continue":True}
        connection.return_value.getresponse.side_effect=[reply(plan),limited,reply({"answer":"ok"})]
        start=self.cell.state("observer").q.copy()
        with DualAgent(provider=ChatPlanner(),runs=self.root)._session(self.cell,allow_motion=True,max_requests=2) as s:
            self.assertEqual(s.run("observe"),"ok")
            self.assertEqual(s.stats()["requests"],2)
            self.assertEqual(s.stats()["calls"],1)
        self.assertAlmostEqual(self.cell.state("observer").q[0]-start[0],.03,places=4)
        self.assertEqual(connection.return_value.request.call_count,3)
        sleep.assert_called_once_with(2.)

    def test_repair_after_movement(self):
        start=self.cell.state("observer").q.copy()
        move=dict(tool="adjust_view",args={"delta_rad":.03})
        tool=dict(name="geom",inputs={"xy":[1,2]},outputs={"x":"scalar"},
                  code="def compute(s,a): return {'x':s['missing'][0]}")
        p=Script({"steps":[move,dict(tool="create_tool",args=tool),dict(tool="geom"),move]},
                 {"answer":"review"})
        with DualAgent(provider=p,runs=self.root)._session(self.cell,allow_motion=True) as s:
            self.assertEqual(s.run("observe"),"review")
            self.assertEqual(s.stats()["calls"],3)
        self.assertEqual(p.requests[1]["feedback"]["skipped_steps"],1)
        self.assertIsNotNone(p.requests[1]["last_motion_stamp"])
        self.assertAlmostEqual(self.cell.state("observer").q[0]-start[0],.03,places=4)

    def test_z_stop(self):
        with self.agent._session(self.cell,allow_motion=True) as s:
            self.assertEqual(s.stop_motion()["status"],"latched")
            with self.assertRaisesRegex(ToolError,"motion_stop_requested"):
                s._call_tool("adjust_view",delta_rad=.01)

    @patch.dict(os.environ,{"DUAL_CHAT_URL":"https://example.com","DUAL_CHAT_MODEL":"example","DUAL_CHAT_KEY":""})
    @patch("dual_agent.reasoning.http.client.HTTPSConnection")
    def test_prompt_and_summary(self,mock):
        response=mock.return_value.getresponse.return_value
        response.status=200
        response.read.return_value=json.dumps({"choices":[{"message":{"content":json.dumps(
            {"global_plan":["核对双臂分工"],"answer":"ok","decision":{"reason":"enough"}})}}]})
        with DualAgent(provider=ChatPlanner(),runs=self.root)._session(self.cell) as s:
            self.assertEqual(s.run("分工"),"ok")
        prompt=json.loads(mock.return_value.request.call_args.args[2])["messages"][0]["content"]
        for text in ("observer","operator","主动","优先移动观察臂","expected_result","global_plan"):
            self.assertIn(text,prompt)
        p=Script({"answer":"ok","decision":{"unexpected":1}})
        with DualAgent(provider=p,runs=self.root)._session(on_pause=None) as s:
            with self.assertRaises(PlanError):
                s.run("test")
