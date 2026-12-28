"""Regression coverage for contracts, session composition, local recovery and reuse."""
import inspect
import json
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import numpy as np

from dual_agent.config import CONFIG
from dual_agent.rate_limit import post_json
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError
from dual_agent.tool_specs import SPECS
from tests.test_session import Camera, Models, Planner


class Capabilities(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.agent = DualAgent(runs=self.root,planner="local",models=Models())
        self.cam = Camera()
        self.s = self.agent._session(self.cam)
        self.addCleanup(self.s.close)
        self.call = self.s._call_tool

    def test_discovery(self):
        for name,entry in self.s.registry.entries.items():
            spec = SPECS[name]
            self.assertEqual(set(inspect.signature(entry.fn).parameters),set(spec["parameters"]))
            inspect.signature(entry.fn).bind(**spec["example"]["args"])
            self.assertTrue(spec["notes"] and spec["returns"])
        p = Planner({"answer":"ok"})
        with DualAgent(runs=self.root,provider=p)._session(self.cam) as s:
            self.assertEqual(s.run("cloud 高度分位数"),"ok")
        context = p.sent[0][0]
        self.assertIn("frame:FrameID",context["builtins"]["cloud"])
        self.assertIn("cloud",context["tool_details"])
        self.assertIn("cloud_stats",[m["name"] for m in self.call("search_tools",query="点云 高度")])
        with self.agent._session(self.cam,allowed=["search_tools","describe_tool","cloud"]) as s:
            self.assertEqual([m["name"] for m in s._call_tool("search_tools",query="点云")],["cloud"])
            with self.assertRaises(ToolError):
                s._call_tool("describe_tool",name="capture")

    def test_lineage_and_repair(self):
        v = self.call("capture_multi")
        f,g = v.values()
        d = self.call("get_depth",frame=f)
        self.assertEqual(self.call("get_depth",frame=d),d)
        self.assertEqual(self.cam.reads,1)
        self.s._call_tool("create_tool",name="measured",params=["left"],
            inputs={"z":{"call_tool":"get_depth","args":{"frame":"$args.left"}}},
            outputs={"ok":"mask"},code="def compute(s,a): return {'ok':a['z']>0}")
        self.assertEqual(self.call("describe_tool",name="measured")["parameters"]["left"],"FrameID")
        m = self.call("measured",left=d)["ok"]
        self.assertEqual(self.call("artifact_source",ref=m)["frames"][0]["frame"],f)
        with self.assertRaisesRegex(ToolError,"mixed_frame"):
            self.call("cloud",frame=g,mask=m)
        with self.assertRaisesRegex(ToolError,"expected_FrameID"):
            self.call("get_depth",frame=m)
        with self.assertRaisesRegex(ToolError,"expected_ImageID"):
            self.call("render_overlay",image=f)
        pts = self.call("merge_clouds",clouds=[self.call("cloud",frame=x) for x in (f,g)])
        self.assertEqual({r["frame"] for r in self.call("artifact_source",ref=pts)["frames"]},{f,g})
        self.s.sensors.motion_stamp = 5
        with self.assertRaisesRegex(ToolError,"expected_FrameID"):
            self.call("get_depth",frame=d)

    def test_visual_geometry(self):
        f = self.call("capture",camera="main")
        rgb = self.call("get_rgb",frame=f)
        mask = self.call("color_mask",image=rgb,lower=[0]*3,upper=[10]*3)
        self.assertEqual(self.call("mask_stats",mask=mask)["area_px"],600)
        self.assertEqual(self.call("depth_stats",depth=self.call("get_depth",frame=f),mask=mask)["count"],599)
        a = np.linspace(0,2*np.pi,100,endpoint=False)
        points = np.c_[2+.02*np.cos(a),1+.02*np.sin(a),np.ones(len(a))]
        ref = self.s.artifacts.put("cloud",points)
        circle = self.call("fit_circle",cloud=ref)
        self.assertAlmostEqual(circle["radius_m"],.02)
        np.testing.assert_allclose(circle["center"],[2,1,1])
        self.assertLess(self.call("fit_plane",cloud=ref)["rms_m"],1e-8)
        self.assertEqual(self.call("estimate_obb",cloud=ref)["size_m"][-1],0)
        thin = self.call("cross_section",cloud=ref,axis=2,center=1,thickness=.001)
        crop = self.call("crop_cloud",cloud=thin,lower=[2,0,0],upper=[3,2,3])
        self.assertGreater(self.call("cloud_stats",cloud=crop)["center"][0],2)
        self.assertEqual(len(self.call("height_profile",cloud=crop,bins=8)["bins"]),8)
        self.assertEqual(self.call("estimate_alignment",source=[1,1,1],target=[4,5,1])["xy_m"],5)
        self.assertAlmostEqual(self.call("estimate_clearance",outer_m=.0101,inner_m=.01)["radial_m"],.00005)
        with self.assertRaisesRegex(ToolError,"empty_selection"):
            self.call("cross_section",cloud=ref,axis=2,center=2,thickness=.01)

    def test_deterministic_failure_changed_input_and_alias(self):
        definition = dict(params=["v"],inputs={"v":"$args.v"},outputs={"x":"scalar"},
                          code="def compute(s,a): return {'x':a['v'][2]}")
        self.s._call_tool("create_tool",name="one",**definition)
        self.s._call_tool("create_tool",name="two",**definition)
        self.assertEqual(self.s.library.notes[-1]["reused"],"one")
        with self.assertRaisesRegex(ToolError,"worker_IndexError"):
            self.call("one",v=[1])
        with self.assertRaises(ToolError) as caught:
            self.call("two",v=[1])
        self.assertTrue(caught.exception.repeated)
        self.assertEqual(self.call("two",v=[1,2,3]),{"x":3})
        with self.assertRaisesRegex(ToolError,"invalid_input_array"):
            self.call("one",v=[])

    def test_array_validation(self):
        for kind,expr,msg in (("matrix","np.ones(3)","expected_matrix"),
                              ("depth","np.zeros((2,2))","invalid_depth"),
                              ("cloud","np.ones((3,2))","expected_xyz")):
            self.s._call_tool("create_tool",name="bad_"+kind,params={"t":"Matrix3"},inputs={"t":"$args.t"},
                outputs={"x":kind},code="def compute(s,a): return {'x':"+expr+"}")
            with self.assertRaisesRegex(ToolError,"expected_Matrix3"):
                self.call("bad_"+kind,t=[[1]])
            with self.assertRaisesRegex(ToolError,msg):
                self.call("bad_"+kind,t=np.eye(3).tolist())

    def test_conditional_outputs(self):
        self.s._call_tool("create_skill",name="profile",params={"pc":"CloudID"},steps=[
            {"tool":"cloud_stats","args":{"cloud":"$args.pc"},"as":"stats"},
            {"tool":"fit_plane","args":{"cloud":"$args.pc"},"as":"plane",
             "when":{"left":"$stats.count","op":"ge","right":3}}],
            outputs={"n":"$stats.count","rms":"$plane.rms_m"})
        self.s.state.remember("plane",dict(rms_m=88))
        small = self.s.artifacts.put("cloud",np.ones((2,3)))
        self.assertEqual(self.call("profile",pc=small),{"n":2,"rms":None})
        full = self.s.artifacts.put("cloud",np.eye(3))
        self.assertLess(self.call("profile",pc=full)["rms"],1e-7)
        with self.assertRaisesRegex(ToolError,"invalid_condition"):
            self.s._call_tool("create_skill",name="bad",steps=[{"tool":"capture","when":{"call_tool":"capture"}}])

    def test_publish_restore_and_corruption(self):
        self.s._call_tool("create_tool",name="double_value",description="输入乘二",params={"x":"Number"},
            inputs={"x":"$args.x"},outputs={"y":"scalar"},code="def compute(s,a): return {'y':2*s['x']}")
        with self.assertRaisesRegex(ToolError,"validation_mismatch"):
            self.call("publish_tool",name="double_value",cases=[dict(args={"x":1},expect={"y":0})])
        with self.assertRaisesRegex(ToolError,"nonportable_case"):
            self.call("publish_tool",name="double_value",cases=[
                dict(args={"x":{"call_tool":"capture","args":{"camera":"main"}}},expect={"y":0})])
        self.assertEqual(self.cam.reads,0)
        self.assertFalse(self.s.library.root.exists())
        self.call("publish_tool",name="double_value",cases=[dict(args={"x":2},expect={"y":4})])
        with self.agent._session() as restored:
            self.assertEqual(restored._call_tool("double_value",x=4),{"y":8})
        with self.agent._session(allowed=["create_skill"]) as restricted:
            self.assertNotIn("double_value",restricted.registry.entries)
        file = self.s.library.root/"double_value.json"
        record = json.loads(file.read_text())
        record["cases"][0]["expect"]["y"] = 77
        file.write_text(json.dumps(record))
        with self.agent._session() as damaged:
            self.assertNotIn("double_value",damaged.registry.entries)
            self.assertIn("double_value",damaged.library.skipped)

    def test_typed_fixtures_are_isolated(self):
        self.s._call_tool("create_tool",name="offset",description="整体加一",params={"p":"CloudID"},
            inputs={"x":"$args.p"},outputs={"y":"cloud"},code="def compute(s,a): return {'y':a['x']+1}")
        f = self.call("capture",camera="main")
        base = set(self.s.artifacts.items)
        self.call("publish_tool",name="offset",cases=[
            dict(args={"p":{"sample":"cloud","data":[[1,2,3]]}},
                 expect={"y":{"sample":"cloud","data":[[2,3,4]]}})])
        self.assertEqual(set(self.s.artifacts.items),base)
        self.assertIn(self.call("get_depth",frame=f),base)
        with self.agent._session() as restored:
            self.assertIn("offset",restored.registry.entries)
            self.assertFalse(restored.artifacts.items)
            self.assertEqual(restored.stats()["calls"],0)

    def test_publish_skill_excludes_device(self):
        self.s._call_tool("create_skill",name="grab",steps=[{"tool":"capture","args":{"camera":"main"}}],description="拍照")
        with self.assertRaisesRegex(ToolError,"nonportable"):
            self.call("publish_tool",name="grab",cases=[dict(args={},expect=1)])
        self.assertEqual(self.cam.reads,0)
        self.s._call_tool("create_skill",name="gap",params={"d":"Number"},description="孔销径向间隙",steps=[
            {"tool":"estimate_clearance","args":{"outer_m":"$args.d","inner_m":1},"as":"gap"}],
            outputs={"r":"$gap.radial_m"})
        self.call("publish_tool",name="gap",cases=[dict(args={"d":3},expect={"r":1})])
        with self.agent._session() as restored:
            self.assertEqual(restored._call_tool("gap",d=5),{"r":2})

    def test_independent_stage_budgets(self):
        p = Planner({"steps":[{"tool":"remember","args":{"name":"bad","value":"$missing"}}]},
                    {"steps":[{"tool":"estimate_clearance","args":{"outer_m":0,"inner_m":1}}]},
                    {"answer":"done"})
        with patch.object(CONFIG.recovery,"max_replans",1):
            with DualAgent(runs=self.root,provider=p)._session(on_pause=None,max_requests=3) as s:
                self.assertEqual(s.run("test"),"done")
        self.assertEqual([v[0]["feedback"]["recovery_stage"] for v in p.sent[1:]],["computation","geometry"])

    @patch("dual_agent.rate_limit.sleep")
    def test_request_recovery(self,sleep):
        for exc in (ssl.SSLEOFError(),ConnectionResetError(),TimeoutError()):
            client = Mock()
            client.request.side_effect = [exc,None]
            client.getresponse.return_value.status = 200
            client.getresponse.return_value.read.return_value = b"{}"
            self.assertEqual(post_json(lambda:client,"/",b"",{}),{})
            self.assertEqual(client.request.call_count,2)
        client = Mock()
        client.request.side_effect = ssl.SSLCertVerificationError()
        with self.assertRaises(ssl.SSLCertVerificationError):
            post_json(lambda:client,"/",b"",{})
        self.assertEqual(client.request.call_count,1)
