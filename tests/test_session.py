import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from dual_agent.artifacts import ArtifactStore, read_packet
from dual_agent.config import CONFIG
from dual_agent.reasoning import ChatPlanner, PlanError
from dual_agent.sim import VirtualStation
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError


class Camera:
    skew = 0
    reads = 0

    def capture(self):
        self.reads += 1
        frames = {}
        for i,name in enumerate(("main","right_wrist")):
            t = np.eye(4)
            t[0,3] = i * .1
            d = np.ones((20,30),np.float32)
            d[0,0] = np.nan
            frames[name] = SimpleNamespace(
                rgb=np.full((20,30,3),self.reads,np.uint8),depth_m=d,
                K=np.array([[20,0,15],[0,20,10],[0,0,1.]]),stamp=1.+i*self.skew,
                operator_T_camera=t)
        return frames


class Models:
    segments = 0
    refines = 0
    device = "cpu"

    def segment(self,rgb,label,threshold):
        self.segments += 1
        return np.ones((1,*rgb.shape[:2]),bool),np.array([.95])

    def refine(self,frame):
        self.refines += 1
        return np.ones_like(frame.depth_m)


class Planner:
    def __init__(self,*replies):
        self.replies = iter(replies)
        self.sent = []

    def choose(self,context_json):
        return self.choose_images(context_json,[])

    def choose_images(self,context_json,images):
        self.sent.append((json.loads(context_json),images))
        return json.dumps(next(self.replies))


PHOTO = [{"tool":"capture","args":{"camera":"main"},"as":"f"},
         {"tool":"get_rgb","args":{"frame":"$f"}}]


class TestSessionAPI(unittest.TestCase):
    def test_legacy_python_entry_points_are_retired(self):
        from dual_agent import session

        self.assertFalse(hasattr(DualAgent, "session"))
        self.assertFalse(hasattr(session, "ToolSession"))
        for name in ("execute", "call_tool", "create_skill", "create_tool", "inspect_image"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(session._ToolSession, name))


class TestSession(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.cam = Camera()
        self.models = Models()
        self.agent = DualAgent(runs=self.root,models=self.models,planner="local")
        self.s = self.agent._session(self.cam)
        self.call = self.s._call_tool

    def test_geometry(self):
        frames = self.call("capture_multi")
        self.assertEqual(self.cam.reads,1)
        a,b = frames["main"],frames["right_wrist"]
        self.assertNotIn("rgb",self.call("get_camera",frame=a))
        self.assertEqual(self.call("to_world",frame=a,uv=[15,10]),[0,0,1])
        self.assertEqual(self.call("to_pixel",frame=b,xyz=[0,0,1]),[13,10])
        result = self.call("triangulate",left=a,right=b,uv_left=[15,10],uv_right=[13,10])
        np.testing.assert_allclose(result["xyz"],[0,0,1],atol=1e-8)
        for right in [a,self.call("capture",camera="main")]:
            with self.assertRaises(ToolError):
                self.call("triangulate",left=a,right=right,uv_left=[15,10],uv_right=[13,10])
        with self.assertRaises(ToolError):
            self.call("to_world",frame=b,uv=[0,0])
        self.cam.skew = 1.
        with self.assertRaises(ToolError):
            self.call("capture_multi")

    def test_cache_and_export(self):
        f = self.call("capture",camera="main")
        seg = self.call("segment",frame=f,target="peg")
        refined = self.call("depth",frame=f)
        loc = self.call("locate",frame=f,target="peg")
        self.assertEqual(refined["depth"],loc["depth"])
        self.assertEqual(seg["masks"],loc["masks"])
        self.assertEqual(self.call("locate",frame=f,target="peg"),loc)
        self.assertEqual((self.models.segments,self.models.refines),(1,1))
        mask = seg["masks"][0]
        points = self.call("cloud",frame=f,mask=mask,depth=loc["depth"])
        m = np.eye(4)
        m[2,3] = .5
        moved = self.call("transform_points",points=points,matrix=self.s.artifacts.put("matrix",m))
        np.testing.assert_allclose(self.s.artifacts.get(moved)[:,2],1.5)
        rgb = self.call("get_rgb",frame=f)
        overlay = self.call("render_overlay",image=rgb,mask=mask,boxes=[[1,2,8,8]],points=[[5,5]])
        self.assertFalse(self.s.artifacts.root.exists())
        png = self.call("save_artifact",ref=overlay)
        self.assertEqual(png,self.call("save_artifact",ref=overlay))
        other = self.s.artifacts.put("image",self.s.artifacts.get(overlay))
        self.assertEqual(png,self.call("save_artifact",ref=other))
        with Image.open(png) as im:
            np.testing.assert_array_equal(np.array(im),self.s.artifacts.get(overlay))
        self.assertIn(b"element vertex 600",Path(self.call("save_artifact",ref=moved,fmt="ply")).read_bytes())
        depth = self.call("get_depth",frame=f)
        d = np.load(self.call("save_artifact",ref=depth),allow_pickle=False)
        self.assertEqual(d[0,0],0)
        self.assertEqual(self.s.stats()["writes"],3)
        self.assertEqual(self.s.stats()["requests"],0)

    def test_locate_then_reuse(self):
        f = self.call("capture",camera="main")
        loc = self.call("locate",frame=f,target="peg")
        self.assertEqual(loc["depth"],self.call("depth",frame=f)["depth"])
        self.assertEqual(loc["masks"],self.call("segment",frame=f,target="peg")["masks"])
        self.assertEqual((self.models.segments,self.models.refines),(1,1))

    def test_memory_and_bad_packet(self):
        store = ArtifactStore(self.root,memory_mb=1)
        a = np.zeros((500,400,3),"u1")
        r = store.put("image",a)
        a.fill(80)
        self.assertFalse(store.get(r).any())
        with self.assertRaises(ValueError):
            store.get(r).setflags(write=True)
        store.put("image",a)
        with self.assertRaises(ToolError):
            store.get(r)
        self.assertEqual(store.evictions,1)
        for typ,shape in [("object",[1]),("<f8",[10**12]),("|b1",[5])]:
            with self.assertRaises(ToolError):
                read_packet(io.BytesIO(),{},{"x":[typ,shape]},["x"])

    def test_worker_dependencies(self):
        self.s._call_tool("create_tool",name="red",params=["shot"],
            inputs={"im":{"call_tool":"get_rgb","args":{"frame":"$args.shot"}}},
            code="def compute(s,a):\n    x=a['im'][:,:,0]>0\n    return {'mask':x,'count':x.sum(),'crop':a['im'][:5]}",
            outputs={"mask":"mask","count":"scalar","crop":"image"})
        self.s._call_tool("create_skill",name="capture_red",params=["camera"],steps=[
            {"tool":"capture","args":{"camera":"$args.camera"},"as":"f"},
            {"tool":"red","args":{"shot":"$f"}}])
        out = self.call("capture_red",camera="main")
        self.assertEqual(out["count"],600)
        self.assertTrue(self.s.artifacts.get(out["mask"],"mask").all())
        self.assertEqual(self.s.artifacts.get(out["crop"],"image").shape,(5,30,3))
        self.assertNotIn("f",self.s.state.variables)
        self.call("remember",name="result",value="$last")
        self.assertEqual(self.s.state.variables["result"],out)
        self.assertEqual(self.s.stats()["writes"],0)

    def test_cached_versions(self):
        from dual_agent.toolmaking import Tool
        for i in range(15):
            tool = Tool("measure_rgb","rgb",((f"r{i}","mean(r)"),))
            self.agent.reasoning.store.put(str(i),["rgb"],tool)
        s = self.agent._session(self.cam)
        candidates = [name for name in s.registry.entries if name.startswith("measure_rgb")]
        self.assertEqual(len(candidates),15)
        f = s._call_tool("capture",camera="main")
        for name in candidates:
            self.assertEqual(list(s._call_tool(name,frame=f)[0].values()),[1])

    def test_model_builds_and_uses_skill_in_one_round(self):
        response = {"steps":[
            {"tool":"create_tool","args":{"name":"avg","params":["frame"],
                "inputs":{"im":{"call_tool":"get_rgb","args":{"frame":"$args.frame"}}},
                "code":"def compute(s,a): return {'value':np.mean(a['im'])}",
                "outputs":{"value":"scalar"}}},
            {"tool":"create_skill","args":{"name":"measure_frame","steps":[PHOTO[0],
                {"tool":"avg","args":{"frame":"$f"}}]}},
            {"tool":"measure_frame"}],"estimated_rounds":1,"reuse":True}
        p = Planner(response)
        s = DualAgent(runs=self.root,provider=p)._session(self.cam)
        self.assertEqual(s.run("mean"),{"value":1.})
        self.assertEqual(s.run("mean"),{"value":2.})
        self.assertEqual(s._call_tool("measure_frame"),{"value":3.})
        self.assertEqual(s.stats()["requests"],1)

    def test_permission_and_preflight(self):
        station = VirtualStation()
        restricted = self.agent._session(station=station,allowed=["create_skill","create_tool"])
        with self.assertRaises(ToolError):
            restricted._call_tool("create_skill",name="bypass",steps=[{"tool":"reframe_sim"}])
        with self.assertRaises(ToolError):
            restricted._call_tool("create_tool",name="go",inputs={"x":{"call_tool":"reframe_sim"}},
                outputs={"x":"scalar"},code="def compute(s,a): return {'x':0}")
        with self.assertRaises(ToolError):
            self.call("move_j",position=[])
        s = self.agent._session(station=station)
        station.change(permit=False)
        with self.assertRaises(ToolError):
            s._call_tool("reframe_sim")
        self.assertFalse(station.sent)
        station.change(permit=True)
        self.assertEqual(s._call_tool("reframe_sim")["status"],"VERIFIED_SIM")
        self.assertTrue(station.previews)

    def test_search_and_replay(self):
        p = Planner({"steps":[{"tool":"overview"}],"reuse":True})
        s = DualAgent(runs=self.root,provider=p)._session(self.cam)
        for i in range(120):
            s._call_tool("create_skill",name="unused_"+str(i),steps=PHOTO)
        s._call_tool("create_skill",name="overview",description="采集主视角",steps=PHOTO)
        a = s.run("采集主视角")
        b = s.run("采集主视角")
        self.assertNotEqual(a,b)
        self.assertEqual(self.cam.reads,2)
        self.assertEqual(len(p.sent),1)
        catalog = p.sent[0][0]["candidates"]
        self.assertEqual(len(catalog),CONFIG.session.candidates)
        self.assertEqual(next(iter(catalog)),"overview")
        self.assertNotIn("inspect_image",p.sent[0][0]["builtins"])

    def test_no_automatic_export_replay(self):
        p = Planner({"steps":[{"tool":"save_photo"}],"reuse":True},{"answer":"check"})
        s = DualAgent(runs=self.root,provider=p)._session(self.cam)
        s._call_tool("create_skill",name="save_photo",steps=PHOTO+[{"tool":"save_artifact","args":{"ref":"$last"}}])
        s.run("save")
        self.assertEqual(s.run("save"),"check")
        self.assertEqual(s.stats()["writes"],1)

    def test_inspection(self):
        p = Planner({"steps":PHOTO+[{"tool":"inspect_image","args":{"image":"$last"}}]},
                    {"answer":"ok"},{"answer":"again"})
        agent = DualAgent(runs=self.root,provider=p)
        s = agent._session(self.cam,allow_images=True)
        self.assertEqual(s.run("look"),"ok")
        self.assertFalse(p.sent[0][1])
        self.assertTrue(p.sent[1][1][0].startswith("data:image/jpeg;base64,"))
        self.assertEqual(s._inspect_image(p.sent[1][0]["images"][0],"check"),"again")
        with self.assertRaises(ToolError):
            self.s._inspect_image(self.s._execute_batch(PHOTO),"disabled")

    def test_budgets(self):
        p = Planner(*[{"steps":PHOTO,"continue":True}]*CONFIG.session.max_requests)
        s = DualAgent(runs=self.root,provider=p)._session(self.cam,on_pause=None)
        with self.assertRaisesRegex(PlanError,"budget"):
            s.run("loop")
        self.assertEqual(len(p.sent),CONFIG.session.max_requests)
        s._call_tool("create_skill",name="many",steps=[PHOTO[0]]*CONFIG.session.max_calls)
        with self.assertRaisesRegex(ToolError,"budget"):
            s._call_tool("many")

    @patch.dict(os.environ,{"DUAL_CHAT_URL":"https://example.com/v1","DUAL_CHAT_MODEL":"mock","DUAL_CHAT_KEY":""})
    @patch("dual_agent.reasoning.http.client.HTTPSConnection")
    def test_multimodal_http(self,client):
        response = client.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({"choices":[{"message":{"content":"ok"}}]})
        self.assertEqual(ChatPlanner().choose_images('{"mode":"session"}',["test"]),"ok")
        body = json.loads(client.return_value.request.call_args.args[2])
        self.assertEqual(body["messages"][1]["content"][1]["image_url"]["url"],"test")
