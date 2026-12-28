import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import numpy as np
from dual_agent.vision_tools import RGBD, analyze, region_estimate
from dual_agent.reasoning import ReasoningAgent, PlanError, VISUAL, Plan
from dual_agent.execution import ExecuteAgent
from dual_agent.sim import VirtualStation

class FakeModels:
    device="test"
    home=Path("mock")
    def __init__(self):
        self.calls=[]
    def segment(self,rgb,label,threshold):
        self.calls.append("sam")
        return np.array([rgb[...,0]>0,rgb[...,1]>0]),np.array([.86,.75])
    def refine(self,frame):
        self.calls.append("depth")
        return np.full(frame.depth_m.shape,3.,dtype=np.float32)

class Tests(unittest.TestCase):
    def setUp(self):
        rgb=np.zeros((6,8,3),dtype=np.uint8)
        rgb[:,:4,0]=255
        rgb[:,4:,1]=255
        d=np.ones((6,8),dtype=np.float32)
        d[0,:4]=np.nan
        d[1,0]=0
        self.frame=RGBD(rgb,d,np.array([[4.,0,4.],[0.,4.,3.],[0,0,1.]]))
        self.m=FakeModels()
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.e=ExecuteAgent(self.root,self.m)
        self.r=ReasoningAgent()

    def test_rgbd_fusion(self):
        p=self.r.plan("三维定位",VISUAL)
        res=self.e.execute("j1",p,frame=self.frame,target="item")
        self.assertEqual((res["status"],res["instances"],res["filled_pixels"]),("OBSERVED",2,5))
        self.assertEqual(self.m.calls,["sam","depth"])
        self.assertEqual([o["estimated_pixels"] for o in res["objects"]],[5,0])
        self.assertLess(res["objects"][0]["median_fused_camera_m"][0],0)
        self.assertGreater(res["objects"][1]["median_fused_camera_m"][0],0)
        with np.load(res["evidence"]) as out:
            mask=~out["filled"]
            np.testing.assert_array_equal(out["depth_fused_m"][mask],self.frame.depth_m[mask])
            self.assertEqual(out["depth_fused_m"][1,0],3.)
            self.assertTrue(np.isnan(out["depth_raw_m"][0,1]))
        self.assertEqual(json.loads((self.root/"j1/report.json").read_text())["note"],"read_only")

    def test_same_job(self):
        p=self.r.plan("深度补全",VISUAL)
        self.e.execute("j1",p,frame=self.frame)
        self.assertTrue(self.e.execute("j1",p,frame=self.frame)["replayed"])
        self.assertEqual(self.m.calls,["depth"])
        with self.assertRaises(ValueError):
            self.e.execute("j1",p,frame=replace(self.frame,depth_m=self.frame.depth_m*2))

    def test_segment_rgb_only(self):
        p=self.r.plan("分割",VISUAL)
        self.e.execute("s",p,frame=RGBD(self.frame.rgb,None,None),target="item")
        self.assertEqual(self.m.calls,["sam"])

    def test_error_is_recorded(self):
        def fail(frame):
            self.m.calls.append("failed")
            raise RuntimeError("offline fault")
        self.m.refine=fail
        p=self.r.plan("深度补全",VISUAL)
        first=self.e.execute("failed",p,frame=self.frame)
        self.assertEqual(first["progress"]["remaining"],["refine"])
        self.assertTrue(any(e.get("error_type")=="RuntimeError" for e in first["events"]))
        report=self.e.execute("failed",p,frame=self.frame)
        self.assertEqual((report["status"],report["note"]),("WAITING_FOR_INPUT","python_error"))
        self.assertTrue(report["replayed"])
        self.assertEqual(self.m.calls,["failed","failed"])

    def test_bad_depth_rejected_before_models(self):
        p=self.r.plan("三维定位",VISUAL)
        for bad in [replace(self.frame,depth_m=None),replace(self.frame,depth_m=np.zeros((6,8))),
                    replace(self.frame,K=np.zeros((3,3))),replace(self.frame,depth_m=np.ones((2,2)))]:
            with self.assertRaises(ValueError):
                self.e.execute("bad",p,frame=bad,target="target")
        self.assertEqual(self.m.calls,[])

    def test_reject_bad_plans(self):
        for choice in ['{"choice":"locate","cmd":"anything"}','{"choice":"depth","choice":"segment"}',
                       '{"choice":"reframe_sim"}','{"choice":"invalid"}','not json']:
            class Fake:
                def choose(self,data):
                    return choice
            with self.assertRaises(PlanError):
                ReasoningAgent(Fake()).plan("input",VISUAL)
        with self.assertRaises(PlanError):
            self.e.execute("escaped",Plan("segment",("follow_view",),"chat",3),frame=self.frame)
        with self.assertRaises(ValueError):
            self.e.execute("../etc",self.r.plan("深度补全",VISUAL),frame=self.frame)

    def test_brief_cap(self):
        with self.assertRaises(PlanError):
            self.r.plan("分析"*200,VISUAL)

    def test_no_target(self):
        self.m.segment=lambda *a:(np.zeros((0,6,8),dtype=bool),np.array([]))
        res=self.e.execute("none",self.r.plan("分割",VISUAL),frame=self.frame,target="x")
        self.assertEqual((res["status"],res["note"]),("REVIEW_PENDING","no_detection"))

    def test_explicit_sim(self):
        p=self.r.plan("",["reframe_sim"],"reframe_sim")
        res=self.e.execute("sim",p,station=VirtualStation())
        self.assertEqual(res["execution"]["status"],"VERIFIED_SIM")
        via_chat=self.e.execute("s",replace(p,source="chat"),station=VirtualStation())
        self.assertEqual(via_chat["execution"]["status"],"VERIFIED_SIM")
        with self.assertRaises(PlanError):
            self.e.execute("v",replace(p,source="chat"),frame=self.frame)

    def test_chat_one_call(self):
        class Provider:
            def __init__(self):
                self.queries=[]
            def choose(self,json_payload):
                self.queries.append(json_payload)
                return '{"choice":"locate"}'
        model=Provider()
        p=ReasoningAgent(model).plan("定位目标",VISUAL)
        self.e.execute("loc",p,frame=self.frame,target="target")
        self.assertEqual(len(model.queries),1)
        self.assertNotIn("rgb",model.queries[0])
        self.assertEqual(self.m.calls,["sam","depth"])

if __name__=="__main__":
    unittest.main()
