from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from dual_agent.ports import ForceSample
from dual_agent.reasoning import PlanError,VISUAL,ChatPlanner
from dual_agent.sim import VirtualStation
from dual_agent.system import DualAgent
from dual_agent.toolmaking import validate,ToolError
from dual_agent.vision_tools import RGBD
from tests.test_vision import FakeModels


class Scripted:
    def __init__(self,*responses):
        self.replies=list(responses)
        self.requests=[]
    def choose(self,data):
        self.requests.append(json.loads(data))
        if not self.replies:
            raise AssertionError("unexpected request")
        return json.dumps(self.replies.pop(0))

def spec(source,**outputs):
    return dict(name="measure_new",source=source,outputs=outputs)

def make(field):
    return {"choice":"create_tool","basis":"missing","requires":[field],"reason":"Missing metric "+field}

class Creation(unittest.TestCase):
    def setUp(self):
        work=TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root=Path(work.name)
        rgb=np.zeros((6,8,3),dtype=np.uint8)
        rgb[:,:3,0]=255
        rgb[:,3:,1]=255
        d=np.ones((6,8),np.float32)
        d[0,0]=np.nan
        self.frame=RGBD(rgb,d,np.array([[4.,0,4.],[0,4.,3.],[0,0,1.]]))
        self.m=FakeModels()
        self.agent=DualAgent(planner="local",models=self.m,runs=self.root)

    def test_offline_builder_and_persistent_reuse_with_new_data(self):
        goal="测量每个目标的外接框和宽高比"
        r=self.agent.run(goal,frame=self.frame,target="object")
        self.assertEqual(r["status"],"OBSERVED")
        self.assertEqual(r["plan"]["steps"],("segment","compute"))
        first,second=r["tool_result"]["rows"]
        self.assertEqual((first["width_px"],second["width_px"],first["height_px"]),(3,5,6))
        self.assertAlmostEqual(second["coverage"],5/8)
        other=DualAgent(planner="local",models=self.m,runs=self.root)
        frame=replace(self.frame,rgb=self.frame.rgb[:,::-1])
        next_run=other.observe(frame,brief=goal,target="object")
        self.assertTrue(next_run["tool_result"]["reused"])
        self.assertEqual(next_run["tool_result"]["rows"][0]["left"],5)
        self.assertEqual(self.m.calls,["sam","sam"])

    def test_provider_design_compiles_an_unregistered_metric(self):
        provider=Scripted(make("confidence_weighted"),spec("segment",span="max(u)-min(u)+1",density="area_px/(span*h)",
                                    confidence_weighted="density*score"))
        self.agent.reasoning.provider=provider
        r=self.agent.observe(self.frame,brief="计算置信度加权的局部区域密度",target="x")
        self.assertEqual(r["tool_result"]["rows"][0]["confidence_weighted"],.86)
        self.assertEqual(provider.requests[1]["mode"],"build_tool")
        self.assertIn("segment",provider.requests[1]["sources"])
        self.assertNotIn("force",provider.requests[1]["sources"])
        self.assertEqual(len(provider.requests),2)
        self.assertFalse(any("pixels" in str(q) for q in provider.requests))

    def test_local_composition_uses_requested_channels_and_statistics(self):
        r=self.agent.observe(self.frame,brief="每个目标红色通道和蓝色通道的均值和标准差",target="item")
        self.assertEqual(r["tool_result"]["rows"][0],dict(r_mean=255.,r_std=0.,b_mean=0.,b_std=0.))
        self.assertEqual(r["tool_result"]["rows"][1]["r_mean"],0.)

    def test_chat_switches_prompt_only_for_tool_design(self):
        def response(data):
            return json.dumps({"choices":[{"message":{"content":json.dumps(data)}}]}).encode()
        with patch.dict("os.environ",DUAL_CHAT_URL="http://localhost/chat",DUAL_CHAT_MODEL="stub"), \
                patch("dual_agent.reasoning.http.client.HTTPConnection") as client:
            self.agent.reasoning.provider=ChatPlanner()
            connection=client.return_value
            reply=connection.getresponse.return_value
            reply.status=200
            reply.read.side_effect=[response(make("peak")),response(spec("rgb",peak="max(r)"))]
            r=self.agent.observe(self.frame,brief="peak intensity")
            calls=[json.loads(c.args[2])["messages"] for c in connection.request.call_args_list]
        self.assertEqual(r["tool_result"]["rows"][0]["peak"],255.)
        self.assertIn("Reasoning Agent",calls[0][0]["content"])
        self.assertIn("create_tool",calls[0][0]["content"])
        self.assertIn("outputs",calls[1][0]["content"])
        self.assertEqual(json.loads(calls[1][1]["content"])["mode"],"build_tool")

    def test_identified_gap_triggers_creation_before_asking_human(self):
        self.agent.reasoning.provider=Scripted(make("contrast"),spec("rgb",contrast="std(g)"))
        r=self.agent.run("estimate green variation",frame=self.frame,job="v")
        self.assertAlmostEqual(r["tool_result"]["rows"][0]["contrast"],np.std(self.frame.rgb[...,1]))
        self.assertEqual(self.agent.control.status("v")["questions"],0)
        self.assertEqual(self.m.calls,[])

    def test_bad_design_is_corrected_before_computation(self):
        provider=Scripted(make("box"),spec("segment",box="min(wrong)"),spec("segment",box="min(u)"))
        self.agent.reasoning.provider=provider
        r=self.agent.observe(self.frame,brief="left edge",target="object")
        self.assertEqual(r["status"],"OBSERVED")
        self.assertIn("unknown_array",provider.requests[-1]["error"])
        self.assertTrue(any(e["event"]=="tool_design_rejected" for e in r["events"]))
        self.assertEqual(self.m.calls,["sam"])

    def test_runtime_repair_reuses_observations_and_caches_only_repaired_tool(self):
        provider=Scripted(make("density"),spec("segment",density="area_px/(w-w)"),
                          spec("segment",density="area_px/(w*h)"))
        self.agent.reasoning.provider=provider
        r=self.agent.observe(self.frame,brief="区域密度",target="object")
        self.assertEqual(r["tool_result"]["rows"][0]["density"],3/8)
        self.assertIn("ZeroDivisionError",provider.requests[-1]["error"])
        self.assertEqual(self.m.calls,["sam"])
        again=self.agent.observe(self.frame,brief="区域密度",target="object")
        self.assertTrue(again["tool_result"]["reused"])
        self.assertEqual(len(provider.requests),3)
        self.assertEqual(self.m.calls,["sam","sam"])

    def test_incompatible_or_unsafe_tool_rejected(self):
        for expr in ("__import__('os')","(1).__class__","open('test')","max(u[0])","lambda: w",
                     "r*2","w**w","w*1e309","[w]*100","max(normal)","123","w if 1 else 0"):
            with self.subTest(expr=expr),self.assertRaises(ToolError):
                validate(spec("segment",value=expr),["segment"])
        provider=Scripted(make("peak"),spec("force",peak="normal"),spec("motion",value="slot"))
        self.agent.reasoning.provider=provider
        with self.assertRaises(PlanError):
            self.agent.observe(self.frame,brief="bad",target="x")
        self.assertEqual(self.m.calls,[])
        self.assertFalse((self.root/"generated_tools").exists())

    def test_rejects_injected_movement_in_derived_plan(self):
        plan=self.agent.reasoning.plan("计算平均亮度",VISUAL)
        with self.assertRaises(PlanError):
            self.agent.execution.execute("forged",replace(plan,steps=("follow_view",)),frame=self.frame)

    def test_failed_execution_is_not_cached(self):
        provider=Scripted(make("x"),spec("rgb",x="w/0"),spec("rgb",x="sqrt(-h)"))
        self.agent.reasoning.provider=provider
        r=self.agent.observe(self.frame,brief="no result")
        self.assertEqual(r["status"],"WAITING_FOR_INPUT")
        self.assertNotIn("tool_result",r)
        self.assertFalse((self.root/"generated_tools").exists())

    def test_rgb_no_target_does_not_request_segmentation(self):
        r=self.agent.observe(RGBD(self.frame.rgb,None,None),brief="计算图像平均亮度")
        self.assertEqual(r["status"],"OBSERVED")
        self.assertEqual(self.m.calls,[])
        self.assertAlmostEqual(r["tool_result"]["rows"][0]["luma"],255*(.299*3+.587*5)/8)

    def test_raw_and_fused_depth_have_distinct_sources(self):
        r=self.agent.observe(self.frame,brief="统计深度缺失率")
        self.assertAlmostEqual(r["tool_result"]["rows"][0]["missing_ratio"],1/48)
        self.assertEqual(self.m.calls,[])
        self.agent.reasoning.provider=Scripted(make("surface_span_m"),spec("locate",surface_span_m="max(x)-min(x)"))
        xyz=self.agent.observe(self.frame,brief="估计表面横向跨度",target="object")
        self.assertEqual(len(xyz["tool_result"]["rows"]),2)
        self.assertEqual(self.m.calls,["sam","depth"])

    def test_sim_force_tool_has_no_motion_side_effect(self):
        s=VirtualStation()
        s.force=lambda:ForceSample(s.snapshot(),s.now(),3.,4.)
        report=self.agent.run("合力幅值",station=s)
        self.assertEqual(report["tool_result"]["rows"][0]["magnitude"],5.)
        self.assertEqual(s.sent,[])
        self.assertEqual(report["execution"]["submissions"],0)

    def test_mid_task_tool_returns_result_to_next_action(self):
        provider=Scripted({"choice":"probe_sim"},{"choice":"probe"},
                          {**make("norm"),"need":"测量上次力偏差模长"},
                          spec("feedback",norm="hypot(previous_force_normal,previous_force_lateral)"),
                          {"choice":"adjust_probe"})
        self.agent.reasoning.provider=provider
        s=VirtualStation()
        r=self.agent.simulate(station=s,brief="试探接触")
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(len(s.sent),4)
        self.assertAlmostEqual(provider.requests[-1]["derived"]["norm"],math.hypot(.5,-1))
        self.assertNotIn("create_tool",provider.requests[-1]["allowed"])
        self.assertTrue(any(e["event"]=="tool_result" for e in r["events"]))

    def test_corrupt_cache_rebuilds(self):
        first=self.agent.observe(self.frame,brief="平均亮度")
        path=next((self.root/"generated_tools").glob("*.json"))
        path.write_text("corrupt")
        second=self.agent.observe(self.frame,brief="平均亮度")
        self.assertEqual(first["tool_result"]["rows"],second["tool_result"]["rows"])
        self.assertFalse(second["tool_result"]["reused"])
