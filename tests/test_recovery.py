"""Deterministic read failures and protection against side-effect replays."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import numpy as np

from dual_agent.reasoning import ReasoningAgent,PlanError
from dual_agent.service import ServiceError
from dual_agent.sim import VirtualStation
from dual_agent.supervision import ProgressSupervisor,RecoveryManager,NeedsRepair
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD
from tests.test_vision import FakeModels


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        work=TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root=Path(work.name)
        rgb=np.full((6,8,3),45,dtype=np.uint8)
        rgb[2:5,3:6]=120
        d=np.ones(rgb.shape[:2],np.float32)
        d[0,0]=np.nan
        self.frame=RGBD(rgb,d,np.array([[4.,0,4.],[0.,4.,3.],[0,0,1.]]))
        self.m=FakeModels()
        self.agent=DualAgent(planner="local",runs=self.root,models=self.m)

    def locate(self,job="run",**kwargs):
        return self.agent.observe(self.frame,task="locate",job=job,target="item",**kwargs)

    def simulate(self,s,job="sim"):
        plan=self.agent.reasoning.plan("",["reframe_sim"],"reframe_sim")
        return self.agent.execution.execute(job,plan,station=s)

    def test_transient_is_local(self):
        self.m.refine=Mock(side_effect=[TimeoutError(),np.ones((6,8),np.float32)])
        report=self.locate()
        p=report["progress"]
        self.assertEqual(report["status"],"OBSERVED")
        self.assertEqual((p["rounds"],p["expected_rounds"],p["recovery_count"],p["replans"]),(4,3,1,0))
        self.assertEqual(self.m.calls,["sam"])
        self.assertEqual(p["remaining"],[])
        self.assertTrue(p["advice_resolved"])
        self.assertEqual(p["last_advice"]["recommended"],"retry_read")

    def test_signature_repair(self):
        original=self.m.refine
        def keyword_only(*,frame):
            self.assertTrue(frame.rgb.flags.c_contiguous)
            self.assertEqual(frame.depth_m.dtype,np.float32)
            return original(frame)
        self.m.refine=keyword_only
        self.frame=replace(self.frame,rgb=self.frame.rgb[:,::-1],depth_m=self.frame.depth_m.astype(float))
        report=self.locate()
        self.assertEqual(report["status"],"OBSERVED")
        self.assertEqual(report["progress"]["methods"]["refine"],"normalize")

    def test_strict_feedback_to_reasoner(self):
        original=self.m.refine
        self.m.refine=Mock(side_effect=RuntimeError("PRIVATE-DIAGNOSTIC"))
        self.m.refine_alt=original
        provider=Mock()
        provider.choose.return_value='{"choice":"refine_alt"}'
        self.agent.reasoning.provider=provider
        r=self.locate()
        self.assertEqual((r["status"],self.m.refine.call_count),("OBSERVED",2))
        data=provider.choose.call_args[0][0]
        self.assertLessEqual(len(data.encode()),1536)
        self.assertNotIn("PRIVATE-DIAGNOSTIC",data)
        msg=json.loads(data)
        self.assertEqual((msg["severity"],msg["same_error"],msg["stalled"]),("strict",2,2))
        self.assertEqual(msg["completed"],["segment"])
        self.assertEqual(msg["evidence"]["segment"]["instances"],2)
        self.assertEqual(msg["tried"],["lingbot_depth","retry_read"])
        self.assertNotIn("forbidden",msg)
        self.assertTrue(msg["if_miss"] and msg["required"] and msg["instruction"])
        self.assertNotIn("lingbot_depth",msg["allowed"])
        self.assertEqual(r["progress"]["methods"]["refine"],"refine_alt")

    def test_missing_module_goes_direct_to_alt(self):
        self.m.segment_alt=self.m.segment
        self.m.segment=Mock(side_effect=ModuleNotFoundError(name="test_backend"))
        r=self.locate()
        self.assertEqual(r["status"],"OBSERVED")
        self.assertEqual(self.m.segment.call_count,1)
        msg=r["progress"]["last_advice"]
        self.assertEqual(msg["detail"],{"module":"test_backend"})
        self.assertEqual((msg["code"],msg["recommended"]),("dependency_missing","segment_alt"))
        self.assertTrue(msg["location"])

    def test_provider_cannot_inject_action_or_abort(self):
        for i,reply in enumerate(['{"choice":"submit"}','{"choice":"review"}',
                                  '{"choice":"refine_alt","cmd":"run"}',TimeoutError()]):
            provider=Mock()
            if isinstance(reply,Exception):
                provider.choose.side_effect=reply
            else:
                provider.choose.return_value=reply
            self.agent.reasoning.provider=provider
            self.m.refine_alt=FakeModels().refine
            self.m.refine=Mock(side_effect=ServiceError("ModuleNotFoundError"))
            r=self.locate(job="t"+str(i))
            self.assertEqual(r["status"],"OBSERVED")
            self.assertEqual(self.m.refine.call_count,1)
            provider.choose.assert_not_called()
            # With two choices remaining after local repair fails, check R cannot
            # inject an unregistered action or end the task.
            events=[]
            progress=ProgressSupervisor(["refine"],lambda e,**kw:events.append(e))
            manager=RecoveryManager(progress,self.agent.reasoning)
            msg=progress.advise("refine","invalid_result",["refine_alt","local_holes"])
            self.assertEqual(manager.select(msg),"refine_alt")
            provider.choose.assert_called_once()
            self.assertIn("replan_rejected",events)

    def test_partial_result_and_resume(self):
        old=self.m.refine
        self.m.refine=Mock(side_effect=ImportError())
        first=self.locate()
        self.assertEqual(first["status"],"WAITING_FOR_INPUT")
        self.assertEqual(first["progress"]["remaining"],["refine","project"])
        self.assertEqual(first["progress"]["completed"],["segment"])
        self.assertTrue(first["partial_geometry"])
        self.assertTrue(first["objects"][0]["median_raw_camera_m"])
        self.assertEqual(self.m.refine.call_count,1)
        self.m.refine=old
        self.assertTrue(self.locate()["replayed"])
        with self.assertRaises(ValueError):
            self.locate(resume=True,threshold=.4)
        r=self.locate(resume=True)
        self.assertEqual((r["status"],r["progress"]["methods"]["segment"]),("OBSERVED","checkpoint"))
        self.assertEqual(self.m.calls,["sam","depth"])
        self.assertFalse(r["partial_geometry"])
        self.assertTrue(self.locate(resume=True)["replayed"])

    def test_depth_survives_failed_segment(self):
        old=self.m.segment
        self.m.segment=Mock(side_effect=ModuleNotFoundError())
        first=self.locate()
        self.assertEqual(first["status"],"WAITING_FOR_INPUT")
        self.assertEqual(first["progress"]["completed"],["refine"])
        self.m.segment=old
        r=self.locate(resume=True)
        self.assertEqual(self.m.calls,["depth","sam"])
        self.assertEqual(r["status"],"OBSERVED")

    def test_bad_artifact_recomputed(self):
        with patch.object(self.m,"refine",side_effect=MemoryError()):
            report=self.locate()
        Path(report["evidence"]).write_bytes(b"not an array")
        r=self.locate(resume=True)
        self.assertEqual(r["status"],"OBSERVED")
        self.assertEqual(self.m.calls,["sam","sam","depth"])
        self.assertTrue(any(x["event"]=="checkpoint_rejected" for x in r["events"]))

    def test_degraded_is_explicit_and_never_overwrites_raw(self):
        d=self.frame.depth_m
        d[3,4]=0
        d[2,1]=0
        d[2,2]=2
        with patch.object(self.m,"refine",side_effect=MemoryError()) as fail:
            r=self.locate()
        self.assertEqual(fail.call_count,1)
        self.assertEqual((r["status"],r["filled_pixels"]),("DEGRADED",1))
        self.assertEqual(r["progress"]["remaining"],["refine","project"])
        with np.load(r["evidence"],allow_pickle=False) as z:
            self.assertNotIn("depth_predicted_m",z)
            self.assertEqual(z["depth_interpolated_m"][3,4],1.)
            np.testing.assert_array_equal(z["depth_fused_m"][d>0],d[d>0])
        self.assertEqual(self.locate(resume=True)["status"],"OBSERVED")
        self.assertEqual(self.m.calls,["sam","depth"])

    def test_projection_fallback(self):
        reference=self.locate(job="normal")
        with patch("dual_agent.vision_tools.region_estimate",side_effect=AttributeError()):
            r=self.locate()
        self.assertEqual(r["progress"]["methods"]["project"],"ray_projection")
        self.assertEqual(r["status"],"OBSERVED")
        np.testing.assert_allclose(r["objects"][0]["median_fused_camera_m"],
                                   reference["objects"][0]["median_fused_camera_m"])

    def test_compressor_error(self):
        with patch("dual_agent.execution.np.savez_compressed",side_effect=RuntimeError()):
            r=self.locate()
        self.assertEqual((r["status"],self.m.calls),("OBSERVED",["sam","depth"]))
        with np.load(r["evidence"],allow_pickle=False) as z:
            self.assertIn("masks",z)
        self.assertFalse(list((self.root/"run").glob("*.tmp")))

    def test_mixed_instances_rejected(self):
        self.m.instance="a"
        def changed(frame):
            self.m.instance="b"
            return FakeModels().refine(frame)
        self.m.refine=changed
        r=self.locate()
        self.assertEqual(r["incomplete"]["refine"],"service_changed")
        self.assertEqual(r["status"],"WAITING_FOR_INPUT")
        self.assertTrue(r["partial_geometry"])

    def test_two_timeouts_recover_only_with_fresh_service_evidence(self):
        self.m.instance="live"
        self.m.current_instance=Mock(return_value="live")
        self.m.refine=Mock(side_effect=[TimeoutError(),TimeoutError(),np.ones((6,8),np.float32)])
        r=self.locate()
        self.m.current_instance.assert_called_once()
        self.assertEqual(self.m.refine.call_count,3)
        self.assertEqual(r["status"],"OBSERVED")
        self.assertEqual(r["progress"]["methods"]["refine"],"service_recheck")
        self.assertEqual(self.m.calls,["sam"])

    def test_failed_probe_prevents_repeat(self):
        self.m.instance="live"
        self.m.current_instance=Mock(return_value="different")
        self.m.refine=Mock(side_effect=TimeoutError())
        r=self.locate()
        self.assertEqual(r["status"],"WAITING_FOR_INPUT")
        self.assertEqual(self.m.refine.call_count,2)
        self.assertEqual(r["progress"]["last_advice"]["code"],"service_changed")

    def test_resume_only_for_known_read_jobs(self):
        with self.assertRaises(ValueError):
            self.locate(resume=True)
        p=ReasoningAgent().plan("",["reframe_sim"],"reframe_sim")
        with self.assertRaises(PlanError):
            self.agent.execution.execute("job",p,station=VirtualStation(),resume=True)

    def test_limited_replans_and_recovery(self):
        p=ProgressSupervisor(["segment","refine","project","observe"],lambda *a,**kw:None,extra=3)
        manager=RecoveryManager(p,ReasoningAgent())
        def fail():
            raise ImportError()
        for stage in p.steps[:3]:
            self.assertEqual(manager.read(stage,"tool",fail,alternatives={"refresh":lambda:1}),1)
        with self.assertRaises(NeedsRepair):
            manager.read("observe","tool",fail,alternatives={"refresh":lambda:1})
        self.assertEqual((p.recoveries,p.replans),(3,0))
        q=ProgressSupervisor(["segment"],lambda *a,**kw:None)
        r=Mock()
        r.replan.return_value="contrast"
        m=RecoveryManager(q,r)
        for _ in range(3):
            m.select({"stage":"segment","allowed":["contrast","refresh"]})
        self.assertEqual((r.replan.call_count,q.replans),(2,2))
        self.assertEqual(p.alerts[-1]["severity"],"critical")

    def test_default_stage_allowances_are_independent(self):
        p=ProgressSupervisor(["segment","refine"],lambda *a,**kw:None)
        for _ in range(p.extra):
            p.charge_recovery("segment")
        self.assertEqual(p.remaining_recovery("segment"),0)
        self.assertEqual(p.remaining_recovery("refine"),p.extra)
        self.assertTrue(p.charge_replan("segment"))
        self.assertTrue(p.charge_replan("segment"))
        self.assertFalse(p.charge_replan("segment"))
        self.assertTrue(p.charge_replan("refine"))
        self.assertEqual(p.summary()["stage_replans"],{"segment":2,"refine":1})

    def test_sim_camera_recovers_after_dispatch_without_repeat(self):
        station=VirtualStation()
        capture=station.capture
        failed=[]
        def flaky():
            if station.sent and not failed:
                failed.append(True)
                raise TimeoutError()
            return capture()
        station.capture=flaky
        r=self.simulate(station)
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(r["progress"]["recovery_count"],1)
        self.assertEqual(len(station.sent),1)

    def test_sim_no_retry_on_submit_exception(self):
        station=VirtualStation()
        station.submit=Mock(side_effect=RuntimeError())
        r=self.simulate(station)
        self.assertEqual(r["execution"]["status"],"RECONCILE")
        self.assertEqual(r["progress"]["last_advice"]["recommended"],"reconcile")
        self.assertEqual(r["progress"]["recovery_count"],0)
        self.assertEqual(station.submit.call_count,1)
        self.assertEqual(self.simulate(station,"other")["execution"]["status"],"RECONCILE")
        self.assertEqual(station.submit.call_count,1)

    def test_sim_stalled_route_never_submits(self):
        station=VirtualStation()
        station.next_view=lambda source,goal:source.slot
        r=self.simulate(station)
        self.assertFalse(station.sent)
        msg=r["progress"]["last_advice"]
        self.assertEqual((msg["stage"],msg["code"],msg["severity"]),("follow_view","no_progress","critical"))
        self.assertEqual(msg["missing"],["follow_view","verify_frame"])
        self.assertEqual(msg["evidence"]["measure"]["precision"],"fine")

    def test_sim_cannot_reuse_stale_advice(self):
        s=VirtualStation(sensor="dim")
        def delayed(advice):
            s.change(scene=s.state.scene+1)
            return advice["recommended"]
        with patch.object(RecoveryManager,"select",side_effect=delayed):
            report=self.simulate(s)
        self.assertEqual(report["execution"]["note"],"stale_advice")
        self.assertFalse(s.sent)
