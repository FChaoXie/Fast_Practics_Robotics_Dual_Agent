import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from dual_agent.journal import Journal
from dual_agent.perception import Vision,Issue
from dual_agent.runtime import LocalExecutor
from dual_agent.sim import VirtualStation
from dual_agent.reasoning import ReasoningAgent as StubPlanner

class Tests(unittest.TestCase):
    def setUp(self):
        self.db=Journal()
        self.addCleanup(self.db.close)

    def execute(self,station,goal="reframe_sim",job="x",brief=None,**kwargs):
        if brief is None:
            brief="检查当前画面的目标质量" if goal=="survey" else ""
        return LocalExecutor(station,station,self.db,**kwargs).run(job,goal,brief=brief)

    def test_local_no_rpc(self):
        s=VirtualStation()
        report=self.execute(s,"inspect",planner=StubPlanner())
        self.assertEqual((report.status,report.planner_calls,report.measurements,report.captures,
                          report.cache_hits,report.submissions),("VERIFIED_SIM",0,1,1,1,0))
        p=next(e for e in self.db.events("x") if e["event"]=="measurement")
        np.testing.assert_allclose(p["xyz_camera_m"],[.144,0.,.6],atol=1e-6)

    def test_preview_never_submits(self):
        s=VirtualStation()
        s.change(permit=False)
        r=self.execute(s,"preview")
        self.assertEqual((r.status,s.previews,s.sent),("VERIFIED_SIM",1,[]))

    def test_grouping_preserves_local_checks(self):
        for b,count in [(True,1),(False,3)]:
            s=VirtualStation(batch=b)
            r=self.execute(s,job=str(b))
            self.assertEqual((r.status,r.submissions,s.interlocks,s.previews,r.planner_calls),
                             ("VERIFIED_SIM",count,3,count,0))
            self.assertEqual(r.captures,1+count)

    def test_no_motion_if_already_there(self):
        s=VirtualStation()
        s.change(slot=3)
        r=self.execute(s)
        self.assertEqual((r.status,r.submissions),("VERIFIED_SIM",0))

    def test_receipt_not_goal(self):
        s=VirtualStation()
        original=s.capture
        def off_center():
            f=original()
            if not s.sent:
                return f
            return replace(f,rgb=np.roll(f.rgb,6,axis=1),depth_m=np.roll(f.depth_m,6,axis=1))
        s.capture=off_center
        self.assertEqual(self.execute(s).status,"REVIEW_PENDING")

    def test_observation_sets_destination(self):
        for target in range(4):
            s=VirtualStation(target_slot=target)
            r=self.execute(s,job=str(target))
            self.assertEqual((r.status,s.state.slot,s.interlocks),("VERIFIED_SIM",target,target))

    def test_change_between_segments(self):
        s=VirtualStation(batch=False)
        original=s.capture
        def changed():
            if s.sent:
                s.target_slot=2
            return original()
        s.capture=changed
        r=self.execute(s)
        self.assertEqual((r.note,len(s.sent)),("target_changed",1))

    def test_altered_snapshot(self):
        s=VirtualStation(fault="changed")
        self.assertEqual(self.execute(s).status,"BLOCKED")
        self.assertFalse(s.sent)

    def test_capability_preflight(self):
        s=VirtualStation()
        s.capabilities=frozenset({"observe"})
        r=self.execute(s)
        self.assertEqual((r.note,r.captures,r.submissions),("missing_capability",0,0))

    def test_recovery(self):
        s=VirtualStation(sensor="transient")
        r=self.execute(s,"inspect")
        self.assertEqual((r.status,s.captures,r.planner_calls),("VERIFIED_SIM",2,0))

    def test_orientation_from_pixels_without_depth(self):
        s=VirtualStation(sensor="bad_depth")
        r=self.execute(s)
        self.assertEqual((r.status,r.captures,r.submissions),("VERIFIED_SIM",2,1))
        self.assertIsNone(next(e for e in self.db.events("x") if e["event"]=="measurement")["xyz_camera_m"])

    def test_coarse_can_reframe(self):
        s=VirtualStation(sensor="partial")
        self.assertEqual(self.execute(s,"preview","a").status,"VERIFIED_SIM")
        self.assertEqual(self.execute(s).status,"VERIFIED_SIM")
        self.assertEqual(len(s.sent),1)

    def test_ambiguous_no_averaging(self):
        s=VirtualStation(sensor="ambiguous")
        r=self.execute(s)
        self.assertEqual((r.status,r.note,r.submissions),("BLOCKED","ambiguous",3))
        self.assertFalse(s.state.extended)

    def test_bounded_context(self):
        s=VirtualStation(sensor="dim")
        for i in range(200):
            self.db.log("x","old",text="history"*200)
        r=self.execute(s,"survey",planner=StubPlanner())
        self.assertEqual((r.status,r.planner_calls,s.captures),("VERIFIED_SIM",1,1))
        self.assertLessEqual(r.max_context_bytes,768)
        req=next(e["data"] for e in self.db.events("x") if e["event"]=="plan_request")
        self.assertNotIn("history",json.dumps(req))

    def test_context_overflow(self):
        r=self.execute(VirtualStation(sensor="dim"),"survey",planner=StubPlanner(),context_limit=10)
        self.assertEqual((r.note,r.planner_calls),("context_budget",0))

    def test_bad_planner(self):
        class Bad:
            def choose(self,context_json):
                return '{"choice":"inspect","extra":"do something"}'
        r=self.execute(VirtualStation(sensor="dim"),"survey",planner=Bad())
        self.assertEqual((r.status,r.submissions,r.planner_calls),("BLOCKED",0,1))

    def test_late_planner(self):
        s=VirtualStation(sensor="dim")
        class Late:
            def choose(self,context_json):
                s.change(scene=5)
                return '{"choice":"inspect"}'
        self.assertEqual(self.execute(s,"survey",planner=Late()).note,"stale_advice")

    def test_dim_local_fallback(self):
        r=self.execute(VirtualStation(sensor="dim"),"inspect",planner=StubPlanner())
        self.assertEqual((r.planner_calls,r.measurements,r.captures,r.status),(0,2,1,"VERIFIED_SIM"))

    def test_planner_can_choose_virtual_motion(self):
        class Override:
            def choose(self,context_json):
                return '{"choice":"reframe_sim"}'
        s=VirtualStation()
        self.assertEqual(self.execute(s,"survey",brief="移动视角",planner=Override()).status,"VERIFIED_SIM")
        self.assertEqual(len(s.sent),1)

    def test_duplicate_job(self):
        s=VirtualStation()
        self.execute(s)
        r=self.execute(s)
        self.assertEqual((r.submissions,len(s.sent)),(0,1))

    def test_unknown_survives_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"events.sqlite"
            s=VirtualStation(fault="timeout")
            for job in ["x","other"]:
                db=Journal(path)
                try:
                    r=LocalExecutor(s,s,db).run(job,"reframe_sim")
                    self.assertEqual(r.status,"RECONCILE")
                finally:
                    db.close()
            self.assertEqual(len(s.sent),1)

    def test_permit(self):
        s=VirtualStation()
        s.change(permit=False)
        self.assertEqual((self.execute(s).note,s.sent),("no_permission",[]))

    def test_handoff(self):
        s=VirtualStation()
        s.change(occupied=True)
        self.assertEqual((self.execute(s).status,s.sent),("WAIT_HANDOFF",[]))

    def test_interrupted(self):
        s=VirtualStation(fault="interrupted")
        self.assertEqual((self.execute(s).status,s.state.slot,len(s.sent)),("SAFETY_HOLD",1,1))

    def test_lost_or_false_ack(self):
        for fault in ("lost","false_ack"):
            s=VirtualStation(fault=fault)
            db=Journal()
            try:
                self.assertEqual(LocalExecutor(s,s,db).run("x","reframe_sim").status,"RECONCILE")
                self.assertEqual(len(s.sent),1)
            finally:
                db.close()

    def test_expiry_and_invalidation(self):
        clock=[0.]
        now=lambda:clock[0]
        s=VirtualStation(now=now)
        v=Vision(s,now=now)
        v.get(s.snapshot())
        for i,(key,val) in enumerate([("calibration",2),("epoch",3),("scene",2),("slot",1)]):
            s.change(**{key:val})
            v.get(s.snapshot())
            self.assertEqual(v.captures,i+2)
        clock[0]+=2
        v.get(s.snapshot())
        self.assertEqual(v.captures,6)

    def test_limit(self):
        s=VirtualStation(batch=False)
        r=self.execute(s,max_commands=1)
        self.assertEqual((r.status,len(s.sent)),("BLOCKED",1))

if __name__=="__main__":
    unittest.main()
