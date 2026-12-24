import json
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import numpy as np

from dual_agent.autonomy import MissionControl
from dual_agent.journal import Journal
from dual_agent.runtime import LocalExecutor
from dual_agent.sim import VirtualStation
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD
from tests.test_vision import FakeModels

class AutonomousTests(unittest.TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path=root.name
        self.agent=DualAgent(planner="local",runs=root.name,models=FakeModels())

    def test_force_goal_works_with_only_a_bearing(self):
        station=VirtualStation(sensor="bad_depth",contact_slot=1)
        r=self.agent.run("根据力觉找到接触位置",station=station,job="auto")
        self.assertEqual(r["plan"]["recipe"],"probe_sim")
        p=r["progress"]
        self.assertEqual(p["evidence"]["measure"]["precision"],"bearing")
        self.assertEqual(p["evidence"]["probe_cycle"]["tried"],[3,2,1])
        self.assertEqual(p["evidence"]["probe_cycle"]["accepted_slot"],1)
        self.assertFalse(station.state.extended)
        self.assertEqual((station.state.slot,len(station.sent)),(0,6))
        events=[e["event"] for e in r["events"]]
        self.assertLess(events.index("retreated"),events.index("recalculate"))
        self.assertLess(events.index("recalculate"),events.index("motion_request",events.index("retreated")))
        self.assertEqual(self.agent.control.status("auto")["questions"],0)
        self.assertEqual(self.agent.control.status("auto")["state"],"COMPLETED")

    def test_all_candidate_and_contact_positions(self):
        for view in range(4):
            for contact in range(4):
                s=VirtualStation(target_slot=view,contact_slot=contact,sensor="partial")
                r=self.agent.simulate(brief="力反馈试探",station=s)
                self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
                self.assertEqual(r["progress"]["evidence"]["probe_cycle"]["accepted_slot"],contact)
                self.assertEqual(len(s.sent),2*(1+abs(contact-view)))
                self.assertEqual(s.state.slot,0)

    def test_split_route_rechecks_observation(self):
        s=VirtualStation(batch=False,sensor="bad_depth",target_slot=3,contact_slot=0)
        r=self.agent.simulate(brief="感知受力位置",station=s)
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(r["progress"]["evidence"]["probe_cycle"]["tried"],[3,2,1,0])
        self.assertFalse(s.state.extended)

    def test_contact_brief_on_rgb_proposes_but_does_not_submit(self):
        self.agent.execution.models.segment=lambda *a:(np.ones((1,4,4),bool),np.array([.9]))
        frame=RGBD(np.ones((4,4,3),np.uint8),None,None)
        r=self.agent.observe(frame,brief="根据当前目标进行试探",target="item")
        self.assertEqual(r["next_action"]["action"],"probe")
        self.assertEqual(r["next_action"]["scope"],"proposal_only")
        self.assertFalse(any(e["event"]=="receipt" for e in r["events"]))

    def test_chat_decides_and_executor_moves(self):
        requests=[]
        def decide(payload):
            req=json.loads(payload)
            requests.append(req)
            if req.get("mode")!="next_action":
                self.assertIn("probe_sim",req["allowed"])
                return '{"choice":"probe_sim"}'
            if "move_view" in req["allowed"]:
                return '{"choice":"move_view"}'
            return json.dumps({"choice":req["recommended"]})
        provider=Mock()
        provider.choose.side_effect=decide
        self.agent.reasoning.provider=provider
        r=self.agent.simulate(brief="根据力反馈判断是否接触")
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual([x["action"] for x in r["events"] if x["event"]=="motion_proposal"],
                         ["move_view","probe","adjust_probe"])
        self.assertEqual(requests[-1]["evidence"]["previous_force"]["lateral"],-1)
        self.assertEqual(requests[-1]["evidence"]["tried"],[3])
        for req in requests:
            self.assertNotIn("forbidden",req)
            self.assertNotIn("禁止",json.dumps(req,ensure_ascii=False))
            self.assertNotIn("contact_slot",json.dumps(req))

    def test_tool_failure_in_contact_returns_before_wait(self):
        s=VirtualStation()
        s.force=Mock(side_effect=RuntimeError("lost sensor"))
        r=self.agent.simulate(task="probe_sim",station=s)
        self.assertEqual(r["execution"]["status"],"WAITING_FOR_INPUT")
        self.assertEqual(len(s.sent),2)
        self.assertEqual((s.state.slot,s.state.extended),(0,False))
        self.assertEqual(s.force.call_count,2)

    def test_stale_force_never_counts_as_contact(self):
        s=VirtualStation()
        original=s.force
        s.force=lambda:replace(original(),captured=0.)
        r=self.agent.simulate(task="probe_sim",station=s)
        self.assertEqual(r["execution"]["status"],"WAITING_FOR_INPUT")
        self.assertEqual(len(s.sent),2)
        self.assertFalse(s.state.extended)

    def test_unknown_receipt_does_not_trigger_a_second_write(self):
        s=VirtualStation(fault="lost")
        r=self.agent.simulate(task="probe_sim",station=s)
        self.assertEqual((r["execution"]["status"],len(s.sent)),("RECONCILE",1))
        self.assertNotIn("force",[e["event"] for e in r["events"]])

    def test_reserve_both_directions(self):
        db=Journal()
        self.addCleanup(db.close)
        s=VirtualStation()
        r=LocalExecutor(s,s,db,max_commands=1).run("limited","probe_sim")
        self.assertEqual((r.note,len(s.sent)),("probe_return_budget",0))

    def test_advice_when_visual_depth_is_incomplete(self):
        self.agent.execution.models.refine=Mock(side_effect=ImportError())
        self.agent.execution.models.segment=lambda *a:(np.ones((1,4,4),bool),np.array([.9]))
        frame=RGBD(np.ones((4,4,3),np.uint8),np.ones((4,4),float),np.eye(3))
        r=self.agent.observe(frame,task="locate",target="object")
        self.assertEqual(r["next_action"]["action"],"probe")
        self.assertEqual(r["next_action"]["scope"],"proposal_only")
        self.assertTrue(r["partial_geometry"])

    def test_wait_replan_resume_with_same_mission(self):
        station=VirtualStation(sensor="empty")
        paused=[]
        def help_once(state):
            paused.append(state)
            self.assertEqual(len(station.sent),3)
            other=MissionControl(self.path)
            self.assertEqual(other.status("assist")["state"],"PAUSED")
            with self.assertRaises(ValueError):
                self.agent.execution.run(job="assist",task="inspect",station=station)
            other.advise("assist","使用当前图像方向和力觉试探",sensor="bad_depth")
        r=self.agent.run("尝试接触",station=station,job="assist",on_pause=help_once)
        self.assertEqual(r["mission_job"],"assist")
        self.assertEqual(len(paused),1)
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(self.agent.control.status("assist")["state"],"COMPLETED")
        self.assertEqual(len(set(station.sent)),len(station.sent))

    def test_changed_condition_resumes_without_reply(self):
        s=VirtualStation(sensor="empty")
        def change_scene(state):
            s.sensor="partial"
        r=self.agent.run("试探位置",station=s,job="scene",on_pause=change_scene)
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")

    def test_unclear_goal_can_be_clarified(self):
        def clarify(state):
            self.agent.control.advise(state["job"],"通过力觉试探判断接触位置")
        r=self.agent.run("完成任务",job="clarify",on_pause=clarify)
        self.assertEqual(r["plan"]["recipe"],"probe_sim")

    def test_bad_initial_provider_recovers_locally(self):
        self.agent.reasoning.provider=Mock()
        self.agent.reasoning.provider.choose.side_effect=TimeoutError()
        r=self.agent.run("移动视角",job="routing")
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(self.agent.control.status("routing")["questions"],0)

    def test_waiting_for_handoff_is_not_movement_authority(self):
        s=VirtualStation()
        s.change(occupied=True)
        def handoff(state):
            self.assertFalse(s.sent)
            self.assertEqual(state["outcome"],"WAIT_HANDOFF")
            s.change(occupied=False)
        r=self.agent.run("试探位置",station=s,job="work",on_pause=handoff)
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
