"""Forecasts belong to a mission and never consume a separate model request."""
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from dual_agent.creation import equivalent
from dual_agent.reasoning import PlanError
from dual_agent.sim import VirtualStation
from dual_agent.supervision import ReasoningRounds
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD
from tests.test_toolmaking import Scripted, make, spec
from tests.test_vision import FakeModels


class Rounds(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models=FakeModels()
        self.agent=DualAgent(runs=tmp.name,models=self.models,planner="local")

    def replies(self,*answers):
        provider=Scripted(*answers)
        self.agent.reasoning.provider=provider
        return provider.requests

    def test_estimate_revision_and_ten_round_boundary(self):
        requests=self.replies(dict(choice="probe_sim",estimated_rounds=18),
                              dict(choice="probe",estimated_rounds=13),
                              dict(choice="adjust_probe",estimated_rounds=500))
        out=self.agent.simulate(brief="根据力觉进行试探")
        self.assertEqual(out["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(out["execution"]["planner_calls"],3)
        self.assertEqual([x["round"] for x in requests],[1,2,3])
        self.assertEqual([x["request_estimate"] for x in requests],[True,True,False])
        self.assertEqual([x["expected_rounds"] for x in requests],[None,18,13])
        self.assertIn("estimated_rounds",requests[0]["round_instruction"])
        self.assertIn("复核",requests[1]["round_instruction"])
        self.assertNotEqual(requests[1].get("severity"),"strict")
        last=requests[-1]
        self.assertEqual(last["severity"],"strict")
        self.assertEqual(last["rounds_left"],10)
        for phrase in ("第 3 轮","13 轮","只剩下 10 轮","保证安全和任务成功率"):
            self.assertIn(phrase,last["round_instruction"])
        state=out["progress"]["reasoning"]
        self.assertEqual((state["initial_estimate"],state["expected_rounds"],state["estimated_at"]),(18,13,2))
        self.assertEqual(out["plan"]["reasoning"]["expected_rounds"],18)
        self.assertEqual(out["progress"]["expected_rounds"],3)
        self.assertTrue(any(e["event"]=="reasoning_request" and e["severity"]=="strict"
                            for e in out["events"]))

    def test_overrun_is_advisory_and_forecast_does_not_leak(self):
        requests=self.replies(dict(choice="probe_sim",estimated_rounds=2),
                              dict(choice="probe"),dict(choice="adjust_probe"),
                              dict(choice="inspect",estimated_rounds=1))
        out=self.agent.run("尝试接触",job="contact")
        self.assertEqual(out["execution"]["status"],"VERIFIED_SIM")
        self.assertIn("最后一轮",requests[1]["round_instruction"])
        self.assertIn("超出预计 1 轮",requests[2]["round_instruction"])
        self.assertEqual(requests[2]["severity"],"strict")
        self.assertEqual(self.agent.control.status("contact")["reasoning"]["overrun"],1)
        out=self.agent.simulate(brief="检查画面")
        self.assertEqual((len(requests),requests[-1]["round"]),(4,1))
        self.assertIsNone(requests[-1]["expected_rounds"])
        self.assertEqual(out["progress"]["reasoning"]["expected_rounds"],1)

    def test_missing_estimate_and_tool_repair(self):
        requests=self.replies(make("spread"),
            dict(spec("rgb",spread="std(wrong)"),estimated_rounds=14),
            dict(spec("rgb",spread="std(r)"),estimated_rounds=99))
        frame=RGBD(np.arange(48,dtype=np.uint8).reshape(4,4,3),None,None)
        out=self.agent.observe(frame,brief="红色通道标准差")
        self.assertEqual(out["status"],"OBSERVED")
        self.assertEqual(requests[1]["mode"],"build_tool")
        self.assertTrue(requests[1]["request_estimate"])
        self.assertEqual(requests[1]["estimate_source"],"local")
        self.assertIn("estimated_rounds",requests[1]["round_instruction"])
        self.assertNotIn("estimated_rounds",requests[2]["previous"])
        self.assertEqual(requests[2]["rounds_left"],11)
        self.assertNotEqual(requests[2].get("severity"),"strict")
        self.assertEqual(out["progress"]["reasoning"]["expected_rounds"],14)
        self.assertEqual(out["progress"]["reasoning"]["round"],3)

    def test_local_retry_is_not_an_extra_reasoning_turn(self):
        requests=self.replies(dict(choice="locate",estimated_rounds=12),
                              dict(choice="refine_alt",estimated_rounds=3))
        self.models.refine_alt=self.models.refine
        self.models.refine=Mock(side_effect=RuntimeError())
        frame=RGBD(np.ones((6,8,3),np.uint8),np.ones((6,8),np.float32),np.eye(3))
        out=self.agent.observe(frame,brief="三维定位",target="item")
        self.assertEqual(out["status"],"OBSERVED")
        self.assertEqual((requests[1]["mode"],requests[1]["round"],requests[1]["rounds_left"]),
                         ("recover",2,10))
        self.assertEqual(out["progress"]["rounds"],5)
        self.assertEqual(out["progress"]["reasoning"]["round"],2)
        self.assertEqual(out["progress"]["reasoning"]["expected_rounds"],3)

    def test_invalid_estimates_keep_local_reference_and_validate_actions(self):
        for bad in [None,True,0,-1,"7",3.5,[],10000]:
            tracker=ReasoningRounds(local_reference=4)
            tracker.prompt({})
            self.assertEqual(tracker.accept(dict(choice="inspect",estimated_rounds=bad)),dict(choice="inspect"))
            self.assertEqual(tracker.summary()["estimate_source"],"local")
            self.assertIn("本地参考",tracker.prompt({})["round_instruction"])
        self.replies(dict(choice="inspect",estimated_rounds=10,cmd="reject"))
        with self.assertRaises(PlanError):
            self.agent.simulate(brief="检查画面")

    def test_pause_does_not_restart_countdown(self):
        requests=self.replies(dict(choice="inspect",estimated_rounds=9),
                              dict(choice="inspect",estimated_rounds=3))
        station=VirtualStation()
        station.change(occupied=True)
        def release(state):
            self.assertEqual(state["reasoning"]["round"],1)
            station.change(occupied=False)
        out=self.agent.run("检查画面",job="handoff",station=station,on_pause=release)
        self.assertEqual(out["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual([req["round"] for req in requests],[1,2])
        self.assertEqual(requests[1]["expected_rounds"],9)

    def test_relaxed_tolerance_preserves_structure_and_finiteness(self):
        original=[dict(x=100.,y=0.)]
        self.assertTrue(equivalent(original,[dict(x=100.005,y=1e-6)]))
        for bad in [[],original*2,[dict(x=100.02,y=0.)],[dict(x=100.,y=1.1e-6)],
                    [dict(x=100.)],[dict(x=100.,z=0.)],[dict(x=float("nan"),y=0.)]]:
            self.assertFalse(equivalent(original,bad))
        self.assertFalse(equivalent([dict(x=float("inf"))],[dict(x=float("inf"))]))
