import unittest
from tempfile import TemporaryDirectory
from dual_agent.system import DualAgent
from dual_agent.reasoning import PlanError
from dual_agent.vision_tools import RGBD
from tests.test_vision import FakeModels
from dual_agent.sim import VirtualStation
from dataclasses import replace

class InterfaceTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models=FakeModels()
        self.agents=DualAgent(planner="local",runs=tmp.name,models=self.models)
        f=VirtualStation().capture()
        import numpy as np
        self.frame=RGBD(f.rgb,f.depth_m,np.array([[100,0,40],[0,100,24],[0,0,1]]))

    def test_calls(self):
        for args in [dict(task="depth"),dict(brief="分割画面",target="object"),
                     dict(brief="三维定位目标",target="object")]:
            self.agents.observe(self.frame,**args)
        self.assertEqual(self.models.calls,["depth","sam","sam","depth"])

    def test_reject_invalid_job(self):
        with self.assertRaises(ValueError):
            self.agents.observe(self.frame,task="depth",brief="分割")
        with self.assertRaises(PlanError):
            self.agents.observe(self.frame,task="reframe_sim")

    def test_missing_inputs(self):
        with self.assertRaises(PlanError):
            self.agents.observe(replace(self.frame,K=None),task="depth")
        with self.assertRaises(PlanError):
            self.agents.observe(self.frame,task="segment")
        self.assertFalse(self.models.calls)
