"""Deterministic timing tests, without sleeping or calling a remote model."""
from contextlib import closing
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import sqlite3
import numpy as np

from dual_agent.latency import COOLDOWN_SECONDS, eligible, vision_latency
from dual_agent.reasoning import ReasoningAgent
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolStore, validate
from dual_agent.vision_tools import RGBD
from tests.test_extensions import python_tool
from tests.test_toolmaking import Scripted
from tests.test_vision import FakeModels


class LatencyTests(TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.store=ToolStore(root.name)
        self.formula=validate({"name":"red","source":"rgb","outputs":{"avg":"mean(r)"}}, ["rgb"])
        self.python=validate(python_tool("rgb","avg","return {'avg': np.mean(a['r'])}"), ["rgb"])
        self.events=[]

    def log(self,kind,**data):
        self.events.append(dict(kind_of_event=kind,**data))

    def record(self,tool,times,size=0):
        return [eligible(self.store,tool,t,input_bytes=size,log=self.log) for t in times]

    def test_formula_boundary_and_persistent_claim(self):
        self.assertEqual(self.record(self.formula,[100,100,99.999,100,100,100]),[False]*5+[True])
        self.assertEqual(self.events[-1]["threshold_ms"],100)
        self.assertFalse(eligible(ToolStore(self.store.path.parent),self.formula,10000))
        self.assertFalse(any(self.record(self.formula,[1000]*4)))
        self.assertEqual(self.events[-1]["decision"],"already_attempted")

    def test_python_ignores_startup_and_stably_slow_work(self):
        self.assertFalse(any(self.record(self.python,[90000]+[2000]*12)))
        self.assertEqual(self.events[0]["decision"],"cold_start")
        self.assertEqual(self.events[-1]["threshold_ms"],4000)
        self.assertEqual(self.record(self.python,[4000]*3),[False,False,True])
        self.assertEqual(self.events[-1]["baseline_ms"],2000)

    def test_python_minimum_and_size_groups(self):
        self.assertFalse(any(self.record(self.python,[110]+[200]*5+[999,1000,1000],2048)))
        self.assertEqual(self.events[-1]["threshold_ms"],1000)
        self.assertFalse(any(self.record(self.python,[5000]*9,32*1024**2)))
        self.assertEqual(self.events[-1]["threshold_ms"],10000)
        self.assertEqual(self.record(self.python,[1000],2048),[True])

    def test_capability_cooldown_across_versions_and_expiry(self):
        newer=replace(self.formula,name="faster")
        with patch("dual_agent.latency.time.time",return_value=1000):
            self.assertTrue(self.record(self.formula,[140]*3)[-1])
            self.assertFalse(any(self.record(newer,[110]*3)))
            self.assertEqual(self.events[-1]["decision"],"cooldown")
            self.assertEqual(self.events[-1]["retry_after_s"],COOLDOWN_SECONDS)
            other=replace(self.formula,outputs=(("other","max(r)"),))
            self.assertTrue(self.record(other,[120]*3)[-1])
        with patch("dual_agent.latency.time.time",return_value=1000+COOLDOWN_SECONDS):
            self.assertTrue(self.record(newer,[110])[0])
            self.assertFalse(self.record(self.formula,[150])[0])

    def test_old_database_keeps_claims_but_discards_old_streaks(self):
        self.store.path.mkdir()
        with closing(sqlite3.connect(self.store.path/"profile.sqlite")) as db,db:
            db.execute("CREATE TABLE samples(version TEXT PRIMARY KEY,slow INTEGER,attempted INTEGER)")
            db.executemany("INSERT INTO samples VALUES(?,?,?)",
                           [(self.python.version(),3,1),(self.formula.version(),2,0)])
        self.assertFalse(any(self.record(self.python,[9999]*10)))
        self.assertEqual(self.events[-1]["decision"],"already_attempted")
        self.assertFalse(self.record(self.formula,[100])[0])
        self.assertEqual(self.events[-1]["slow_runs"],1)

    def test_no_optimization_for_control_or_feedback(self):
        for source in ("motion","feedback","route","sam3","lingbot_depth","unknown"):
            self.assertFalse(any(self.record(replace(self.formula,source=source),[90000]*5)))
        self.assertFalse(self.store.path.exists())

    def test_slow_input_generation_and_many_rows_do_not_trigger_design(self):
        agent=ReasoningAgent(Mock())
        agent.store=self.store
        agent.design=Mock()
        def batch():
            for _ in range(2):
                yield {},{"r":np.array([1.])}
        # Input preparation costs 1 s, each of two compute calls costs 62.5 ms.
        with patch("dual_agent.reasoning.time.perf_counter",
                   side_effect=[0,1,1.0625,1.0625,1.125,1.125]*4):
            for _ in range(4):
                agent.compute(self.formula,"mean red",("rgb",),batch,self.log)
        agent.design.assert_not_called()
        self.assertEqual(self.events[-1]["elapsed_ms"],1125)
        self.assertEqual(self.events[-1]["compute_ms"],125)
        self.assertEqual(self.events[-1]["per_call_ms"],62.5)
        self.assertEqual(len([e for e in self.events if e["kind_of_event"]=="tool_latency"]),4)

    def test_rejected_optimization_does_not_repeat_or_interrupt_results(self):
        provider=Scripted(self.formula.spec())
        agent=ReasoningAgent(provider)
        agent.store=self.store
        inputs=lambda:[({},{"r":np.array([2.,4.])})]
        with patch("dual_agent.reasoning.time.perf_counter",side_effect=[0,0,.125,.125]*6):
            for _ in range(6):
                result=agent.compute(self.formula,"mean red",("rgb",),inputs,self.log)
                self.assertEqual(result["rows"],[{"avg":3.}])
        self.assertEqual(len(provider.requests),1)
        self.assertEqual(provider.requests[0]["basis"],"faster")
        self.assertEqual([e["decision"] for e in self.events if e["kind_of_event"]=="tool_latency"],
                         ["observe","observe","optimize"]+["already_attempted"]*3)

    def test_repeated_slow_models_never_request_replacement(self):
        frame=RGBD(np.ones((6,8,3),np.uint8),np.ones((6,8),np.float32),np.eye(3))
        model=Scripted(*[{"choice":"locate","estimated_rounds":1} for _ in range(4)])
        agent=DualAgent(runs=self.store.path.parent,provider=model,models=FakeModels())
        with patch("dual_agent.vision_tools.perf_counter",side_effect=[0,5,5,8]*4):
            for _ in range(4):
                report=agent.observe(frame,brief="三维定位",target="item")
                self.assertEqual(report["status"],"OBSERVED")
                self.assertEqual(report["timing_ms"],{"sam3":5000,"lingbot_depth":3000})
                for name,reference in (("sam3",2000),("lingbot_depth",1000)):
                    self.assertEqual(report["model_latency"][name],
                        dict(status="above_reference",reference_ms=reference,policy="monitor_only"))
        self.assertEqual(len(model.requests),4)
        self.assertFalse((self.store.path/"profile.sqlite").exists())

    def test_warmup_checkpoint_and_recovery_are_distinct(self):
        def status(method,attempts,cold=False):
            return vision_latency("sam3",5000,method=method,attempts=attempts,cold=cold)["status"]
        self.assertEqual(status("sam3",["sam3"],True),"cold_start")
        self.assertEqual(status("checkpoint",[]),"checkpoint")
        self.assertEqual(status("retry_read",["sam3","retry_read"]),"recovery")
        self.assertEqual(status(None,["sam3"]),"failed")
