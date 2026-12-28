"""Offline tests. Live model checks are separate in tools/verify_astra.py."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch
import numpy as np

from dual_agent import reasoning
from dual_agent.creation import eligible,equivalent,optimize
from dual_agent.reasoning import PlanError,ChatPlanner
from dual_agent.system import DualAgent
from dual_agent.sim import VirtualStation
from dual_agent.toolmaking import ToolStore,ToolError,validate
from dual_agent.vision_tools import RGBD
from dual_agent.worker import requirements
from tests.test_toolmaking import Scripted,make
from tests.test_vision import FakeModels


def python_tool(source,name,body,packages=None):
    return dict(name="generated",source=source,kind="python",outputs=[name],packages=packages or [],
                code="def compute(s,a):\n    "+body.replace("\n","\n    "))

class GateTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.agent=DualAgent(runs=self.root,models=FakeModels(),planner="local")
        self.frame=RGBD(np.ones((4,4,3),dtype=np.uint8),None,None)

    def test_no_install_for_builtin_review_or_unjustified_creation(self):
        with patch("dual_agent.worker.prepare_packages") as install:
            for request in ({"choice":"review"},{"choice":"create_tool"},
                            {**make("novel"),"basis":"faster"},make("candidate")):
                provider=Scripted(request)
                self.agent.reasoning.provider=provider
                with self.assertRaises(PlanError):
                    self.agent.observe(self.frame,brief="分割画面",target="x")
                self.assertEqual(len(provider.requests),1)
            install.assert_not_called()

    def test_duplicate_builtin_request_uses_existing_recipe(self):
        provider=Scripted(make("masks"))
        self.agent.reasoning.provider=provider
        plan=self.agent.reasoning.plan("分割目标",{"segment"})
        self.assertEqual((plan.recipe,plan.source),("segment","builtin"))
        self.assertEqual(len(provider.requests),1)

    def test_forbid_source_or_installer_overrides(self):
        for req in ("--index-url=example","/tmp/foo","pkg @ https://example.org","../pkg",
                    "abc;rm","-e","numpy>=1","user/name","wheel file"):
            with self.assertRaises(ToolError):
                requirements([req])
        self.assertEqual(requirements(["numpy","scipy==1.15.3"]),("numpy","scipy==1.15.3"))
        with self.assertRaises(ToolError):
            validate(python_tool("motion","candidate","return {'candidate':2}"),["rgb"])

    def test_reuse_beats_creation(self):
        provider=Scripted(make("spread"),{"name":"measure","source":"rgb","outputs":{"spread":"std(r)"}})
        self.agent.reasoning.provider=provider
        first=self.agent.observe(self.frame,brief="channel variation")
        second=self.agent.observe(self.frame,brief="channel variation")
        self.assertEqual(len(provider.requests),2)
        self.assertEqual(first["plan"]["admission"]["basis"],"missing")
        self.assertTrue(second["tool_result"]["reused"])

    def test_measured_latency_gate(self):
        store=ToolStore(self.root)
        tool=validate({"name":"test","source":"rgb","outputs":{"y":"mean(r)"}},["rgb"])
        self.assertEqual([eligible(store,tool,x) for x in (150,150,1,120,130,120,130)],
                         [False,False,False,False,False,True,False])
        self.assertFalse(equivalent([{"a":2}],[{"a":3}]))
        self.assertFalse(equivalent([{"a":2}],[{"b":2}]))
        self.assertTrue(equivalent([{"a":2}],[{"a":2.000000001}]))

    def test_cross_request_catalog_prevents_duplicate_creation(self):
        provider=Scripted(make("sigma_red"),{"name":"sigma","source":"rgb","outputs":{"sigma_red":"std(r)"}},
                          make("sigma_red"))
        self.agent.reasoning.provider=provider
        self.agent.observe(self.frame,brief="red channel standard deviation")
        second=self.agent.observe(self.frame,brief="sigma of all red pixels")
        self.assertEqual(provider.requests[-1]["tools"][0]["outputs"],["sigma_red"])
        self.assertTrue(second["tool_result"]["reused"])
        self.assertEqual(len(provider.requests),3)

    @unittest.skipUnless(sys.platform=="linux","isolated Linux worker")
    def test_user_defined_view_control(self):
        policy=python_tool("route","waypoint",
            "d=s['goal']-s['current']\n"
            "step=min(s['max_step'],2 if s['step']==1 else 1)\n"
            "return {'waypoint':s['current']+(step if d>0 else -step)}")
        self.agent.reasoning.provider=Scripted(make("waypoint"),policy)
        s=VirtualStation()
        r=self.agent.simulate(brief="two stage view approach",station=s)
        self.assertEqual(r["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual([e["candidate"] for e in r["events"] if e["event"]=="motion_policy"],[2,3])
        self.assertEqual(len(s.sent),2)

    def test_only_equivalent_faster_version_is_activated(self):
        original=validate({"name":"old","source":"rgb","outputs":{"y":"mean(r)"}},["rgb"])
        reasoner=Mock()
        for formula,seconds,selected in [("max(r)",.3,False),("min(r)",.3,False),("min(r)",.95,False),
                                         ("mean(r)+0",.3,True),("mean(r)+0.0001",.3,True),
                                         ("mean(r)+0.001",.3,False)]:
            alt=validate({"name":"alternative","source":"rgb","outputs":{"y":formula}},["rgb"])
            reasoner.design.return_value=alt
            times=[0.,1.,1.,1.+seconds]*3
            with patch("dual_agent.creation.eligible",return_value=True),patch(
                    "dual_agent.creation.time.perf_counter",side_effect=times):
                winner=optimize(reasoner,original,"stat",lambda:[({},{"r":np.arange(5)})],
                                [{"y":2.}],150,Mock())
            self.assertEqual(winner==alt,selected)

    @patch("dual_agent.reasoning.getproxies_environment",return_value={})
    def test_file_key_only_used_by_official_endpoint(self,_proxies):
        key=self.root/"fixture"
        key.write_text("test-placeholder")
        def response(client):
            reply=client.return_value.getresponse.return_value
            reply.status=200
            reply.read.return_value=b'{"choices":[{"message":{"content":"ok"}}]}'
        with patch.object(reasoning,"KEY_FILE",key),patch.dict("os.environ",
                DUAL_CHAT_URL="https://example.org/v1/chat/completions",DUAL_CHAT_MODEL="custom",DUAL_CHAT_KEY=""), \
                patch("dual_agent.reasoning.http.client.HTTPSConnection") as client:
            response(client)
            reasoning.planner_provider("auto").choose("{}")
            self.assertEqual(client.call_args.args[0],"api.openai.com")
            call=client.return_value.request.call_args
            data=json.loads(call.args[2])
            self.assertEqual((data["model"],data["reasoning_effort"]),("gpt-6.3-astra","high"))
            self.assertFalse(data["store"])
            self.assertNotIn("test-placeholder",str(data))
            ChatPlanner().choose("{}")
            self.assertNotIn("Authorization",client.return_value.request.call_args.args[3])
            self.assertIsNone(reasoning.planner_provider("local"))

    def test_invalid_candidate_no_dispatch(self):
        bad=python_tool("motion","candidate","return {'candidate': 9}")
        self.agent.reasoning.provider=Scripted(make("candidate"),bad,bad)
        station=VirtualStation()
        with patch("dual_agent.worker.run_python",return_value={"candidate":9.}):
            result=self.agent.simulate(brief="try alternate order",station=station)
        self.assertEqual(station.sent,[])
        self.assertEqual(result["execution"]["status"],"WAITING_FOR_INPUT")
        self.assertFalse((self.root/"generated_tools").exists())

    def test_movement_recovery_never_repeats_unknown_dispatch(self):
        policy=python_tool("motion","candidate","return {'candidate': 2}")
        self.agent.reasoning.provider=Scripted(make("candidate"),policy)
        station=VirtualStation(fault="lost")
        with patch("dual_agent.worker.run_python",return_value={"candidate":2.}):
            r=self.agent.simulate(brief="new probe pattern",station=station)
        self.assertEqual(r["execution"]["status"],"RECONCILE")
        self.assertEqual(len(station.sent),1)
        self.assertFalse((self.root/"generated_tools").exists())

    @unittest.skipUnless(sys.platform=="linux","isolated Linux worker")
    def test_worker_computation_and_no_project_secrets(self):
        source=python_tool("rgb","result",
            "import os, socket\nassert not os.path.exists('/home/casia')\n"
            "assert not os.environ.get('DUAL_CHAT_KEY')\n"
            "try:\n    socket.socket()\nexcept PermissionError:\n    return {'result': np.linalg.norm(a['r'])}\n"
            "raise AssertionError('network accessible')")
        tool=validate(source,["rgb"])
        self.assertEqual(tool.compute({},{"r":np.array([3.,4.])}),{"result":5.})

    @unittest.skipUnless(sys.platform=="linux","isolated Linux worker")
    def test_worker_rejects_contract_mismatch(self):
        for body in ("return {'y':float('nan')}","return {'other':2}","raise ArithmeticError()"):
            with self.assertRaises(ToolError):
                validate(python_tool("rgb","y",body),["rgb"]).compute({},{})

    @unittest.skipUnless(sys.platform=="linux","isolated Linux worker")
    def test_new_motion_policy_executes_and_caches(self):
        policy=python_tool("motion","candidate",
            "return {'candidate':next(x for x in [0,2,1,3] if x not in a['tried'])}")
        provider=Scripted(make("candidate"),policy)
        self.agent.reasoning.provider=provider
        for _ in range(2):
            s=VirtualStation(contact_slot=2)
            result=self.agent.simulate(brief="interleaved exploratory pattern",station=s)
            self.assertEqual(result["execution"]["status"],"VERIFIED_SIM")
            self.assertEqual([e["candidate"] for e in result["events"] if e["event"]=="motion_policy"],[0,2])
            self.assertFalse(s.state.extended)
        self.assertEqual(len(provider.requests),2)
