"""Live assembly recovery paths with local, deterministic responders only."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from dual_agent.autonomy import MissionControl
from dual_agent.config import CONFIG
from dual_agent.handoff import Cancelled,HumanGate
from dual_agent.rate_limit import post_json
from dual_agent.reasoning import PlanError
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError


class Script:
    model="script"
    def __init__(self,*replies):
        self.replies=iter(replies)
        self.seen=[]

    def choose(self,data):
        self.seen.append(json.loads(data))
        value=next(self.replies)
        if isinstance(value,Exception):
            raise value
        return value if isinstance(value,str) else json.dumps(value)


def call(tool,**args):
    return dict(tool=tool,args=args)


class TestHandoff(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.waits=[]
        self.enterContextCompat(redirect_stderr(StringIO()))
        self.enterContextCompat(patch.object(CONFIG.monitor,"serve",False))

    def enterContextCompat(self,cm):
        cm.__enter__()
        self.addCleanup(cm.__exit__,None,None,None)

    def pause(self,info):
        self.waits.append(info)
        return dict(advice="换用有效观测",extend=info["needs_extension"])

    def session(self,*replies,**kw):
        self.planner=Script(*replies)
        agent=DualAgent(provider=self.planner,runs=self.root,monitor=kw.pop("monitor",False))
        kw.setdefault("on_pause",self.pause)
        kw.setdefault("max_requests",8)
        session=agent._session(**kw)
        self.addCleanup(session.close)
        return session

    def test_default_session_fixes_numeric_mapping_without_model(self):
        make=call("create_tool",name="geometry",inputs={"xy":[3,4]},
                  outputs={"x":"scalar"},code="def compute(s,a): return {'x':s['xy'][0]}")
        provider=Script({"steps":[make,call("geometry")]})
        with patch.object(HumanGate,"_read",side_effect=AssertionError("no human required")):
            with DualAgent(provider=provider,runs=self.root)._session() as s:
                self.assertEqual(s.run("test"),{"x":3.0})
                self.assertEqual(s.stats()["calls"],3)
        self.assertEqual(len(provider.seen),1)

    def test_default_session_model_then_human(self):
        provider=Script({"steps":[call("unknown")]},{"ask_human":"补充条件"},{"answer":"ok"})
        def advise():
            self.assertEqual(len(provider.seen),2)
            return "改用已有数据"
        with patch.object(HumanGate,"_read",side_effect=advise):
            with DualAgent(provider=provider,runs=self.root)._session() as s:
                self.assertEqual(s.run("test"),"ok")
        self.assertEqual(provider.seen[-1]["human_advice"],"改用已有数据")

    def test_sim_local_model_human(self):
        from dual_agent.sim import VirtualStation
        station=VirtualStation(sensor="empty")
        provider=Script({"choice":"ask_human","question":"能恢复相机吗？"})
        agent=DualAgent(provider=provider,runs=self.root)
        def help_once(state):
            self.assertEqual(provider.seen[-1]["mode"],"task_recovery")
            self.assertEqual(state["question"],"能恢复相机吗？")
            agent.control.advise(state["job"],"相机已修复",sensor="normal")
        result=agent.run(task="inspect",station=station,on_pause=help_once)
        self.assertEqual(result["execution"]["status"],"VERIFIED_SIM")
        self.assertEqual(len(provider.seen),1)
        self.assertFalse(station.sent)

    def test_vision_local_then_model(self):
        import numpy as np
        from tests.test_vision import FakeModels
        from dual_agent.vision_tools import RGBD
        frame=RGBD(np.ones((4,4,3),np.uint8),np.ones((4,4),np.float32),np.eye(3))
        order=[]
        def refine(*args,**kw):
            order.append("local")
            if len(order)<=2:
                raise TimeoutError()
            return frame.depth_m
        models=FakeModels()
        models.refine=refine
        def choose(data):
            r=json.loads(data)
            if r.get("mode")=="task_recovery":
                order.append("model")
                return '{"choice":"retry","hint":"恢复深度阶段"}'
            return json.dumps({"choice":r["allowed"][0]})
        agent=DualAgent(provider=Mock(choose=choose),runs=self.root,models=models)
        result=agent.run(task="depth",frame=frame,on_pause=lambda st:self.fail(str(st)[:240]))
        self.assertEqual(result["status"],"OBSERVED")
        self.assertEqual(order,["local","local","model","local"])

    def test_fenced_json_needs_no_extra_request(self):
        s=self.session('```json\n{"answer":"ok"}\n```')
        self.assertEqual(s.run("test"),"ok")
        self.assertEqual(s.stats()["requests"],1)

    def test_invalid_reply_and_unknown_tool(self):
        s=self.session('bad json',{"steps":[call("nonexistent")]},{"answer":"ok"})
        self.assertEqual(s.run("test"),"ok")
        self.assertEqual(self.planner.seen[1]["feedback"]["reason"],"invalid_json")
        self.assertEqual(self.planner.seen[2]["feedback"]["tool"],"nonexistent")
        self.assertFalse(self.waits)
        self.assertNotIn("nonexistent",s.registry.entries)

    def test_human_after_failures_preserves_prior_steps(self):
        bad=call("remember",name="b",value="$missing")
        s=self.session({"steps":[call("remember",name="saved",value=9),bad]},
                       {"steps":[bad]},{"steps":[bad]},{"steps":[call("remember",name="b",value="$saved")]})
        self.assertEqual(s.run("test"),9)
        self.assertEqual(len(self.waits),1)
        self.assertEqual(self.planner.seen[-1]["human_advice"],"换用有效观测")
        self.assertEqual(s.stats()["calls"],5)

    def test_missing_image_and_explicit_help(self):
        s=self.session({"ask_human":"缺少哪个视角？"},{"answer":"ok"},allow_images=True)
        self.assertEqual(s.run("test",image="not_an_image"),"ok")
        self.assertEqual(self.planner.seen[0]["feedback"]["phase"],"images")
        self.assertEqual(self.waits[0]["reason"],"缺少哪个视角？")

    def test_budget_needs_explicit_extension(self):
        gate=HumanGate(MissionControl(self.root))
        s=self.session({"steps":[call("remember",name="x",value=7)],"continue":True},
                       {"answer":"ok"},max_requests=1,max_calls=1,on_pause=gate)
        with patch.object(gate,"_read",side_effect=["/retry","/extend 注意状态"]) as read:
            self.assertEqual(s.run("goal"),"ok")
        self.assertEqual(read.call_count,2)
        self.assertEqual(self.planner.seen[-1]["human_advice"],"注意状态")
        self.assertEqual(self.planner.seen[-1]["variables"]["x"],7)
        self.assertEqual(s.stats()["requests"],2)

    def test_recovery_after_billing_and_transport(self):
        s=self.session(PlanError("planner_http_429 credit_balance_exhausted"),TimeoutError(),
                       {"answer":"ok"})
        self.assertEqual(s.run("test"),"ok")
        self.assertEqual(len(self.waits),2)
        self.assertEqual(s.stats()["calls"],0)

    def test_local_read_retry_and_unsupported_tool(self):
        capture=Mock(side_effect=[TimeoutError(),"new"])
        s=self.session({"steps":[call("capture",camera="main")]},cell=Mock())
        s.registry.entries["capture"].fn=capture
        self.assertEqual(s.run("test"),"new")
        self.assertEqual(capture.call_count,2)
        self.assertEqual(s.stats()["requests"],1)
        self.assertEqual(s.stats()["calls"],2)
        s=self.session({"steps":[call("remember",name="x",value=1)]},{"answer":"alternative"})
        broken=Mock(side_effect=RuntimeError("private exception contents"))
        s.registry.entries["remember"].fn=broken
        self.assertEqual(s.run("test"),"alternative")
        broken.assert_called_once()
        self.assertNotIn("private",str(self.planner.seen[1]))

    def test_monitor_and_external_advice(self):
        gate=HumanGate(MissionControl(self.root))
        s=self.session({"ask_human":"缺少信息"},{"answer":"ok"},on_pause=gate,monitor=True)
        gate.trace=s.trace
        path=s.trace.path/"events.jsonl"
        original=gate._read
        def submit():
            self.assertEqual(gate.control.status(gate.job)["state"],"PAUSED")
            gate.control.advise(gate.job,"看主相机")
            with patch("dual_agent.handoff.sys.stdin",None):
                return original()
        with patch.object(gate,"_read",side_effect=submit):
            self.assertEqual(s.run("test"),"ok")
        s.close()
        events=[json.loads(x)["kind"] for x in path.read_text().splitlines()]
        self.assertLess(events.index("pause"),events.index("resume"))
        self.assertEqual(self.planner.seen[-1]["human_advice"],"看主相机")

    def test_unconfirmed_motion_locks_until_cancel(self):
        gate=HumanGate(MissionControl(self.root))
        s=self.session({"steps":[call("remember",name="x",value=1)]},on_pause=gate)
        with patch.object(gate,"_read",side_effect=["继续","/cancel"]) as reader,patch.object(
                s.state,"remember",side_effect=ToolError("motion_interrupted: unknown")):
            with self.assertRaises(Cancelled):
                s.run("test")
        self.assertEqual(s.stats()["requests"],1)
        self.assertEqual(gate.control.status(gate.job)["state"],"CANCELLED")
        self.assertEqual(reader.call_count,2)

    @patch("dual_agent.rate_limit.sleep")
    def test_transient_http(self,sleep):
        c=Mock()
        unavailable=Mock(status=503)
        unavailable.getheader.side_effect={"Retry-After":"1"}.get
        ok=Mock(status=200)
        ok.read.return_value=b"{}"
        c.getresponse.side_effect=[unavailable,ok]
        self.assertEqual(post_json(lambda:c,"/",b"",{}),{})
        sleep.assert_called_once_with(1.)
