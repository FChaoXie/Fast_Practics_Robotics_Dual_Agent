"""Offline recovery tests for the planner/worker boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from dual_agent.config import CONFIG
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError


def step(tool,**args):
    return {"tool":tool,"args":args}


def define(name,code):
    return step("create_tool",name=name,params=["xy"],inputs={"xy":"$args.xy","scale":2},
                outputs={"stat":"scalar"},code="def compute(s,a):\n    return {'stat':"+code+"}")


class Script:
    def __init__(self,*batches):
        self.batches=iter(batches)
        self.requests=[]

    def choose(self,data):
        self.requests.append(json.loads(data))
        return json.dumps({"steps":next(self.batches)})


class RepairTest(unittest.TestCase):
    def session(self,*batches,**options):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.planner=Script(*batches)
        session=DualAgent(provider=self.planner,runs=Path(folder.name),monitor=False)._session(on_pause=None,**options)
        self.addCleanup(session.close)
        return session

    def test_generated_tool_repaired_without_replaying_batch(self):
        s=self.session(
            [step("remember",name="pick",value=[3,4]),define("geometry","s['xy'][0]"),
             step("geometry",xy="$pick"),step("remember",name="skipped",value=1)],
            [define("geometry_v2","[1,2]"),step("geometry_v2",xy="$pick")],
            [define("geometry_v3","s['scale']*a['xy'][0]"),step("geometry_v3",xy="$pick")])
        self.assertEqual(s.run("测量"),{"stat":6.})
        first,second=[r["feedback"] for r in self.planner.requests[1:]]
        self.assertEqual(first["tool"],"geometry")
        self.assertEqual(first["field"],"xy")
        self.assertEqual(first["line"],2)
        self.assertEqual(first["scalars"],["scale"])
        self.assertEqual(first["arrays"],{"xy":[2]})
        self.assertEqual(first["skipped_steps"],1)
        self.assertEqual(first["completed_steps"],2)
        self.assertEqual(second["field"],"stat")
        self.assertEqual(second["tool_repairs_left"],0)
        self.assertNotIn("skipped",s.state.variables)
        self.assertEqual(s.stats()["calls"],7)
        self.assertEqual(s.stats()["requests"],3)

    def test_invalid_outline_never_executes_its_batch(self):
        from tests.test_session import Planner
        from dual_agent.session_recovery import split_plan
        from dual_agent.reasoning import PlanError
        for v in ([],[" "],["x"*65],["x"]*9,[{"tool":"capture"}],"capture",["x\ny"]):
            with self.assertRaisesRegex(PlanError,"invalid_global_plan"):
                split_plan(dict(global_plan=v,answer="ok"),required=True,previous=None)
        with TemporaryDirectory() as root:
            p = Planner({"steps":[step("remember",name="bad",value=1)]},
                        {"global_plan":["检查结果"],"answer":"ok"})
            p.require_global_plan = True
            with DualAgent(runs=root,provider=p)._session(on_pause=lambda _:self.fail()) as s:
                self.assertEqual(s.run("test"),"ok")
                self.assertNotIn("bad",s.state.variables)
                self.assertEqual(s.stats()["calls"],0)
                self.assertTrue(p.sent[1][0]["request_global_plan"])
                self.assertEqual(p.sent[1][0]["feedback"]["reason"],"missing_global_plan")

    def test_limits(self):
        bad=[step("remember",name="x",value="$missing")]
        for options,expected in [({"max_requests":1},"规划轮数"),({"max_calls":1},"工具调用")]:
            s=self.session(bad,**options)
            with self.assertRaisesRegex(ToolError,expected):
                s.run("limit")
            self.assertEqual(s.stats()["requests"],1)
        with patch.object(CONFIG.recovery,"max_replans",1):
            s=self.session(bad,bad)
            with self.assertRaisesRegex(ToolError,"工具纠错"):
                s.run("limit")
            self.assertEqual(s.stats()["requests"],2)

    def test_nested_step_and_arguments(self):
        s=self.session([step("create_skill",name="probe",steps=[step("remember",name="bad")]),
                        step("probe")],[step("remember",name="fixed",value=12)])
        self.assertEqual(s.run("probe"),12)
        feedback=self.planner.requests[1]["feedback"]
        self.assertEqual(feedback["tool_path"],["probe","remember"])
        self.assertEqual(feedback["reason"],"invalid_arguments")

    def test_fail_closed(self):
        for reason in ["motion_interrupted: no receipt","invalid_driver_preview","bad_packet",
                       "isolated_worker_unavailable","motion_stop_requested","unexpected_error"]:
            s=self.session([step("remember",name="x",value=2)])
            with patch.object(s.state,"remember",side_effect=ToolError(reason)):
                with self.assertRaisesRegex(ToolError,reason):
                    s.run("terminal")
            self.assertEqual(s.stats()["requests"],1)
        s=self.session([step("move_j",arm="operator",q=[0]*6)])
        with self.assertRaisesRegex(ToolError,"tool_denied"):
            s.run("terminal")
        with self.assertRaisesRegex(ToolError,"unknown_variable"):
            s._call_tool("remember",name="x",value="$missing")
        self.assertEqual(s.stats()["requests"],1)
