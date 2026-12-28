import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from dual_agent.config import CONFIG
from dual_agent.monitor import episode
from dual_agent.monitor.server import bind, state
from dual_agent.system import DualAgent


class Camera:
    reads = 0

    def capture(self):
        self.reads += 1
        k = np.array([[10,0,10],[0,10,10],[0,0,1.]])
        self.rgb = np.full((20,24,3),80*self.reads,dtype="u1")
        return {cam:SimpleNamespace(rgb=self.rgb,K=k,stamp=self.reads,
                depth_m=np.ones((20,24),"f"),operator_T_camera=np.eye(4))
                for cam in ("main","left_wrist","right_wrist")}


class Planner:
    count = 0

    def choose(self,request):
        self.count += 1
        return json.dumps({"steps":[{"tool":"capture_multi","as":"views"},
             {"tool":"get_rgb","args":{"frame":"$views.main"},"as":"photo"},
             {"tool":"inspect_image","args":{"image":"$photo"}}]})

    def choose_images(self,request,images):
        self.count += 1
        assert len(images)==1
        return json.dumps({"answer":"接收成功"})


class MonitorTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.logs = self.root/"episodes"
        self.cam = Camera()
        self.planner = Planner()
        stop = patch.object(CONFIG.monitor,"serve",False)
        stop.start()
        self.addCleanup(stop.stop)

    def agent(self,on=True):
        return DualAgent(runs=self.root,provider=self.planner,monitor=on)

    def test_live_feedback_expires_and_does_not_append_events(self):
        with self.agent().session(self.cam) as s:
            latest = s.trace.path / "live.json"
        first = state(self.logs)
        self.assertNotIn("live", first)
        latest.write_text(json.dumps({"at":"sample","states":{"operator":{}}}))
        fresh = state(self.logs,first["run"],first["offset"])
        self.assertEqual(fresh["live"]["at"],"sample")
        self.assertEqual(fresh["events"],[])
        with patch("dual_agent.monitor.server.time.time",return_value=latest.stat().st_mtime+7):
            stale = state(self.logs)["live"]
        self.assertIn("error",stale)
        self.assertNotIn("states",stale)

    def test_read_only_no_extra_captures_or_requests(self):
        for on in (False,True):
            self.cam.reads = self.planner.count = 0
            with self.agent(on).session(self.cam,allow_images=True) as s:
                self.assertEqual(s.run("查看画面"),"接收成功")
                self.cam.rgb.fill(0)
                s.call_tool("get_rgb",frame="$views.main")
                self.assertEqual((self.cam.reads,self.planner.count),(1,2))
                self.assertEqual(s.stats()["writes"],0)
            self.assertEqual(self.logs.exists(),on)
        events = state(self.logs)["events"]
        self.assertEqual([e["turn"] for e in events if e["kind"]=="reply"],[1,2])
        self.assertEqual([e["turn"] for e in events if e["kind"]=="call"],[1,1,1,0])
        shots = [e for e in events if e["kind"]=="snapshot"]
        self.assertEqual(len(shots),1)
        self.assertEqual(len(shots[0]["views"]),3)
        with Image.open(next(self.logs.glob("*/frames/*-right_wrist.jpg"))) as im:
            self.assertEqual(im.getpixel((0,0)),(80,80,80))
        self.assertNotIn("base64",str(events))

    def test_global_plan_precedes_only_the_first_batch(self):
        from tests.test_session import Planner as Script
        plan = ["采集画面","检查遮挡并核验结果"]
        p = Script({"global_plan":plan,"steps":[{"tool":"capture_multi"}],"continue":True},
                   {"answer":"ok"},{"global_plan":["确认新任务"],"answer":"done"})
        p.require_global_plan = True
        with DualAgent(runs=self.root,provider=p,monitor=True).session(self.cam) as s:
            self.assertEqual(s.run("检查遮挡"),"ok")
            self.assertEqual(s.run("另一个任务"),"done")
            self.assertEqual(s.stats()["calls"],1)
        contexts = [v[0] for v in p.sent]
        self.assertEqual([v["round"] for v in contexts],[1,2,1])
        self.assertEqual([v["request_global_plan"] for v in contexts],[True,False,True])
        self.assertIn("global_plan",contexts[0]["round_instruction"])
        self.assertEqual(contexts[1]["global_plan"],plan)
        self.assertNotIn("global_plan",contexts[2])
        events = state(self.logs)["events"]
        outlines = [e for e in events if e["kind"]=="global_plan"]
        self.assertEqual([e["steps"] for e in outlines],[plan,["确认新任务"]])
        self.assertLess(outlines[0]["id"],next(e["id"] for e in events if e["kind"]=="call"))

    def test_other_sessions_do_not_publish_frames(self):
        from assembly.client import Sim
        cell = Sim.__new__(Sim)
        cell._call = lambda op: self.cam.capture()
        with self.agent().session(cell) as watched, self.agent(False).session(cell) as private:
            watched.call_tool("capture_multi")
            private.call_tool("capture_multi")
        shots = [e for e in state(self.logs)["events"] if e["kind"]=="snapshot"]
        self.assertEqual(len(shots),1)
        self.assertEqual(self.cam.reads,2)
        self.assertIsNone(cell._motion_trace)

    def test_failure_and_nested_calls(self):
        with self.assertRaisesRegex(ValueError,"tool_denied"):
            with self.agent().session(self.cam) as s:
                s.create_skill(name="look",steps=[{"tool":"capture_multi"}])
                s.call_tool("look")
                s.call_tool("move_j")
        data = state(self.logs)
        calls = [e for e in data["events"] if e["kind"]=="call"]
        self.assertEqual(calls[2]["parent"],calls[1]["id"])
        self.assertEqual(data["events"][-1]["status"],"failed")

    def test_skipped_preview_and_redaction(self):
        with episode(self.root,"api_key=private",True) as rec:
            for _ in range(CONFIG.monitor.pending_groups):
                rec.slots.acquire()
            rec.snapshot(self.cam.capture())
            rec.emit("test",result={"reasoning":"private","password":"private","token":"private"})
        events = state(self.logs)["events"]
        self.assertNotIn("private",str(events))
        self.assertTrue(any(e.get("warning") for e in events))
        self.assertFalse(list(self.logs.glob("*/frames/*")))

    def test_simulation_journal(self):
        a = DualAgent(runs=self.root,planner="local",monitor=True)
        result = a.simulate(task="reframe_sim")
        self.assertEqual(result["execution"]["status"],"VERIFIED_SIM")
        self.assertTrue(any(e["kind"]=="journal" for e in state(self.logs)["events"]))

    def test_http_history_and_offsets(self):
        with self.agent().session(self.cam) as s:
            s.call_tool("capture",camera="main")
        first = state(self.logs)
        with episode(self.root,"第二次",True):
            pass
        self.assertNotEqual(first["run"],state(self.logs)["run"])
        srv = bind(self.logs,0,500)
        self.addCleanup(srv.server_close)
        Thread(target=srv.serve_forever,daemon=True).start()
        self.addCleanup(srv.shutdown)
        def read(url,method="GET",headers=None):
            c = HTTPConnection(*srv.server_address,timeout=3)
            try:
                c.request(method,url,headers=headers or {})
                r = c.getresponse()
                return r.status,r.read()
            finally:
                c.close()
        run = first["run"]
        base = "/api/state?run="+run
        self.assertEqual(read("/")[0],200)
        self.assertEqual(read("/app.js")[0],200)
        self.assertEqual(read(base,"POST")[0],501)
        self.assertEqual(read(base,headers={"Host":"example.org"})[0],403)
        self.assertEqual(read("/api/state?run=..")[0],404)
        self.assertEqual(read("/api/frame?run="+run+"&name=../events.jsonl")[0],400)
        filename = next((self.logs/run/"frames").glob("*.jpg")).name
        img = "/api/frame?run="+run+"&name="+filename
        self.assertTrue(read(img)[1].startswith(b"\xff\xd8"))
        self.assertEqual(json.loads(read(base)[1]),dict(first,refresh=500,runs=state(self.logs)["runs"]))
        self.assertFalse(json.loads(read(base+"&offset="+str(first["offset"]))[1])["events"])
        self.assertEqual(self.cam.reads,1)
        self.assertEqual(self.planner.count,0)
