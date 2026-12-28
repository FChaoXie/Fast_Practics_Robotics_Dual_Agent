"""Guarded RAM smoke test. Checks measured observations, never the simulator's part pose."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dual_agent.config import CONFIG
from dual_agent.system import DualAgent
from tools.run_assembly import OfflineRAM
from .client import Sim


class AgentAssembly(unittest.TestCase):
    def test_ram_visual_review(self):
        with TemporaryDirectory() as root, patch.object(CONFIG.monitor,"serve",False):
            agent = DualAgent(runs=root,provider=OfflineRAM(),monitor=True)
            with Sim("ram",seed=42) as cell, agent._session(
                    cell,allow_motion=True,max_requests=6,max_calls=39,on_pause=None) as s:
                log = s.trace.path/"events.jsonl"
                result = s.run("插入内存条并复核")
                self.assertTrue(result.startswith("REVIEW"))
                self.assertEqual(s.stats()["captures"],5)
                self.assertEqual(s.stats()["requests"],6)
                self.assertEqual(s.stats()["calls"],39)
                observed = s.state.variables["edges"]
                self.assertEqual(observed["status"],"measured_only")
                self.assertGreaterEqual(len(observed["per_view_m"]),2)
                self.assertLess(observed["difference_mm"],1.0)
                for key in ("left_m","right_m"):
                    self.assertLess(abs(observed[key]-.035),.0015)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(sum(e["kind"]=="snapshot" for e in rows),5)
            self.assertEqual(sum(e["kind"]=="reply" and "decision" in e["result"] for e in rows),6)
            checks = [e for e in rows if e["kind"]=="preflight"]
            moves = [e for e in rows if e["kind"]=="motion"]
            self.assertEqual(len(moves),27)
            self.assertEqual(len(checks),len(moves))
            for c,m in zip(checks,moves,strict=True):
                self.assertEqual(c["parent"],m["parent"])
                self.assertEqual(c["status"],"previewed")
                self.assertLess(c["id"],m["id"])
                self.assertNotIn("ticket",c)
            print(result)
