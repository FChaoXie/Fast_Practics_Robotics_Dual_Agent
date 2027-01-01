"""Local faults, model revision, durable prompts and acknowledgements, without network or hardware."""
from tests.replies import human_choice
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import sys

from harness import ToolSession, read_cell, Journal, Workcell
from harness.planner.planning import JsonModel, ModelPlanner
from tests.resilience.test_recovery import FaultBench, jaw_steps, width_task


def measurement():
    return {"goal": "Measure", "verification": {"id": "measured"},
            "steps": [{"tool":"measure", "as":"reading", "args":{"camera":"fixed"}}]}


class Supervision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Journal(self.root / "db")
        self.addCleanup(self.db.close)
        config, calibration = read_cell("sim")
        self.bench = FaultBench(config, calibration)
        self.cell = Workcell(config, calibration, backend=self.bench)
        self.addCleanup(self.bench.close)
        self.s = ToolSession(self.cell, journal=self.db)

    def stages(self, result):
        return [e["strategy"] for e in self.db.events(result.job_id) if e["kind"] == "recovery"]

    def test_fresh_observation_before_advisor(self):
        advisor = Mock(spec=["plan"])
        self.bench.bad_frames = 1
        result = self.s.run(measurement(), advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED")
        self.assertEqual(self.stages(result), ["local_refresh"])
        advisor.plan.assert_not_called()

    def test_local_then_advisor_then_success(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = dict(probes=[], steps=[{"tool":"measure","as":"reading","args":{"camera":"left_wrist"}}])
        self.bench.bad_frames = 2
        result = self.s.run(measurement(), advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED")
        self.assertEqual(result.facts["reading"]["camera"], "left_wrist")
        self.assertIn("frame unavailable", advisor.plan.call_args.args[-1]["failure"]["error"])
        self.assertEqual(self.stages(result), ["local_refresh","model_revision"])

    def test_human_receives_one_question_and_can_retry_original_after_model_outage(self):
        self.bench.bad_frames = 2
        advisor = Mock(spec=["plan"])
        advisor.plan.side_effect = OSError("offline")
        def respond(result):
            self.assertEqual(result.status, "WAITING_INPUT")
            self.assertIn("offline", result.reason)
            self.db.advise(result.job_id, result.version, result.question_id, "/retry")
        self.s.on_pause = Mock(side_effect=respond)
        result = self.s.run(measurement(), advisor=advisor)
        self.assertEqual(result.status, "SUCCEEDED")
        self.s.on_pause.assert_called_once()
        self.assertEqual(self.stages(result), ["local_refresh","model_revision","human"])
        advisor.plan.assert_called_once()

    def test_advice_resolves_planner_question(self):
        self.bench.bad_frames = 2
        advisor = Mock(spec=["plan"])
        advisor.plan.side_effect = [human_choice("Which camera?"), {"probes": [], "steps":measurement()["steps"]}]
        self.s.on_pause = lambda r: self.db.advise(r.job_id,r.version,r.question_id,"fixed")
        result = self.s.run(measurement(), advisor=advisor)
        self.assertEqual(result.status,"SUCCEEDED")
        self.assertEqual(advisor.plan.call_args.args[-1]["advice"], "fixed")

    def test_verifier_failure_triggers_local_read_and_planner(self):
        task = width_task()
        task.verification["target"] = .025
        advisor = Mock(spec=["plan"])
        revised = jaw_steps("left", .025)
        revised[0]["step_id"] = "set_width"
        advisor.plan.return_value = {"probes": [{"step_ref": "set_width"}], "steps": revised}
        result = self.s.run(task, advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED")
        self.assertEqual(self.stages(result), ["local_refresh","model_revision"])

    def test_nested_write_is_not_duplicated_during_model_revision(self):
        task = dict(goal="Grasp", verification={"id":"grasp"}, steps=[
            {"tool":"grasp_object","args":{"width_m":.017,"arm":"left"}}])
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = {"probes": [], "steps":task["steps"]}
        result = self.s.run(task, advisor=advisor, wait=False)
        self.assertEqual(result.status,"WAITING_INPUT")
        self.assertEqual(len(self.bench.writes),1)
        self.assertEqual(self.stages(result), ["local_refresh","model_revision","human"])
        self.bench.holding = True
        retry = self.s.follow(result.job_id, advisor=advisor, wait=False)
        self.assertEqual(retry.status, "SUCCEEDED")
        self.assertEqual(len(self.bench.writes),1)

    def test_reconcile_waits_for_actual_record_no_advisor(self):
        self.bench.lose_receipt = True
        advisor = Mock(spec=["plan"])
        def reconcile():
            row = self.db.outstanding(self.cell.id)
            self.db.reconcile(row["id"],"COMPLETED","bench","controller log")
        with patch("harness.supervision.Supervisor._input",side_effect=reconcile):
            result = self.s.run(width_task(), advisor=advisor)
        self.assertEqual(result.status,"SUCCEEDED")
        advisor.plan.assert_not_called()
        self.assertEqual(len(self.bench.writes),1)

    def test_add_missing_rule_but_no_repeat_write(self):
        task = width_task()
        task.verification = {}
        self.s.on_pause = lambda r: self.db.advise(r.job_id,r.version,r.question_id,
            '/verify {"id":"equals","value":"$reading.width_m","target":0.016}')
        result = self.s.run(task,advisor=None)
        self.assertEqual(result.status,"SUCCEEDED")
        self.assertEqual(len(self.bench.writes),1)

    def test_explicit_inspect_image_reaches_replan_only(self):
        task = dict(goal="Observe",steps=[{"tool":"capture"},{"tool":"inspect_image","args":{"image":"$capture"}},
                                       {"tool":"replan"}],verification={"id":"measured"})
        with patch("harness.planning.urlopen") as send:
            send.return_value.__enter__.return_value.read.return_value = json.dumps({
                "choices":[{"message":{"content":json.dumps({"probes": [], "steps":measurement()["steps"]})}}]
            }).encode()
            result = self.s.run(task, advisor=ModelPlanner(JsonModel(api_key="test")),wait=False)
        self.assertEqual(result.status,"SUCCEEDED",result.reason)
        content = json.loads(send.call_args.args[0].data)["messages"][1]["content"]
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertNotIn("base64",json.dumps(self.db.events(result.job_id)))
        self.assertFalse(self.s.pending_images)

    def test_background_stdin_eof_stays_alive_and_accepts_sqlite_reply(self):
        path = self.root/"task.json"
        task = measurement()
        task.pop("verification")
        path.write_text(json.dumps(task))
        process = subprocess.Popen([sys.executable,"-m","harness","--database",str(self.root/"db"),
            "run","--task",str(path),"--planner","local"], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            deadline = time.monotonic()+10
            while time.monotonic()<deadline:
                rows=self.db.jobs()
                if rows and rows[0]["status"]=="WAITING_INPUT":
                    break
                if process.poll() is not None:
                    self.fail(process.communicate())
                time.sleep(.05)
            job=self.db.load(rows[0]["job_id"])
            time.sleep(.4)
            self.assertIsNone(process.poll())
            self.assertTrue(self.db.advise(job["id"],job["version"],job["question"],'/verify {"id":"measured"}'))
            output, error = process.communicate(timeout=8)
            self.assertEqual(json.loads(output)["status"],"SUCCEEDED",error)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_manual_steps_without_a_network(self):
        task = measurement()
        task["steps"][0]["tool"] = "unavailable_for_fixture"
        self.s.on_pause = lambda r: self.db.advise(r.job_id, r.version, r.question_id,
            '/steps [{"tool":"measure","as":"reading","args":{"camera":"fixed"}}]')
        result = self.s.run(task, advisor=None)
        self.assertEqual(result.status, "SUCCEEDED")

    def test_unchanged_replan_turn_reaches_human(self):
        steps = [{"tool":"measure"}, {"tool":"replan"}]
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = {"probes": [], "steps":steps}
        result = self.s.run({"goal":"Inspect the image", "steps":steps}, advisor=advisor, wait=False)
        self.assertEqual(result.status,"WAITING_INPUT")
        self.assertIn("new steps",result.reason)
        advisor.plan.assert_called_once()
