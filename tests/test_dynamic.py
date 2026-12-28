import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dual_agent.__main__ import main
from dual_agent.dynamic import DynamicSteps
from dual_agent.reasoning import ChatPlanner, Plan, PlanError
from dual_agent.sim import VirtualStation
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD
from tests.test_vision import FakeModels


class Script:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def choose(self, data):
        context = json.loads(data)
        self.requests.append(context)
        reply = next(self.steps)
        return json.dumps(reply if isinstance(reply, dict) else {"choice": reply})


class DynamicTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = root.name
        self.models = FakeModels()
        self.agent = DualAgent(runs=root.name, models=self.models, planner="local")
        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        rgb[:, :4, 0] = 255
        rgb[:, 4:, 1] = 255
        self.frame = RGBD(rgb, np.ones((6, 8), dtype=np.float32),
                          np.array([[4., 0, 4.], [0, 4., 3.], [0, 0, 1.]]))

    def script(self, *names):
        self.agent.reasoning.provider = Script(*names)
        return self.agent.reasoning.provider.requests

    def test_fixed_default_and_invalid_fixed_sequence(self):
        out = self.agent.observe(self.frame, task="locate", target="red")
        self.assertEqual(self.models.calls, ["sam", "depth"])
        self.assertNotIn("dynamic", out["plan"])
        with self.assertRaisesRegex(PlanError, "unregistered_steps"):
            self.agent.execution.execute("invalid", Plan("locate", ("project",), "chat", 0),
                                         frame=self.frame, target="red")

    def test_reorder_with_evidence_and_persist_actual_trace(self):
        requests = self.script({"choice": "locate", "first": "refine"}, "segment")
        out = self.agent.observe(self.frame, brief="三维定位", target="red", dynamic=True)
        self.assertEqual(out["status"], "OBSERVED")
        self.assertEqual(self.models.calls, ["depth", "sam"])
        self.assertEqual(out["plan"]["steps"], ["refine", "segment", "project"])
        self.assertEqual(requests[1]["mode"], "choose_step")
        self.assertNotIn("project", requests[1]["allowed"])
        self.assertEqual(requests[1]["evidence"]["refine"]["filled_pixels"], 0)
        self.assertEqual(out["progress"]["evidence"]["segment"]["instances"], 2)
        self.assertEqual(out["progress"]["reasoning"]["round"], 2)
        self.assertEqual(len(requests), 2)  # first action folded into routing, project forced
        disk = json.loads((Path(self.root)/out["job"]/"report.json").read_text())
        self.assertEqual(disk["plan"], out["plan"])

    def test_full_depth_skips_prediction_and_holes_require_it(self):
        out = self.agent.run(task="locate", frame=self.frame, target="red", dynamic=True)
        self.assertEqual(out["plan"]["steps"], ["segment", "check_depth", "project"])
        self.assertEqual(out["progress"]["remaining"], [])
        self.assertEqual(self.models.calls, ["sam"])
        self.assertEqual(out["objects"][0]["median_fused_camera_m"][2], 1.)
        self.frame.depth_m[0, 0] = np.nan
        out = self.agent.observe(self.frame, task="locate", target="red", dynamic=True)
        self.assertEqual(out["plan"]["steps"], ["segment", "check_depth", "refine", "project"])
        self.assertEqual(out["filled_pixels"], 1)

    def test_illegal_projection_and_resume(self):
        self.script("segment", "project")
        args = dict(task="locate", target="red", job="resume", dynamic=True)
        out = self.agent.observe(self.frame, **args)
        self.assertEqual(out["status"], "WAITING_FOR_INPUT")
        self.assertEqual(out["incomplete"]["decision"], "step_not_allowed")
        self.assertEqual(self.models.calls, ["sam"])
        self.script("segment", "refine", "project")
        out = self.agent.observe(self.frame, resume=True, **args)
        self.assertEqual(out["status"], "OBSERVED")
        self.assertEqual(self.models.calls, ["sam", "depth"])
        self.assertEqual(out["progress"]["methods"]["segment"], "checkpoint")

    def test_reobserve_add_preflight_then_move(self):
        steps = ["measure", "measure", "check_view", "follow_view", "verify_frame"]
        requests = self.script(*steps)
        station = VirtualStation(sensor="transient")
        out = self.agent.simulate(task="reframe_sim", dynamic=True, station=station)
        self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
        self.assertEqual(out["plan"]["steps"], steps)
        self.assertEqual(requests[1]["evidence"]["measure"]["precision"], "bearing")
        self.assertEqual(requests[2]["evidence"]["measure"]["precision"], "fine")
        self.assertTrue(requests[3]["evidence"]["check_view"]["approved"])
        self.assertEqual(requests[4]["evidence"]["follow_view"]["slot"], 3)
        self.assertEqual(len(station.sent), 1)

    def test_no_move_on_wrong_domain_early_success_or_malformed_choice(self):
        for illegal in ["follow_view", "probe_cycle", "project", "finish", ["measure"]]:
            self.script("measure", illegal)
            station = VirtualStation()
            out = self.agent.simulate(task="preview", station=station, dynamic=True)
            self.assertEqual(out["execution"]["status"], "BLOCKED")
            self.assertFalse(station.sent)

    def test_bounded_observations(self):
        self.script(*(["measure"] * (DynamicSteps.limit+1)))
        out = self.agent.simulate(task="reframe_sim", dynamic=True)
        self.assertEqual(out["execution"]["note"], "dynamic_step_limit")
        self.assertEqual(out["execution"]["submissions"], 0)

    def test_probe_and_uncertain_receipt(self):
        out = self.agent.run(task="probe_sim", station=VirtualStation(sensor="bad_depth"), dynamic=True)
        self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
        self.assertEqual(out["progress"]["evidence"]["probe_cycle"]["tried"], [3, 2])
        station = VirtualStation(fault="lost")
        out = self.agent.simulate(task="reframe_sim", station=station, dynamic=True)
        self.assertEqual(out["execution"]["status"], "RECONCILE")
        self.assertEqual(len(station.sent), 1)

    def test_job_mode_binding_and_replay(self):
        args = dict(task="inspect", job="same", dynamic=True)
        self.agent.simulate(**args)
        self.script()
        replay = self.agent.simulate(**args)
        self.assertEqual(replay["execution"]["submissions"], 0)
        self.assertEqual(replay["plan"]["steps"], ["measure", "check_quality"])
        self.assertFalse(self.agent.reasoning.provider.requests)
        with self.assertRaisesRegex(ValueError, "already bound"):
            self.agent.simulate(task="inspect", job="same")

    def test_changed_scene_after_decision_never_moves(self):
        station = VirtualStation()
        def decide(data):
            if json.loads(data)["history"]:
                station.change(scene=2)
                return '{"choice":"follow_view"}'
            return '{"choice":"measure"}'
        with patch.object(self.agent.reasoning, "provider") as provider:
            provider.choose.side_effect = decide
            out = self.agent.simulate(task="reframe_sim", station=station, dynamic=True)
        self.assertEqual(out["execution"]["note"], "stale_advice")
        self.assertFalse(station.sent)

    def test_dynamic_prompt_and_strict_fields(self):
        with patch.dict("os.environ", DUAL_CHAT_URL="http://localhost/chat", DUAL_CHAT_MODEL="stub"), \
                patch("dual_agent.reasoning.http.client.HTTPConnection") as client:
            self.agent.reasoning.provider = ChatPlanner()
            conn = client.return_value
            reply = conn.getresponse.return_value
            reply.status = 200
            reply.read.return_value = json.dumps({"choices": [{"message": {
                "content": '{"choice":"measure","steps":["follow_view"]}'}}]}).encode()
            out = self.agent.simulate(task="inspect", dynamic=True)
            body = json.loads(conn.request.call_args.args[2])
            self.assertIn("mode=choose_step", body["messages"][0]["content"])
            self.assertEqual(out["execution"]["note"], "invalid_step_reply")
            self.assertEqual(out["execution"]["submissions"], 0)

    def test_local_resamples_transient_depth(self):
        out = self.agent.simulate(task="reframe_sim", dynamic=True,
                                  station=VirtualStation(sensor="transient"))
        self.assertEqual(out["plan"]["steps"], ["measure", "measure", "follow_view", "verify_frame"])
        self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")

    def test_skill_preferred_and_natural_language_routing_costs_one_request(self):
        self.frame.depth_m[0, 0] = np.nan
        requests = self.script("locate")
        out = self.agent.observe(self.frame, brief="定位", target="red", dynamic=True)
        self.assertEqual(out["status"], "OBSERVED")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["mode"], "route_dynamic")
        self.assertEqual(requests[0]["initial"]["locate"][0], "locate")
        self.assertEqual(out["plan"]["choices"], ["locate"])
        self.assertEqual(out["plan"]["steps"], ["segment", "check_depth", "refine", "project"])
        self.assertEqual(out["progress"]["reasoning"]["round"], 1)

    def test_switch_to_skill_reuses_segment(self):
        requests = self.script("segment", "locate")
        out = self.agent.observe(self.frame, task="locate", target="red", dynamic=True)
        self.assertEqual(out["status"], "OBSERVED")
        self.assertEqual(requests[0]["recommended"], "locate")
        self.assertIn("segment", requests[0]["steps"])
        self.assertNotIn("segment", requests[1]["skills"]["locate"])
        self.assertEqual(out["plan"]["choices"], ["segment", "locate"])
        self.assertEqual(out["plan"]["steps"], ["segment", "check_depth", "project"])
        self.assertEqual(self.models.calls, ["sam"])

    def test_combined_evidence_then_single_step(self):
        requests = self.script("preview", "follow_view", "verify_frame")
        out = self.agent.simulate(task="reframe_sim", dynamic=True)
        self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
        self.assertEqual(requests[0]["recommended"], "reframe_sim")
        self.assertEqual(requests[1]["history"], ["measure", "check_view"])
        self.assertTrue(requests[1]["evidence"]["check_view"]["approved"])
        self.assertIn("measure", requests[1]["evidence"])
        self.assertEqual(requests[1]["skills"]["reframe_sim"], ["follow_view", "verify_frame"])
        self.assertEqual(out["plan"]["steps"], ["measure", "check_view", "follow_view", "verify_frame"])
        self.assertEqual(out["execution"]["submissions"], 1)

    def test_complete_sim_skills_do_not_ask_for_internal_actions(self):
        for goal in ("inspect", "preview", "reframe_sim", "probe_sim"):
            with self.subTest(goal=goal):
                requests = self.script(goal)
                out = self.agent.simulate(task=goal, dynamic=True)
                self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
                self.assertEqual(out["plan"]["choices"], [goal])
                self.assertEqual(len(requests), 1)
                self.assertEqual(out["execution"]["planner_calls"], 1)

    def test_rejected_cross_domain_first_choice_and_unknown_receipt(self):
        self.script({"choice": "preview", "first": "probe_sim"})
        station = VirtualStation()
        with self.assertRaises(PlanError):
            self.agent.simulate(brief="预检", station=station, dynamic=True)
        self.assertFalse(station.sent)
        requests = self.script("reframe_sim")
        out = self.agent.simulate(task="reframe_sim", station=VirtualStation(fault="lost"), dynamic=True)
        self.assertEqual(out["execution"]["status"], "RECONCILE")
        self.assertEqual(out["plan"]["steps"], ["measure", "follow_view"])
        self.assertEqual(out["execution"]["submissions"], 1)
        self.assertEqual(len(requests), 1)

    def test_standalone_read_only_goals(self):
        requests = self.script()
        station = VirtualStation(sensor="bad_depth")
        out = self.agent.run(task="measure", station=station, dynamic=True)
        self.assertEqual(out["plan"]["steps"], ["measure"])
        self.assertFalse(station.sent)
        out = self.agent.observe(self.frame, task="check_depth", dynamic=True)
        self.assertEqual(out["plan"]["steps"], ["check_depth"])
        self.assertEqual(out["raw_missing"], 0)
        self.assertFalse(self.models.calls)
        self.assertFalse(requests)
        with self.assertRaises(PlanError):
            self.agent.simulate(task="measure")
        with self.assertRaises(PlanError):
            self.agent.observe(self.frame, task="measure", dynamic=True)

    def test_dedicated_depth_skips_redundant_check(self):
        out = self.agent.observe(self.frame, task="depth", dynamic=True)
        self.assertEqual(out["plan"]["steps"], ["refine"])
        self.assertEqual(self.models.calls, ["depth"])

    def test_read_only_measure_does_not_scan_in_motion_goal(self):
        self.script("measure")
        station = VirtualStation(sensor="empty")
        out = self.agent.simulate(task="reframe_sim", station=station, dynamic=True)
        self.assertFalse(station.sent)
        self.assertNotEqual(out["execution"]["status"], "VERIFIED_SIM")

    def test_partial_failure_breaks_skill_without_false_success(self):
        requests = self.script("locate", "refine", "move_view")
        with patch.object(self.models, "segment", side_effect=FileNotFoundError):
            out = self.agent.observe(self.frame, task="locate", target="red", dynamic=True)
        self.assertEqual(out["status"], "WAITING_FOR_INPUT")
        self.assertEqual(requests[1]["errors"]["segment"], "dependency_missing")
        self.assertEqual(requests[1]["skills"], {})
        self.assertNotIn("project", requests[1]["allowed"])
        self.assertNotIn("project", out["plan"]["steps"])
        self.assertEqual(out["progress"]["completed"], ["refine"])

    def test_skill_vs_steps_same_result_and_fewer_requests(self):
        traces = []
        for sequence in [("reframe_sim",), ("measure", "follow_view", "verify_frame")]:
            requests = self.script(*sequence)
            out = self.agent.simulate(task="reframe_sim", dynamic=True)
            self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
            self.assertEqual(out["execution"]["planner_calls"], len(sequence))
            self.assertEqual(len(requests), len(sequence))
            traces.append(out["plan"]["steps"])
        self.assertEqual(traces[0], traces[1])

    def test_cli_centered_skips_move(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = main(["sim", "--task", "reframe_sim", "--slot", "0", "--dynamic",
                         "--once", "--planner", "local", "--runs", self.root])
        self.assertEqual(code, 0)
        result = json.loads(stream.getvalue())
        self.assertEqual(result["plan"]["steps"], ["measure", "verify_frame"])
        self.assertEqual(result["execution"]["submissions"], 0)
        self.assertEqual(result["progress"]["remaining"], [])
