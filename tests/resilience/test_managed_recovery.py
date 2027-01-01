"""Regression scenarios use only simulation, SQLite and injected planning responses."""
from tests.replies import human_choice
import unittest
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, Workcell, ToolSession, read_cell
from harness.planner.planning import ModelPlanner
from harness.perception.vision import check_quality, mask_stats, depth_stats

RED = {"lower": [150, 0, 0], "upper": [255, 100, 100]}
MOVE = {"tool": "set_gripper_width", "step_id": "set_width", "args": {"arm": "left", "width_m": .02}}
READ = {"tool": "get_gripper_feedback", "args": {"arm": "left"}}
WIDTH = {"id": "equals", "value": "$get_gripper_feedback.width_m", "target": .02}


class Managed(unittest.TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.db)
        self.backend = self.cell.backend

    def advise(self, prompt, advice):
        self.assertTrue(self.db.advise(prompt.job_id, prompt.version, prompt.question_id, advice))
        return self.session.follow(prompt.job_id, advisor=None, wait=False)

    def test_original_stats_plus_known_reference(self):
        m = mask_stats(np.ones((3, 2), bool))
        self.assertEqual([m["area_px"], m["center_uv"], m["box"]], [6, [.5, 1.], [0, 0, 1, 2]])
        d = depth_stats(np.array([.4, 0., np.nan, .4]))
        self.assertEqual([d["count"], d["p05_m"], d["p95_m"]], [2, .4, .4])
        self.assertTrue(check_quality(d, max_spread_m=.001)["ok"])
        self.assertFalse(check_quality(d, max_error_m=.001)["ok"])
        self.assertIn("max_error_m", check_quality(d, reference_m=.405, max_error_m=.001)["gaps"])
        self.assertFalse(check_quality(dict(d, spread_m=float("nan")), max_spread_m=.005)["ok"])
        self.assertFalse(check_quality(dict(d, median_m=float("nan")))["ok"])
        with self.assertRaises(ValueError):
            check_quality(d, min_valid_fraction=1.2)

    def test_refresh_scalar_measurement_and_then_act_once(self):
        original = self.backend.call
        def partial(device, op, **kw):
            data = original(device, op, **kw)
            if op == "capture" and self.backend.counts[device] == 1:
                data["depth"][2:5, :] = 0
            return data
        self.backend.call = partial
        advisor = Mock(spec=["plan"])
        t = {"goal": "Remeasure before adjusting the gripper", "verification": WIDTH, "steps": [
            {"tool":"measure","as":"result","args":{"camera":"fixed","selector":RED}},
            {"tool":"check_quality","args":{"measurement":"$result","min_valid_fraction":.9}},
            MOVE, READ]}
        result = self.session.run(t, advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.backend.counts["fixed"], 2)
        self.assertEqual(len(result.actions), 1)
        advisor.plan.assert_not_called()

    def test_failed_explicit_quality_check_cannot_be_removed_by_replanning(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = {"probes": [{"step_ref": "set_width"}], "steps": [MOVE, READ]}
        t = {"goal":"Assess quality","verification":WIDTH, "steps":[
            {"tool":"measure","args":{"camera":"fixed","selector":RED}},
            {"tool":"check_quality","args":{"measurement":"$measure","min_pixels":5000}}, MOVE, READ]}
        result = self.session.run(t, advisor=advisor, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertIn("cannot skip", result.reason)
        self.assertEqual(len(self.backend.writes), 0)
        self.assertEqual(self.advise(result, '/steps [{"tool":"enable_arm"}]').status, "WAITING_INPUT")
        self.assertEqual(len(self.backend.writes), 0)

    def test_motion_guard_nested_alias_and_model_cannot_weaken_requirement(self):
        t = {"goal": "Observe first", "verification": WIDTH,
             "constraints":{"quality_before_motion":{"camera":"fixed","selector":RED,
                 "criteria":{"min_valid_fraction":1., "reference_m":.41,"max_error_m":.001}}},
             "steps":[{"tool":"grip","args":{"width":.02}}, READ]}
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = {"probes": [{"step_ref": "set_width"}], "steps": [MOVE, READ]}
        state = self.session.run(t, advisor=advisor, wait=False)
        self.assertEqual(state.status,"WAITING_INPUT")
        self.assertIn("max_error_m",state.reason)
        self.assertEqual(self.backend.writes, [])
        self.assertEqual(self.backend.counts["fixed"],2)
        t["constraints"]["quality_before_motion"]["criteria"]["reference_m"] = .4
        verified = self.session.run(t, advisor=None, wait=False)
        self.assertEqual(verified.status,"SUCCEEDED",verified.reason)
        self.assertEqual(len(self.backend.writes),1)

    def test_request_limit_preserves_human_advice_and_estimates(self):
        model = Mock(side_effect=[human_choice("Which camera?", estimated_rounds=3),
                                  {"probes": [], "steps":[{"tool":"measure","args":{"camera":"fixed"}}],
                                   "outline":["Check depth from the fixed camera with measure"], "estimated_rounds":2}])
        planner = ModelPlanner(model)
        self.session.planner = planner
        replies = iter(["fixed", "/extend"])
        self.session.on_pause = lambda r: {"advice": next(replies)}
        result = self.session.run({"goal":"Measure","verification":{"id":"measured"},
                                  "budget":{"requests":1}})
        self.assertEqual(result.status,"SUCCEEDED")
        self.assertEqual(model.call_count,2)
        last = model.call_args.args[1]["history"]
        self.assertEqual(last["advice"],"fixed")
        self.assertEqual(last["progress"]["expected_rounds"],3)
        self.assertEqual(self.db.load(result.job_id)["expected_rounds"],2)

    def test_nested_call_extension_is_not_an_extra_model_request(self):
        task = {"goal":"Measure","steps":[{"tool":"measure"}],"verification":{"id":"measured"},
                "budget":{"calls":1,"requests":1}}
        result = self.session.run(task, advisor=None, wait=False)
        self.assertEqual(result.status,"WAITING_INPUT")
        self.assertEqual(self.advise(result, "/extend").status, "SUCCEEDED")
        self.assertEqual(self.db.load(result.job_id)["limits"]["requests"],1)

    def test_pure_failure_cache_avoids_repeat_until_advice(self):
        probe = Mock(side_effect=ValueError("bad dimensions"))
        self.session.catalog.register("dimensions")(probe)
        result = self.session.run({"goal":"Compute","steps":[{"tool":"dimensions"}]},
                                  advisor=None, wait=False)
        self.assertIn("repeated_failure", result.reason)
        self.assertEqual(probe.call_count, 1)
        self.advise(result, "/retry")
        self.assertEqual(probe.call_count, 2)

    def test_in_flight_cannot_pass_verification_or_advance_cursor(self):
        original = self.backend.call
        def send(arm, op, **kwargs):
            result = original(arm, op, **kwargs)
            return {"state":"IN_FLIGHT"} if op=="set_gripper_width" else result
        self.backend.call = send
        advisor = Mock(spec=["plan"])
        task = {"goal":"Read back","steps":[MOVE,READ],"verification":WIDTH}
        result = self.session.run(task, advisor=advisor, wait=False)
        self.assertEqual(result.status,"RECONCILE")
        self.assertEqual(self.db.load(result.job_id)["position"],0)
        self.db.reconcile(result.actions[0]["id"],"COMPLETED","tester","checked simulation")
        final = self.session.follow(result.job_id, advisor=advisor, wait=False)
        self.assertEqual(final.status,"SUCCEEDED",final.reason)
        self.assertEqual(len(self.backend.writes),1)
        advisor.plan.assert_not_called()

    def test_lock_never_released_by_planner_or_plain_advice(self):
        stop = self.session.call_tool("stop_motion")
        task = {"goal":"Read back","steps":[MOVE,READ],"verification":WIDTH}
        advisor = Mock(spec=["plan"])
        def unlock():
            self.db.unlock_motion(self.cell.id,stop["lock_id"],"tester","simulated standstill")
        self.session.on_pause = lambda r: {"advice":"/retry"}
        with patch("harness.supervision.Supervisor._input",side_effect=unlock):
            result = self.session.run(task, advisor=advisor)
        self.assertEqual(result.status,"SUCCEEDED")
        advisor.plan.assert_not_called()

    def test_real_workcell_can_withhold_image_from_model(self):
        self.cell.config["platform"]="piper"  # Synthetic backend remains installed.
        self.cell.config["allow_image_upload"] = False
        model = Mock(return_value={"probes": [], "steps":[{"tool":"measure"}]})
        task = {"goal":"Inspect","steps":[{"tool":"capture"},{"tool":"inspect_image",
                "args":{"image":"$capture"}},{"tool":"replan"}],"verification":{"id":"measured"}}
        outcome=self.session.run(task, advisor=ModelPlanner(model),wait=False)
        self.assertEqual(outcome.status,"SUCCEEDED")
        history=model.call_args.args[1]["history"]
        self.assertNotIn("images",history)
        self.assertTrue(history["images_withheld"])
