"""Additional capability contracts, with all device operations simulated."""
from unittest import TestCase
from unittest.mock import patch
import json

import numpy as np

from harness import Workcell, read_cell, ToolSession, Journal, build_catalog
from harness.planner.planning import JsonModel
from harness.cli import parser, execute


class Portability(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.s = ToolSession(self.cell, journal=self.log)

    def test_cameras_and_catalog_reuse(self):
        first = self.s.call_tool("capture_multi")
        self.assertEqual(list(first), ["fixed", "left_wrist"])
        single, cal = read_cell("piper_left")
        with Workcell(single, cal, backend=self.cell.backend) as cell:
            self.assertEqual(cell.inventory.choose("camera", "gemini305"), "left_wrist")
        result = execute(parser().parse_args(["catalog", "--platform", "piper", "--query", "adjust_view"]))
        self.assertIn("rear_wrist", result[0]["resources"]["wrist_camera"])
        self.assertTrue(result[0]["bound"])
        self.assertTrue(self.s.resolve("acquire_view")["writes"])

    def test_relative_motion_and_cartesian_samples(self):
        call = self.s.call_tool
        start = np.eye(4)
        target = np.eye(4)
        target[0, 3] = .06
        points = call("preview_motion", start=start, end=target, samples=3)
        np.testing.assert_allclose(np.asarray(points)[:, 0, 3], [0, .03, .06])
        self.assertFalse(self.cell.backend.writes)
        call("move_relative", delta_m=[.06, 0, 0])
        call("rotate_relative", rotvec_rad=[0, 0, np.pi/2])
        call("move_relative", delta_m=[.02, 0, 0], reference="tcp")
        p = np.array(call("get_end_pose")["T_base_tcp"])
        np.testing.assert_allclose(p[:3, 3], [.06, .02, 0])
        self.assertEqual(len(self.cell.backend.writes), 3)

    def test_view_acquisition_reuses_measurement_or_moves_once(self):
        call = self.s.call_tool
        m = call("measure", camera="left_wrist")
        args = dict(camera="left_wrist", T_base_camera=np.eye(4).tolist())
        reuse = call("acquire_view", current=m, **args)
        self.assertFalse(reuse["moved"])
        self.assertFalse(self.cell.backend.writes)
        new = call("acquire_view", **args)
        self.assertEqual(len(self.cell.backend.writes), 1)
        self.assertNotEqual(new["measurement"]["frame_id"], m["frame_id"])

    def test_late_binding_allows_another_observation_provider(self):
        c = build_catalog()
        @c.register("other", "region_depth_statistics", context=True, observation=True)
        def other(ctx, camera, **kwargs):
            return ctx.call("measure", camera=camera)
        s = ToolSession(self.cell, catalog=c, journal=self.log)
        r = s.run_task(dict(goal="Try another sampling method.", steps=[
            {"tool":"measure", "alternatives":["other"],
             "args":{"selector":{"roi":[0,0,1,1]},"camera":"fixed"}}],
            verification={"id":"measured"}))
        self.assertEqual(r.status, "SUCCEEDED")
        self.assertFalse(r.actions)
        self.assertEqual(self.log.load(r.job_id)["captures"], 2)

    def test_model_transport_is_explicit(self):
        model = JsonModel("http://example.invalid/v1/chat/completions","offline-test",api_key="sample")
        with patch("harness.planning.urlopen") as send:
            send.return_value.__enter__.return_value.read.return_value = json.dumps({
                "choices":[{"message":{"content":json.dumps({"steps":[]})}}],"usage":{"total_tokens":20}
            }).encode()
            self.assertEqual(model("Return JSON",{"frame":{"rgb":np.zeros((20,20,3))}}), {"steps":[]})
            payload = json.loads(send.call_args.args[0].data)
            self.assertNotIn("rgb",payload["messages"][1]["content"])
            self.assertEqual(model.usage["total_tokens"], 20)

    def test_numeric_budget_is_only_from_task(self):
        with Workcell(*read_cell("replay")) as cell:
            s = ToolSession(cell, journal=self.log)
            req = dict(goal="Read the depth.", required_effects=["region_depth_statistics"],
                       verification={"id":"measured"}, budget={"captures":1})
            result = s.run_task(req)
            self.assertEqual(result.status, "WAITING_INPUT")
            self.assertEqual(self.log.load(result.job_id)["captures"], 1)
            self.assertFalse(result.actions)
