"""The same task, catalog, plan and verdict must travel between workcells."""
from importlib.util import find_spec
import unittest

import numpy as np

from harness.adapters.hardware import Hardware
from harness.adapters.mujoco import Mujoco
from harness.adapters.synthetic import Replay, Sim, sample
from harness.runtime.cell import ROOT, Workcell, read_cell, read_json
from harness.runtime.journal import Journal
from harness.runtime.session import ToolSession


def depth_task(target):
    return read_json(ROOT / "tasks" / f"check_{target}_depth.json")


def fake_cell(samples, calls):
    class Camera:
        def __init__(self, device, calibration):
            self.device = device

        def call(self, operation):
            calls.append((self.device["id"], operation))
            return sample(self.device["sample"])

        def close(self):
            pass

    config = dict(workcell_id="fake-bench", platform="piper",
                  devices=[dict(id=name, kind="camera", driver="fake", sample=entry)
                           for name, entry in samples.items()])
    adapter = Hardware(config, {}, factories={"fake": Camera})
    return Workcell(config, backend=adapter)


def simulation(platform):
    # Bind offline adapters explicitly, regardless of local hardware preferences.
    config, calibration = read_cell(platform)
    adapter = {"sim": Sim, "replay": Replay, "mujoco": Mujoco}[platform]
    return Workcell(config, calibration, backend=adapter(config, calibration))


class BackendParity(unittest.TestCase):
    def setUp(self):
        self.journal = Journal(":memory:")
        self.addCleanup(self.journal.close)

    def inspect(self, cell, target, camera, depth_m, captures):
        session = ToolSession(cell, journal=self.journal)
        out = session.run_task(depth_task(target))
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(out.actions, ())
        job = self.journal.load(out.job_id)
        self.assertEqual(job["captures"], captures)
        self.assertEqual(job["steps"][0]["tool"], "inspect")
        measurement = out.facts["step1"]["measurement"]
        self.assertEqual(measurement["camera"], camera)
        self.assertAlmostEqual(measurement["median_m"], depth_m, places=3)
        events = self.journal.events(out.job_id)
        self.assertEqual(sum(e["kind"] == "recovery" for e in events), captures - 1)
        self.assertEqual([e["gaps"] for e in events if e["kind"] == "verification"], [[]])
        attempts = [e["skill"] for e in events if e.get("name") == "inspect"]
        self.assertEqual([s["status"] for s in attempts], ["NEED_EVIDENCE"] * (captures-1) + ["VERIFIED"])
        self.assertEqual(attempts[-1]["evidence"], [measurement["frame_id"]])
        self.assertEqual(attempts[-1]["version"], session.resolve("inspect")["version"])
        return [(e["kind"], e.get("name"), e.get("version")) for e in events]

    def test_part_and_fixture_on_sim_and_fake_hardware(self):
        for target, depth in (("part", .4), ("fixture", .52)):
            with self.subTest(target=target), simulation("sim") as sim:
                sim_trace = self.inspect(sim, target, "fixed", depth, 1)
                self.assertEqual(sim.backend.writes, [])
                calls = []
                with fake_cell({"fixed": "normal"}, calls) as fake:
                    self.assertEqual(self.inspect(fake, target, "fixed", depth, 1), sim_trace)
                self.assertEqual(calls, [("fixed", "capture")])

    def test_replay_and_fake_hardware_select_second_camera(self):
        for target, depth in (("part", .4), ("fixture", .52)):
            with self.subTest(target=target), simulation("replay") as replay:
                trace = self.inspect(replay, target, "alternate", depth, 2)
                calls = []
                with fake_cell({"fixed": "missing_depth", "alternate": "normal"}, calls) as fake:
                    self.assertEqual(self.inspect(fake, target, "alternate", depth, 2), trace)
                self.assertEqual(calls, [("fixed", "capture"), ("alternate", "capture")])

    def test_missing_depth_on_both_cameras(self):
        calls = []
        with fake_cell({"a": "missing_depth", "b": "missing_depth"}, calls) as fake:
            session = ToolSession(fake, journal=self.journal)
            for target in ("part", "fixture"):
                out = session.run_task(depth_task(target))
                self.assertEqual(out.status, "WAITING_INPUT")
                self.assertIn("missing_depth", out.reason)
                self.assertFalse(out.actions)
                self.assertFalse(out.facts)
        self.assertEqual(calls, [("a", "capture"), ("b", "capture")] * 2)

    @unittest.skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_part_and_fixture_on_physics_renderer(self):
        with simulation("mujoco") as mj, simulation("sim") as sim:
            for target, depth, simulated in (("part", .900, .4), ("fixture", .914, .52)):
                with self.subTest(target=target):
                    self.assertEqual(self.inspect(mj, target, "fixed", depth, 1),
                                     self.inspect(sim, target, "fixed", simulated, 1))

    def motion(self, platform):
        q = [.1, -.1, .1, .1, -.1, .1]
        width = .025
        task = dict(goal="Read joint and gripper feedback after the action.", steps=[
            dict(tool="move_j", args=dict(arm="left", q_rad=q)),
            dict(tool="set_gripper_width", args=dict(arm="left", width_m=width)),
            dict(tool="get_joints", args=dict(arm="left")),
            dict(tool="get_gripper_feedback", args=dict(arm="left")),
        ], verification=dict(id="all", rules=[
            dict(id="near", value="$get_joints.q_rad", target=q, atol=.001),
            dict(id="near", value="$get_gripper_feedback.width_m", target=width, atol=.001),
        ]))
        with simulation(platform) as cell:
            session = ToolSession(cell, journal=self.journal)
            result = session.run_task(task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertEqual([a["intent"]["operation"] for a in result.actions],
                             ["move_j", "set_gripper_width"])
            for a in result.actions:
                receipt = result.facts[a["intent"]["operation"]]
                self.assertEqual(receipt["state"], "COMPLETED")
                self.assertEqual(receipt["action_id"], a["id"])
            np.testing.assert_allclose(result.facts["get_joints"]["q_rad"], q, atol=.001)
            self.assertAlmostEqual(result.facts["get_gripper_feedback"]["width_m"], width, places=3)
            # A completed width action with no observation of an object cannot establish a grasp.
            task["verification"] = {"id": "grasp", "value": "$get_gripper_feedback"}
            unverified = session.run_task(task)
            self.assertEqual(unverified.status, "REVIEW")
            self.assertIn("missing_grasp_observation", unverified.reason)
            self.assertEqual([a["state"] for a in unverified.actions], ["COMPLETED", "COMPLETED"])
            return [(e["kind"], e.get("name")) for e in self.journal.events(result.job_id)]

    def test_sim_feedback_and_receipts(self):
        self.motion("sim")

    @unittest.skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_mujoco_feedback_and_receipts(self):
        self.assertEqual(self.motion("mujoco"), self.motion("sim"))
