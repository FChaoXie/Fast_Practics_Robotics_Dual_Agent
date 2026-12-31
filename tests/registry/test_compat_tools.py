import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell, build_catalog


class SharedTools(unittest.TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        catalog = build_catalog()
        self.session = ToolSession(self.cell, journal=self.db, catalog=catalog)
        self.call = self.session.call_tool

    def test_inventory_and_reads(self):
        data = self.call("get_workcell")
        self.assertEqual(data["arms"], ["left", "rear"])
        self.assertEqual(data["mounts"]["left_wrist"], "left")
        self.assertIn("grip", data["motion_tools"])
        self.assertEqual(self.call("get_tcp", arm="operator"), np.eye(4).tolist())
        self.assertEqual(len(self.call("get_robot_state")["rear"]["dq"]), 7)
        self.assertFalse(self.cell.backend.writes)
        result = self.call("grip", arm="observer", width=.021)
        self.assertEqual(result["state"], "COMPLETED")
        self.assertEqual(self.call("get_gripper", arm="rear"), .021)
        self.assertEqual(self.call("get_robot_state", arm="observer")["width"], .021)
        self.assertEqual(len(self.cell.backend.writes), 1)

    def test_contrast_staleness_and_depth(self):
        f = self.call("capture")
        quality = self.call("evaluate_view", frame=f)
        self.assertFalse(quality["stale"])
        self.assertAlmostEqual(quality["valid_fraction"], 1/3)
        self.assertGreater(quality["contrast"], 0)
        self.call("grip", width=.017)
        g = self.call("capture", camera="left_wrist")
        g["depth"][:] = 1.
        result = self.call("compare_views", first=f, second=g)
        self.assertTrue(result["first"]["stale"])
        self.assertFalse(result["second"]["stale"])
        self.assertAlmostEqual(result["valid_fraction_change"], 2/3)

    def test_overlay_original_and_fused_source(self):
        f, g = self.call("capture_multi").values()
        rgb = self.call("get_rgb", frame=f)
        orig = rgb.copy()
        mask = self.call("color_mask", image=g["rgb"], lower=[150,0,0], upper=[255,60,60])
        overlay = self.call("render_overlay", image=rgb, mask=mask, boxes=[[0,0,3,3]], points=[[20,5]])
        self.assertTrue(np.array_equal(orig, rgb))
        self.assertFalse(np.array_equal(orig, overlay))
        result = self.call("inspect_image", image=overlay)
        self.assertTrue(np.array_equal(result["rgb"], overlay))
        job, = self.session.pending_images
        self.assertEqual(self.session.pending_images[job][0]["id"], result["id"])
        meta = self.call("artifact_source", ref=overlay)
        self.assertEqual(meta["producer"], "render_overlay")
        self.assertEqual({x["frame_id"] for x in meta["frames"]}, {f["frame_id"], g["frame_id"]})
        self.assertNotIn("rgb", self.db.events(job)[1]["output"])

    def test_export_three_formats(self):
        with tempfile.TemporaryDirectory() as temp, patch("harness.compat_tools.ROOT", Path(temp)):
            f = self.call("capture")
            cloud = self.call("point_cloud", frame=f)
            paths = [self.call("save_artifact", ref=arr, fmt=fmt)["path"]
                     for arr, fmt in ((f["rgb"],None), (cloud,"npy"), (cloud,"ply"))]
            np.testing.assert_array_equal(cv2.imread(paths[0])[...,::-1], f["rgb"])
            np.testing.assert_allclose(np.load(paths[1]), cloud)
            np.testing.assert_allclose(np.loadtxt(paths[2], skiprows=7), cloud)
            self.assertEqual(self.call("save_artifact", ref=f)["path"], paths[0])
            self.assertEqual(self.call("artifact_source", ref=cloud)["frames"][0]["camera"], "fixed")

    def test_declarative_composition_and_lookup(self):
        self.call("create_skill", name="conditional_pose", steps=[
            {"tool": "get_tcp", "as": "pose", "when": {"left": "$args.take", "op": "==", "right": True}}
        ], outputs={"chosen": "$pose"})
        self.assertIsNone(self.call("conditional_pose", take=False)["chosen"])
        self.assertEqual(self.call("conditional_pose", take=True)["chosen"], np.eye(4).tolist())
        self.assertEqual(self.call("describe_tool", name="conditional_pose")["kind"], "skill")
        self.assertEqual(self.call("search_tools", query="conditional_pose")["matches"][0]["name"],
                         "conditional_pose")
        result = self.call("search_tools", query="gripper")
        self.assertIn("get_gripper", [x["name"] for x in result["matches"]])
        self.assertEqual(self.call("remember", name="offset", value=[1,2,3]), [1,2,3])
        self.assertEqual(self.session.memory["offset"], [1,2,3])

    def test_numeric_definition_roundtrip(self):
        self.call("create_tool", name="peak", params={"x": "CloudID"}, inputs={"p": "$args.x"},
                  outputs={"z": "scalar"}, code="def compute(s, a):\n    return {'z': np.max(a['p'][:,2])}")
        self.assertEqual(self.call("peak", x=[[0,1,2],[4,5,7]]), {"z": 7.})
        installed = build_catalog([self.session.catalog.definitions["peak"]])
        self.assertEqual(installed.handlers["peak"](None, x=[[1,2,3]]), {"z": 3.})
        self.call("create_tool", name="twice", expression={"op": "mul", "values": [2, "$args.x"]})
        self.assertEqual(self.call("twice", x=3), 6)
        with self.assertRaises(ValueError):
            self.call("create_tool", name="bad", code="def compute(s, a):\n    return other(a)")

    def test_measure_frame_subset_and_mixed_frame_refusal(self):
        self.call("create_tool", name="positive", params=["frame"], packages=[],
                  inputs={"d": {"call_tool": "get_depth", "args": {"frame": "$args.frame"}}},
                  code="def compute(s,a):\n    m=a['d']>0\n    return {'valid':m,'n':m.sum()}",
                  outputs={"valid": "mask", "n": "scalar"})
        self.assertEqual(self.call("describe_tool", name="positive")["parameters"]["frame"], "FrameID")
        first, second = self.call("capture_multi").values()
        valid = self.call("positive", frame=first)
        self.assertEqual(valid["n"], 96)
        self.assertEqual(self.call("cloud", frame=first, mask=valid["valid"]).shape, (96, 3))
        with self.assertRaisesRegex(ValueError, "mixed_frame"):
            self.call("cloud", frame=second, mask=valid["valid"])
        with self.assertRaisesRegex(ValueError, "mixed_frame"):
            self.call("depth_stats", depth=second["depth"], mask=valid["valid"])
        self.assertEqual(sum(self.cell.backend.counts.values()), 2)

    def test_bad_output_and_hidden_actions_cannot_become_computation_tools(self):
        self.call("create_tool", name="bad_cloud", inputs={"a": "$args.x"},
                  outputs={"x": "cloud"}, code="def compute(s,a): return {'x': a['a']}")
        with self.assertRaisesRegex(ValueError, "Invalid cloud"):
            self.call("bad_cloud", x=[[1, 2]])
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.call("create_tool", name="check_quality", expression=1)
        with self.assertRaisesRegex(ValueError, "Only get_rgb"):
            self.call("create_tool", name="nested",
                      inputs={"x": {"call_tool": "enable_arm", "args": {"arm": "left"}}},
                      code="def compute(s,a): return {'value': 1}")
        self.call("create_skill", name="skipped_grip", steps=[
            {"tool": "grip", "when": {"left": "$args.test", "op": "eq", "right": False},
             "args": {"width": .03}}])
        rejected = self.call("publish_tool", name="skipped_grip",
                             cases=[{"args": {"test": True}, "expect": None}])
        self.assertEqual(rejected["gaps"], ["nonportable_dependency"])
        self.assertFalse(self.cell.backend.writes)

    def test_conditional_skipped_field_and_cycle_detection(self):
        self.call("create_skill", name="profile", steps=[
            {"tool": "cloud_stats", "args": {"cloud": "$args.pc"}, "as": "stats"},
            {"tool": "fit_plane", "args": {"cloud": "$args.pc"}, "as": "plane",
             "when": {"left": "$stats.count", "op": "ge", "right": 3}}],
            outputs={"n": "$stats.count", "rms": "$plane.rms_m"})
        self.assertEqual(self.call("profile", pc=[[1, 2, 3]]), {"n": 1, "rms": None})
        self.call("create_skill", name="nested", steps=[{"tool": "profile"}])
        with self.assertRaisesRegex(ValueError, "Recursive"):
            self.call("create_skill", name="profile", steps=[{"tool": "nested"}])
        with self.assertRaisesRegex(ValueError, "Invalid skill condition"):
            self.call("create_skill", name="bad", steps=[{"tool": "capture", "when": {"op": "gt"}}])

    def test_composite_quality_failure_stops_writes_and_output_filter(self):
        self.call("create_skill", name="check_first", steps=[
            {"tool": "measure", "args": {"selector": {"lower": [200, 0, 0]}}, "as": "m"},
            {"tool": "check_quality", "args": {"measurement": "$m", "min_pixels": 49}, "as": "qc"}],
            outputs={"depth": "$m.median_m"})
        self.call("create_skill", name="checked_motion", steps=[
            {"tool": "check_first"}, {"tool": "grip", "args": {"width": .02}}])
        task = dict(goal="Proceed only after the quality check passes", steps=[{"tool": "checked_motion"}])
        result = self.session.run_task(task)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertIn("min_pixels", result.reason)
        self.assertFalse(result.actions)
        self.assertFalse(self.cell.backend.writes)

    def test_composite_remeasures_locally_before_dispatch(self):
        self.cell.backend.devices["fixed"]["samples"] = ["missing_depth", "normal"]
        self.call("create_skill", name="read_first", steps=[
            {"tool": "measure", "args": {"camera": "fixed", "lower": [200, 0, 0]}},
            {"tool": "check_quality", "args": {"measurement": "$measure", "min_pixels": 20}},
            {"tool": "grip", "args": {"width": .02}}])
        task = dict(goal="Remeasure before adjusting the opening", steps=[{"tool": "read_first"}, {"tool": "get_gripper"}],
                    verification={"id": "near", "target": .02, "atol": .001})
        result = self.session.run(task, advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.cell.backend.counts["fixed"], 2)
        self.assertEqual(len(self.cell.backend.writes), 1)

    def test_publish_cases_reloaded_without_equipment(self):
        from harness import critic
        with tempfile.TemporaryDirectory() as directory:
            self.session.library = Path(directory)
            draft = self.call("publish_tool", definition={"name": "draft"})
            self.assertFalse(draft["published"])
            self.call("create_tool", name="double", expression={"op": "mul", "values": [2, "$args.x"]})
            self.assertFalse(self.call("publish_tool", name="double")["published"])
            failed = self.call("publish_tool", name="double", cases=[{"args": {"x": 4}, "expect": 3}])
            self.assertFalse(failed["published"])
            self.assertFalse(critic.load(directory))
            result = self.call("publish_tool", name="double", cases=[{"args": {"x": 4}, "expect": 8}])
            self.assertTrue(result["published"])
            self.assertEqual(result["tests"], 1)
            self.assertEqual(critic.load(directory)[0]["name"], "double")
            self.call("create_skill", name="quad", steps=[
                {"tool": "double", "args": {"x": "$args.x"}, "as": "a"},
                {"tool": "double", "args": {"x": "$a"}}
            ])
            self.assertTrue(self.call("publish_tool", name="quad",
                                      cases=[{"args": {"x": 4}, "expect": 16}])["published"])
            self.call("create_skill", name="attempt_grip", steps=[{"tool": "grip", "args": {"width": .02}}])
            self.assertFalse(self.call("publish_tool", name="attempt_grip",
                                       cases=[{"args": {}, "expect": 1}])["published"])
            self.assertFalse(self.cell.backend.writes)

    def test_task_deferred_references_and_checkpoint_restoration(self):
        @self.session.catalog.register("interrupt_once", context=True)
        def interrupt(ctx):
            ctx.session.log.signal(ctx.job["id"], "pause")
            return {}

        first = self.session.run_task({
            "goal": "Calculate the saved pixel value using a new skill",
            "steps": [
                {"tool": "remember", "args": {"name": "n", "value": 12}},
                {"tool": "create_tool", "args": {"name": "twice",
                    "expression": {"op": "mul", "values": [2, "$args.x"]}}},
                {"tool": "create_skill", "args": {"name": "apply_twice", "steps": [
                    {"tool": "twice", "args": {"x": "$args.input"}}
                ]}},
                {"tool": "interrupt_once"},
                {"tool": "apply_twice", "args": {"input": "$n"}}
            ],
            "verification": {"id": "equals", "target": 24}
        })
        self.assertEqual(first.status, "PAUSED")
        session = ToolSession(self.cell, journal=self.db)
        resumed = session.resume(first.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(resumed.facts["apply_twice"], 24)
