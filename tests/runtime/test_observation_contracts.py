"""Offline checks for exposure ownership and tool input contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.fact_store import FactStore, StaleReference, bind_plan
from harness.runtime.observations import frames_for


def step(key, tool, **args):
    return {"tool": tool, "as": key, "args": args}


class ObservationContracts(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        self.session = ToolSession(cell, journal=self.log, library=Path(root.name) / "library")
        self.call = self.session.call_tool

    def task(self, steps):
        return self.session.run_task(dict(goal="Inspect", steps=steps, verification={"id": "present"}))

    def test_nested_camera_pins_survive_checkpoint_and_track_only_the_requested_view(self):
        job = self.session._create(dict(goal="Inspect"))
        store = FactStore(self.session, job)
        capture = step("v", "capture_multi")
        views = self.call("capture_multi")
        store.publish("v", views, capture, "first")
        box = step("seg", "segment", frame="$v.fixed", box_xyxy=[2, 2, 9, 7], target="part")
        pinned, = bind_plan([box], job)
        self.session._checkpoint(job)
        store = FactStore(self.session, self.log.load(job["id"]))
        store.publish("v", dict(views, left_wrist=self.call("capture", camera="left_wrist")), capture, "some")
        self.assertEqual(store.prepare(pinned), pinned)
        store.publish("v", self.call("capture_multi"), capture, "all")
        with self.assertRaisesRegex(StaleReference, "box_frame_changed: v.fixed"):
            store.prepare(pinned)

    def test_multiple_cameras_preserve_pixel_and_mask_lineage_through_aliases(self):
        steps = [step("v", "capture_multi"),
                 step("both", "remember", name="both", value={"a": "$v.fixed.rgb", "b": "$v.left_wrist.rgb"}),
                 step("copy", "remember", name="copy", value={"views": "$both"}),
                 step("mask", "color_mask", image="$copy.views.a", lower=[200, 0, 0], upper=[255, 255, 255]),
                 step("cloud", "point_cloud", frame="$v.fixed", mask="$mask")]
        good = self.task(steps)
        self.assertEqual(good.status, "SUCCEEDED", good.reason)
        nodes = self.log.load(good.job_id)["fact_nodes"]
        self.assertEqual(nodes["cloud"]["frames"], [good.facts["v"]["fixed"]["frame_id"]])
        self.assertEqual(frames_for(nodes, "both.b"), [good.facts["v"]["left_wrist"]["frame_id"]])
        bad = self.task(steps[:-1] + [step("cloud", "point_cloud", frame="$v.left_wrist", mask="$mask")])
        self.assertIn("mixed_frame", bad.reason)
        self.assertNotIn("cloud", bad.facts)

    def test_world_pixel_and_stereo_rays_require_matching_observations(self):
        steps = [step("v", "capture_multi"),
                 step("m", "measure_region", frame="$v.fixed", roi=[2, 2, 7, 5])]
        same = self.task(steps + [step("p", "to_world", frame="$v.fixed", uv="$m.center_uv")])
        self.assertEqual(same.status, "SUCCEEDED", same.reason)
        for operation in [
            step("p", "to_world", frame="$v.left_wrist", uv="$m.center_uv"),
            step("p", "triangulate", left="$v.fixed", right="$v.left_wrist",
                 uv_left=[5, 4], uv_right="$m.center_uv", static_scene=True),
            step("p", "triangulate", frame_a="$v.left_wrist", frame_b="$v.fixed",
                 pixel_a="$m.center_uv", pixel_b=[5, 4], static_scene=True),
        ]:
            out = self.task(steps + [operation])
            self.assertIn("mixed_frame", out.reason)
            self.assertNotIn("p", out.facts)
        first, second = self.call("capture_multi").values()
        pixels = self.call("measure_region", frame=first, roi=[2, 2, 7, 5])["center_uv"]
        with self.assertRaisesRegex(ValueError, "mixed_frame"):
            self.call("to_world", frame=second, uv=pixels)

    def test_cannot_reuse_old_frame_after_action_for_current_geometry(self):
        out = self.task([step("v", "capture", camera="fixed"),
                         step("jaw", "set_gripper_width", arm="left", width_m=.02),
                         step("p", "to_world", frame="$v", uv=[5, 4])])
        self.assertIn("stale_frame", out.reason)
        self.assertNotIn("p", out.facts)

    def test_reprojection_uses_the_destination_camera_grid(self):
        steps = [step("v", "capture_multi"),
                 step("p", "to_world", frame="$v.fixed", uv=[5, 6]),
                 step("uv", "to_pixel", frame="$v.left_wrist", xyz="$p")]
        out = self.task(steps + [step("q", "to_world", frame="$v.left_wrist", uv="$uv", z=.4)])
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        np.testing.assert_allclose(out.facts["p"], out.facts["q"])
        bad = self.task(steps + [step("q", "to_world", frame="$v.fixed", uv="$uv", z=.4)])
        self.assertIn("mixed_frame", bad.reason)
        first, second = self.call("capture_multi").values()
        pixel = self.call("to_pixel", frame=second, xyz=out.facts["p"])
        with self.assertRaisesRegex(ValueError, "mixed_frame"):
            self.call("to_world", frame=first, uv=pixel, z=.4)

    def test_invalid_current_view_does_not_silently_trigger_a_move(self):
        current = self.call("measure", camera="fixed")
        args = dict(current=current, T_base_camera=np.eye(4).tolist())
        mismatch = self.call("acquire_view", camera="left_wrist", **args)
        self.assertIn("stale_frame", mismatch["gaps"])
        self.call("set_gripper_width", arm="left", width_m=.02)
        stale = self.call("acquire_view", camera="fixed", **args)
        self.assertIn("stale_frame", stale["gaps"])
        self.assertEqual(len(self.session.cell.backend.writes), 1)

    def test_in_place_and_derived_values_keep_observation_age_after_a_write(self):
        out = self.task([step("before", "get_gripper_feedback", arm="left"),
                         step("jaw", "set_gripper_width", arm="left", width_m=.02),
                         step("before", "remember", name="before", value="$before.width_m"),
                         step("delta", "estimate_clearance", outer_m="$before", inner_m=.01),
                         step("new", "remember", name="new", value="$delta.radial_m")])
        nodes = self.log.load(out.job_id)["fact_nodes"]
        self.assertEqual(nodes["before"]["deps"], {})
        for key in ("before", "delta", "new"):
            self.assertTrue(nodes[key]["observation_derived"])
            self.assertTrue(nodes[key]["stale_input"])
        self.assertIn("stale_final_observation", out.reason)

    def test_nested_remember_cannot_replace_an_existing_observation(self):
        self.session.create_skill(name="copy_example", effect="copy_example", steps=[
            step("copy", "remember", name="feedback", value={"width_m": 99.})], outputs="$copy")
        out = self.task([step("feedback", "get_gripper_feedback", arm="left"),
                         step("example", "copy_example")])
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        job = self.log.load(out.job_id)
        self.assertEqual(job["facts"]["example"], {"width_m": 99.})
        self.assertNotEqual(job["facts"]["feedback"]["width_m"], 99.)
        self.assertEqual(job["observation_sources"]["feedback"]["tool"], "get_gripper_feedback")
        self.assertNotIn("feedback", self.session.memory)
        self.assertNotIn("example", job["observation_sources"])

    def test_implicit_refresh_cannot_repeat_nested_file_or_image_operations(self):
        save = Mock(return_value={"path": "test.png"})
        queue = Mock(return_value={"id": "queued"})
        self.session.create_skill(name="save_copy", effect="export",
                                  steps=[step("saved", "save_artifact", ref="$args.rgb")])
        self.session.create_skill(name="show_copy", effect="show",
                                  steps=[step("image", "inspect_image", image="$args.rgb")])
        with patch.dict(self.session.catalog.handlers, save_artifact=save, inspect_image=queue):
            out = self.task([step("v", "capture"), step("saved", "save_copy", rgb="$v.rgb"),
                             step("shown", "show_copy", rgb="$v.rgb"), step("v", "capture"),
                             step("copy", "remember", name="copy", value="$shown.id")])
        self.assertIn("explicit_step_required", out.reason)
        self.assertNotIn("shown", out.facts)
        self.assertEqual(self.log.load(out.job_id)["fact_nodes"]["saved"]["status"], "frozen")
        save.assert_called_once()
        queue.assert_called_once()

    def test_partial_camera_failure_is_not_published_or_used_by_the_next_step(self):
        def read(_, camera=None, **kw):
            if camera == "fixed":
                return dict(camera=camera, frame_id="f")
            return dict(camera=camera, gaps=["arm_not_still"])

        with patch.dict(self.session.catalog.handlers, capture=read):
            for opname in ("capture_multi", "capture_after_move"):
                out = self.task([step("v", opname, cameras=["fixed", "left_wrist"]),
                                 step("jaw", "set_gripper_width", arm="left", width_m=.02)])
                self.assertIn("arm_not_still", out.reason)
                self.assertFalse(out.actions)
                self.assertNotIn("v", out.facts)
                origin = self.log.load(out.job_id)["failure"]["origin"]
                self.assertEqual((origin["tool"], origin["camera"]), ("capture", "left_wrist"))
            failed = self.call("capture_after_move", camera="left_wrist",
                               receipt={"action_id": "a", "state": "COMPLETED"})
            self.assertEqual(failed["gaps"], ["arm_not_still"])

    def test_all_mask_consumers_reject_dicts_stacks_and_nonbinary_images(self):
        frame = self.call("capture")
        mask = frame["depth"] > 0
        for tool, args in (("point_cloud", {"frame": frame}), ("cloud", {"frame": frame}),
                           ("depth_stats", {"depth": frame["depth"]}), ("mask_stats", {}),
                           ("render_overlay", {"image": frame["rgb"]})):
            for invalid in (True, {"masks": [mask]}, [mask], mask * .2, np.where(mask, 255, 1)):
                with self.subTest(tool=tool), self.assertRaisesRegex(ValueError, "mask"):
                    self.call(tool, mask=invalid, **args)
            if tool != "mask_stats":
                with self.assertRaisesRegex(ValueError, "mask"):
                    self.call(tool, mask=mask[:1], **args)
        for binary in (mask, mask.astype(np.uint8), mask.astype(np.uint8) * 255):
            self.assertEqual(len(self.call("point_cloud", frame=frame, mask=binary)), int(mask.sum()))

    def test_grip_uses_the_same_effect_and_refuses_disagreeing_widths(self):
        self.assertEqual(self.session.resolve("grip")["effect"], self.session.resolve("set_gripper_width")["effect"])
        result = self.call("search_tools", category="control", equivalent_to="set_gripper_width")
        self.assertIn("grip", {row["name"] for row in result["matches"]})
        self.assertFalse(self.call("search_tools", category="capture", query="gripper")["matches"])
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.call("grip", width=.02, width_m=.03, arm="left")
        self.assertFalse(self.session.cell.backend.writes)
        self.call("grip", width_m=.025, arm="left")
        self.assertEqual(self.call("get_gripper", arm="left"), .025)
