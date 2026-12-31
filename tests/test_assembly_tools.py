from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose

from harness import Journal, ToolSession, Workcell, read_cell
from harness import assembly_tools as assembly
from harness import learned_vision, vision
from harness.adapters.synthetic import sample


def views_for(samples, group="pair"):
    """Render labelled surface samples into two displaced overhead RGB-D cameras."""
    result = {}
    for name, shift in (("fixed", -.01), ("rear_wrist", .012)):
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = [.3 + shift, 0., .5]
        rgb = np.full((300, 420, 3), [122, 129, 138], dtype=np.uint8)
        depth = np.full(rgb.shape[:2], .5)
        for x, y, z, color in samples:
            d = .5 - z
            u = round(210 + 900 * (x - pose[0, 3]) / d)
            v = round(150 - 900 * y / d)
            rgb[v, u] = color
            depth[v, u] = d
        result[name] = dict(camera=name, frame_id=name + "_1", rgb=rgb, depth=depth,
                            K=[[900, 0, 210], [0, 900, 150], [0, 0, 1]],
                            T_world_camera=pose, sync_id=group)
    return result


GREEN = [20, 165, 80]


class AssemblyTests(TestCase):
    def setUp(self):
        journal = Journal(":memory:")
        self.addCleanup(journal.close)
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.session = ToolSession(cell, journal=journal, library=Path(temporary.name) / "library")
        self.call = self.session.call_tool

    def test_peg_and_lpeg_use_reference_coordinates(self):
        for part in ("peg", "lpeg"):
            with self.subTest(part=part):
                pts = [(.27 + i*.008, -.048 + j*.006, .044, [226, 142, 21])
                       for i in (-1, 1) for j in (-1, 1) if part != "lpeg" or i + j != 2]
                pts.extend((.329 + i*.02, .041 + j*.018, .022, [49, 85, 154])
                           for i in (-1, 1) for j in (-1, 1))
                views = views_for(pts)
                if part == "lpeg":
                    for frame in views.values():
                        frame["operator_T_camera"] = frame.pop("T_world_camera")
                result = self.call("measure_assembly", part=part, views=views)
                self.assertEqual(result["gaps"], [])
                self.assertEqual(result["frame"], "world" if part == "peg" else "operator_base")
                assert_allclose(result["pick_xy"], [.27, -.048], atol=.0003)
                assert_allclose(result["fixture_xy"], [.329, .041], atol=.0003)

    def test_ram_two_surfaces_and_partial_views(self):
        pts = [(.294 + i*.066, -.041, .031, GREEN) for i in (-1, 1)]
        pts.extend((.31 + i*.082, .038 + j*.03, .002, GREEN)
                   for i in (-1, 1) for j in (-1, 1))
        views = views_for(pts)
        views["fixed"]["depth"][:, 210:] = 0.
        views["rear_wrist"]["depth"][:, :210] = 0.
        result = self.call("measure_assembly", part="ram", views=views)
        self.assertEqual(result["gaps"], [])
        assert_allclose(result["pick_xy"], [.294, -.041], atol=.0003)
        assert_allclose(result["fixture_xy"], [.31, .038], atol=.0003)
        self.assertEqual(len(result["per_view_m"]), 2)

    def test_ram_needs_no_nominal_heights_or_colours(self):
        # Both surfaces are above the teaching fixture, with arbitrary appearance.
        views = views_for([(.27, -.04, .087, [0, 0, 0]), (.32, .03, .049, [240, 220, 1])])
        for frame in views.values():
            frame.pop("rgb")
        result = self.call("measure_assembly", part="ram", views=views)
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["selection"], "height_candidates")
        self.assertIn("board_height_m", result["geometry"]["unknown"])
        self.assertAlmostEqual(result["geometry"]["observed"]["pick_median_z_m"], .087)
        self.assertAlmostEqual(result["geometry"]["observed"]["fixture_median_z_m"], .049)

    def test_ram_reference_heights_are_only_hints(self):
        views = views_for([(.27, -.04, .012, GREEN), (.32, .03, .054, GREEN)])
        result = self.call("measure_assembly", part="ram", views=views,
                           geometry={"ram_height_m": .011, "board_height_m": .055, "source": "model"})
        self.assertEqual(result["geometry"]["source"], "model")
        self.assertAlmostEqual(result["geometry"]["observed"]["pick_median_z_m"], .012)
        self.assertAlmostEqual(result["geometry"]["observed"]["fixture_median_z_m"], .054)
        self.assertIn("slot_width_m", result["geometry"]["unknown"])
        self.assertEqual(result["gaps"], [])

    def test_ram_edges_without_dimensions_or_fixture_centre(self):
        # A shorter visible span than the former centre exclusion, on a raised table.
        views = views_for([(.287, 0., .077, [10, 10, 10]), (.313, 0., .081, [0, 0, 2])])
        masks = {name: f["depth"] < .5 for name, f in views.items()}
        result = self.call("check_ram_edges", views=views, masks=masks)
        self.assertEqual(result["status"], "measured_only")
        self.assertEqual(result["center_source"], "visible_extent")
        self.assertEqual(result["geometry"]["hints"], {})
        self.assertIn("ram_length_m", result["geometry"]["unknown"])
        self.assertAlmostEqual(result["geometry"]["observed"]["visible_span_x_m"], .026, delta=.001)
        self.assertAlmostEqual(result["difference_mm"], 4.)
        self.assertEqual(result["gaps"], [])
        # A supplied longer length indicates that the visible span misses both ends.
        clipped = self.call("check_ram_edges", views=views, masks=masks,
                            geometry={"ram_length_m": .12, "slot_width_m": None, "source": "model"})
        self.assertEqual(clipped["status"], "insufficient_views")
        self.assertIsNone(clipped["difference_mm"])

    def test_no_measurements_are_synthesized_from_hints(self):
        views = views_for([])
        hints = {"ram_height_m": .015, "board_height_m": .001, "ram_length_m": .06,
                 "slot_width_m": .004, "source": "model"}
        levels = self.call("check_ram_edges", views=views, geometry=hints)
        self.assertIsNone(levels["difference_mm"])
        self.assertIsNone(levels["left_m"])
        self.assertTrue(levels["gaps"])
        result = self.call("measure_assembly", part="ram", views=views, geometry=hints)
        self.assertIsNone(result["pick_xy"])
        self.assertIn("missing_pick", result["gaps"])
        self.assertEqual(result["geometry"]["observed"], {})

    def test_task_can_observe_and_continue_without_geometry(self):
        frames = views_for([(.26, 0., .045, GREEN), (.34, 0., .047, GREEN)])
        # Reuse the current sim devices. No task geometry, model or hardware.
        frames["left_wrist"] = dict(frames.pop("rear_wrist"), camera="left_wrist")
        self.session.cell.backend.call = lambda device, operation, **kwargs: frames[device]
        result = self.session.run_task(dict(goal="Remeasure the height difference between the two ends.", steps=[
            {"tool": "capture_multi", "as": "views"},
            {"tool": "check_ram_edges", "args": {"views": "$views"}, "as": "edges"},
            {"tool": "remember", "args": {"name": "observed", "value": "$edges.difference_mm"}}],
            verification={"id": "near", "value": "$observed", "target": 2., "atol": 1e-4}))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertFalse(result.actions)

    def test_task_selects_segment_instances_without_geometry(self):
        frames = views_for([(.25, 0., .060, GREEN), (.35, 0., .062, GREEN),
                            (.25, .02, .020, [1, 3, 17]), (.35, .02, .020, [1, 3, 17])])
        frames["left_wrist"] = dict(frames.pop("rear_wrist"), camera="left_wrist")
        self.session.cell.backend.call = lambda device, operation, **kwargs: frames[device]

        def segmenter(frame, target, threshold):
            return [frame["rgb"][:, :, 0] == (20 if target == "ram" else 1)], [.9]

        learned_vision.register(self.session.catalog, segmenter=segmenter)
        steps = [{"tool": "capture_multi", "as": "views"}]
        for camera in frames:
            for role in ("ram", "fixture"):
                steps.append({"tool": "segment", "as": f"{camera}_{role}",
                              "args": {"frame": f"$views.{camera}", "target": role}})
        masks = {k: {"pick": f"${k}_ram.masks.0", "fixture": f"${k}_fixture.masks.0"} for k in frames}
        steps.append({"tool": "measure_assembly", "as": "xy",
                      "args": {"views": "$views", "part": "ram", "masks": masks}})
        steps.append({"tool": "check_ram_edges", "as": "edges",
                      "args": {"views": "$views", "masks": {k: v["pick"] for k, v in masks.items()}}})
        rule = {"id": "near", "value": "$edges.difference_mm", "target": 2., "atol": 1e-4}
        result = self.session.run_task(dict(goal="Measure the height difference between the two ends.", steps=steps, verification=rule))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertFalse(result.actions)

    def test_assembly_rejects_segment_dicts_broadcast_and_nonbinary_masks(self):
        views = views_for([(.25, 0., .060, GREEN), (.35, 0., .062, GREEN)])
        mask = views["fixed"]["depth"] < .5
        raw = {"frame_id": "fixed_1", "masks": [mask], "scores": [.9]}
        bad = (raw, [mask], True, mask[0:1], mask.astype(float) * .3,
               np.where(mask, 255, 1), np.where(mask, 1., np.nan))
        for index, invalid in enumerate(bad):
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "mask"):
                    self.call("check_ram_edges", views=views, masks={"fixed": invalid})
                for role in ("pick", "fixture", "board"):
                    with self.assertRaisesRegex(ValueError, "mask"):
                        self.call("measure_assembly", views=views, part="ram", masks={"fixed": {role: invalid}})
        for invalid in (raw, {"fixed": raw}):
            with self.assertRaisesRegex(ValueError, "mask"):
                self.call("measure_assembly", views=views, part="ram", masks=invalid)

    def test_assembly_accepts_binary_uint8_masks(self):
        views = views_for([(.25, 0., .060, GREEN), (.35, 0., .062, GREEN)])
        for value in (1, 255):
            masks = {k: (f["depth"] < .5).astype(np.uint8) * value for k, f in views.items()}
            result = self.call("check_ram_edges", views=views, masks=masks)
            self.assertAlmostEqual(result["difference_mm"], 2.)

    def test_explicit_instance_masks_and_per_frame_extrinsics(self):
        views = views_for([(.27, -.04, .021, [1, 1, 1]), (.32, .03, .018, [3, 3, 3])])
        poses = {name: view.pop("T_world_camera") for name, view in views.items()}
        masks = {name: {"pick": frame["rgb"][:, :, 0] == 1,
                        "fixture": frame["rgb"][:, :, 0] == 3} for name, frame in views.items()}
        result = self.call("measure_assembly", part="ram", views=views, masks=masks,
                           reference="left_base", T_reference_camera=poses)
        self.assertEqual(result["frame"], "left_base")
        assert_allclose(result["pick_xy"], [.27, -.04], atol=.0003)
        assert_allclose(result["fixture_xy"], [.32, .03], atol=.0003)
        del masks["rear_wrist"]
        partial = self.call("measure_assembly", part="ram", views=views, masks=masks,
                            reference="left_base", T_reference_camera=poses)
        self.assertIsNone(partial["fixture_xy"])
        self.assertIn("insufficient_views", partial["gaps"])

    def test_end_heights_are_measurements_only(self):
        samples = [(.25, 0., .031, GREEN), (.35, 0., .033, GREEN),
                   (.3, 0., .091, GREEN), (.35, .03, .089, GREEN)]
        views = views_for(samples)
        args = dict(views=views, fixture_xy=[.3, 0])
        result = self.call("check_ram_edges", **args)
        self.assertEqual(result["status"], "measured_only")
        self.assertAlmostEqual(result["left_m"], .031)
        self.assertAlmostEqual(result["right_m"], .033)
        self.assertAlmostEqual(result["difference_mm"], 2)
        self.assertEqual(set(result["per_view_m"]), set(views))
        views["fixed"]["depth"][:, :210] = 0.
        partial = self.call("check_ram_edges", **args)
        self.assertEqual(partial["status"], "insufficient_views")
        self.assertIsNone(partial["difference_mm"])
        self.assertEqual(list(partial["per_view_m"]), ["rear_wrist"])

    def test_unknown_synchronization_and_duplicate_cameras(self):
        views = views_for([(.25, 0., .031, GREEN), (.35, 0., .033, GREEN)], None)
        dynamic = assembly.check_ram_edges(views, [.3, 0])
        self.assertIn("unknown_temporal_correspondence", dynamic["gaps"])
        self.assertIsNone(dynamic["difference_mm"])
        self.assertEqual(dynamic["geometry"]["observed"], {})
        dynamic = assembly.measure_assembly(views, part="ram")
        self.assertIn("unknown_temporal_correspondence", dynamic["gaps"])
        self.assertEqual(dynamic["geometry"]["observed"], {})
        self.assertIsNone(dynamic["pick_xy"])
        static = assembly.check_ram_edges(views, [.3, 0], static_scene=True)
        self.assertAlmostEqual(static["difference_mm"], 2)
        self.assertFalse(static["synchronized"])
        duplicate = {"left": views["fixed"], "right": views["fixed"]}
        repeated = assembly.check_ram_edges(duplicate, [.3, 0], static_scene=True)
        self.assertIn("insufficient_views", repeated["gaps"])
        self.assertEqual(repeated["excluded"], {"right": "duplicate_view"})

    def test_original_single_frame_methods_unchanged(self):
        frame = sample("normal")
        red, blue = {"lower": [200, 0, 0]}, {"lower": [0, 0, 210]}
        self.assertEqual(self.call("measure_assembly", frame=frame, part=red, target=blue),
                         vision.measure_assembly(frame, red, blue))
        self.assertEqual(self.call("check_ram_edges", frame=frame, first=red,
                                   second=blue, reference="world"),
                         vision.measure_end_levels(frame, red, blue, "world"))

    def test_assembly_rejects_mixed_masks_and_known_pre_action_frames(self):
        views = self.call("capture_multi")
        mask = self.call("color_mask", image=views["fixed"]["rgb"],
                         lower=[200, 0, 0], upper=[255, 255, 255])
        with self.assertRaisesRegex(ValueError, "mixed_frame"):
            self.call("check_ram_edges", views=views, fixture_xy=[0., 0.],
                      masks={"left_wrist": mask}, static_scene=True)
        self.call("grip", width=.02)
        with self.assertRaisesRegex(ValueError, "stale_frame"):
            self.call("measure_assembly", views=views, part="peg", static_scene=True)
