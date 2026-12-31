"""Check the public main tool names in the actual registry for all six inventories."""
import unittest
import numpy as np

from harness import Journal, ToolSession, Workcell, build_catalog, read_cell
from harness.runtime.cell import Inventory

MAIN = set("""
capture capture_multi get_camera get_rgb get_depth to_world to_pixel triangulate cloud transform_points
segment depth locate render_overlay inspect_image color_mask mask_stats depth_stats crop_cloud merge_clouds
filter_cloud cloud_stats cross_section height_profile fit_plane fit_line estimate_obb fit_circle
estimate_alignment estimate_clearance get_robot_state get_joints get_tcp get_gripper get_workcell
get_transform preview_motion evaluate_view compare_views capture_after_move measure_assembly check_ram_edges
move_j move_l move_relative rotate_relative grip adjust_view look_at stop_motion artifact_source
create_skill create_tool describe_tool publish_tool remember save_artifact search_tools
""".split())
RECIPES = {"measure","inspect","preview","reframe_sim","probe_sim"}


class MainCatalog(unittest.TestCase):
    def test_names_and_handlers_all_workcells(self):
        catalog = build_catalog()
        expected = MAIN | RECIPES
        self.assertEqual(len(MAIN),58)
        for platform in ("sim","replay","mujoco","mujoco_dual","piper_left","piper"):
            inv = Inventory(*read_cell(platform))
            for name in expected:
                self.assertTrue(callable(catalog.handlers[name]))
                self.assertEqual(catalog.resolve(name, inv)["name"], name)

    def test_legacy_camera_keywords_and_units(self):
        db = Journal(":memory:")
        self.addCleanup(db.close)
        with Workcell(*read_cell("sim")) as cell:
            call = ToolSession(cell, journal=db).call_tool
            left, right = call("capture_after_move", cameras=["fixed","left_wrist"]).values()
            right["T_world_camera"][0,3] = .1
            rgb = call("get_rgb", frame=left)
            self.assertEqual(call("get_camera",frame=left)["shape"],list(rgb.shape[:2]))
            result = call("triangulate",left=left,right=right,uv_left=[12,6],uv_right=[7,6],static_scene=True)
            np.testing.assert_allclose(result["xyz"],[0,0,.4],atol=1e-12)
            self.assertLess(result["error_px"],1e-10)
            self.assertFalse(cell.backend.writes)

    def test_inventory_and_calibration_do_not_open_hardware(self):
        db = Journal(":memory:")
        self.addCleanup(db.close)
        for operator, observer in [("left", "rear"), ("rear", "left")]:
            config, cal = read_cell("piper")
            config["aliases"].update(operator=operator, observer=observer)
            with self.subTest(operator=operator), Workcell(config, cal) as cell:
                call = ToolSession(cell, journal=db).call_tool
                names = call("get_workcell")
                self.assertEqual(names["arms"], ["left", "rear"])
                self.assertEqual(names["aliases"]["observer"], observer)
                self.assertEqual(names["mounts"][observer + "_wrist"], observer)
                expected = np.array(cal["transforms_m"]["T_left_base_fixed"])
                if operator == "rear":
                    expected = np.linalg.solve(cal["transforms_m"]["T_left_base_rear_base"], expected)
                np.testing.assert_allclose(call("get_transform", source="fixed", target="operator_base"),
                                           expected, atol=1e-12)
                self.assertFalse(cell.backend._open)
