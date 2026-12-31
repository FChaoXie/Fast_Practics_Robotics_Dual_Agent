"""Offline effect routing and geometry with no task-specific acceptance rule."""
from unittest import TestCase

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.motion.kinematics import robot_fk
from tests.registry.test_assembly_tools import GREEN, views_for
from tests.motion.test_contact_effects import ControllerDouble


class PortableEffects(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.sim = Workcell(*read_cell("sim"))
        self.addCleanup(self.sim.backend.close)
        self.s = ToolSession(self.sim, journal=self.log)

    def test_preference_cannot_promote_read_to_write_or_discard_observation(self):
        for name, op in (("unsafe_choice", "move_l"), ("non_observation", "get_joints")):
            self.s.create_skill(name=name, effect="region_depth_statistics", steps=[{"tool": op}])
        for kwargs in ({"effect": "region_depth_statistics"}, {"equivalent_to": "measure"}):
            result = self.s.call_tool("search_tools", **kwargs)
            self.assertEqual([s["name"] for s in result["matches"]], ["measure", "measure_color_region_v1"])
        task = dict(goal="Measure.", required_effects=["region_depth_statistics"],
                    advice={"prefer": ["unsafe_choice", "non_observation", "measure_color_region_v1"]},
                    inputs={"region_depth_statistics": {"selector": {"lower": [160, 0, 0]}}},
                    verification={"id": "measured"})
        result = self.s.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.log.load(result.job_id)["steps"][0]["tool"], "measure_color_region_v1")
        self.assertFalse(self.sim.backend.writes)

    def test_no_physical_binding_from_virtual_or_user_claims(self):
        with Workcell(*read_cell("piper")) as cell:
            s = ToolSession(cell, journal=self.log)
            s.create_skill(name="pretend_probe", effect="contact_probe", steps=[{"tool": "move_l"}])
            s.create_skill(name="pretend_twin", effect="preview_contacts", steps=[{"tool": "preview_motion"}])
            s.create_skill(name="pretend_legacy", effect="probe_sim", steps=[{"tool": "move_l"}])
            self.assertFalse(s.call_tool("search_tools", effect="probe_sim")["matches"])
            result = s.call_tool("search_tools", equivalent_to="probe_sim")
            self.assertEqual(result["effect"], "contact_probe")
            self.assertEqual(result["matches"], [])
            self.assertIn("guarded_contact", result["unbound"]["probe_contact"])
            self.assertIn("contact_provider", result["unbound"]["pretend_probe"])
            preview = s.call_tool("search_tools", effect="preview_contacts")
            self.assertFalse(preview["matches"])
            self.assertIn("contact_preview", preview["unbound"]["pretend_twin"])
            self.assertFalse(cell.backend._open)

    def test_same_task_uses_provider_specific_inputs_without_replaying_simulation_on_hardware(self):
        config, calibration = read_cell("piper_left")
        config["feedback_monitor"].update(poll_s=.001, timeout_s=.15)
        config["devices"][0].update(guarded_contact={"sensor_id": "test", "speed_percent": 1})
        driver = ControllerDouble()
        with Workcell(config, calibration, backend=driver) as cell:
            double = ToolSession(cell, journal=self.log)
            result = double.call_tool("search_tools", equivalent_to="probe_sim")
            self.assertEqual([s["name"] for s in result["matches"]], ["probe_contact"])
            self.assertIn("T_base_probe", result["matches"][0]["signature"])
            self.assertFalse(double.call_tool("search_tools", effect="probe_sim")["matches"])
            self.assertFalse(driver.commands)

            @self.s.catalog.register("virtual_sample")
            def sample(arm):
                return {"contact": len(self.sim.backend.writes) == 1}

            retreat = robot_fk(cell, "left", driver.joints)["T_base_tcp"]
            q = list(driver.joints)
            q[0] += .01
            goal = robot_fk(cell, "left", q)["T_base_tcp"]
            task = dict(goal="Probe and confirm release.", required_effects=["contact_probe"],
                        inputs={"contact_probe": dict(arm="left", T_base_probe=goal, T_base_retreat=retreat)},
                        provider_inputs={"probe_sim": {"contact": "virtual_sample"},
                                         "probe_contact": {"min_normal_n": .1}},
                        verification={"id": "equals", "value": "$step1.release_observed", "target": True})
            for session, tool in ((self.s, "probe_sim"), (double, "probe_contact")):
                result = session.run_task(task)
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                step = self.log.load(result.job_id)["steps"][0]
                self.assertEqual(step["tool"], tool)
                self.assertEqual("contact" in step["args"], tool == "probe_sim")
                self.assertEqual("min_normal_n" in step["args"], tool == "probe_contact")
                self.assertEqual(result.facts["step1"]["virtual"], tool == "probe_sim")
                self.assertEqual(len(result.actions), 2)
            self.assertEqual(len(driver.commands), 2)

    def test_probe_binding_requires_the_same_station_capabilities_as_dispatch(self):
        for section, field in (("motion_checks", "enabled"), ("feedback_monitor", "enabled"),
                               ("feedback_monitor", "max_age_s")):
            config, calibration = read_cell("piper_left")
            config["devices"][0].update(guarded_contact={"sensor_id": "test", "speed_percent": 1})
            del config[section][field]
            with Workcell(config, calibration, backend=ControllerDouble()) as cell:
                session = ToolSession(cell, journal=self.log)
                self.assertFalse(session.resolve("probe_contact")["bound"])
                self.assertTrue(session.resolve("get_joints")["bound"])
                self.assertFalse(cell.backend.commands)
                self.assertFalse(cell.backend.samples)


class GenericMeasurements(TestCase):
    def setUp(self):
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        db = Journal(":memory:")
        self.addCleanup(db.close)
        self.s = ToolSession(cell, journal=db)

    def test_depth_only_surfaces_without_name_dimensions_or_palette(self):
        views = views_for([(.26, 0., .047, GREEN), (.31, .02, .011, GREEN)])
        for f in views.values():
            del f["rgb"]
        for part in (None, "unknown_fixture", "peg", "lpeg"):
            reading = self.s.call_tool("measure_assembly", views=views, part=part)
            self.assertEqual(reading["gaps"], [])
            self.assertEqual(reading["geometry"]["hints"], {})
            self.assertIn("length_m", reading["geometry"]["unknown"])
            self.assertEqual(reading["selection"], "height_candidates")
            np.testing.assert_allclose(reading["pick_xyz_m"], [.26, 0., .047], atol=.0003)
            np.testing.assert_allclose(reading["delta_m"], [.05, .02, -.036], atol=.0005)
        hints = dict(pick_height_m=.01, source="model")
        low = self.s.call_tool("measure_assembly", views=views, geometry=hints)
        self.assertEqual(low["geometry"]["source"], "model")
        self.assertAlmostEqual(low["pick_xyz_m"][2], .011)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.s.call_tool("measure_assembly", views=views, geometry=dict(hints, ram_height_m=.03))

    def test_labels_take_priority_and_unpaired_data_cannot_generate_a_position(self):
        views = views_for([(.25, 0., .021, GREEN), (.34, .01, .021, GREEN)])
        self.assertIsNone(self.s.call_tool("measure_assembly", views=views)["delta_m"])
        masks = {}
        for camera, image in views.items():
            foreground = image["depth"] < .5
            left = np.arange(foreground.shape[1]) < 210
            masks[camera] = {"pick": foreground & left, "fixture": foreground & ~left}
        labeled = self.s.call_tool("measure_assembly", views=views, masks=masks)
        self.assertEqual(labeled["selection"], "instance_masks")
        np.testing.assert_allclose(labeled["delta_m"], [.09, .01, 0], atol=.0005)
        views["fixed"]["sync_id"] = None
        unpaired = self.s.call_tool("measure_assembly", views=views, masks=masks, part="peg")
        self.assertIsNone(unpaired["delta_m"])
        self.assertIn("unknown_temporal_correspondence", unpaired["gaps"])

    def test_generic_axis_measures_visible_ends_only(self):
        views = views_for([(.3, -.04, .031, GREEN), (.3, .04, .037, GREEN)])
        masks = {name: f["depth"] < .5 for name, f in views.items()}
        for name in ("measure_end_levels", "check_ram_edges"):
            report = self.s.call_tool(name, views=views, masks=masks, axis_xy=[0., -2.])
            self.assertEqual(report["status"], "measured_only")
            self.assertAlmostEqual(report["delta_m"], -.006)
            self.assertAlmostEqual(report["difference_mm"], 6.)
            self.assertNotIn("verified", report)
            self.assertEqual(report["axis_xy"], [0., -1.])
        with self.assertRaisesRegex(ValueError, "axis_xy"):
            self.s.call_tool("measure_end_levels", views=views, axis_xy=[0, 0])
        long_part = dict(length_m=.3, width_m=.02, source="model")
        missing = self.s.call_tool("measure_end_levels", views=views, masks=masks,
                                   axis_xy=[0., 1.], fixture_xy=[.3, 0.], geometry=long_part)
        self.assertIsNone(missing["delta_m"])
        self.assertTrue(missing["gaps"])

    def test_measure_end_levels_effect_accepts_multiview_frame_references(self):
        frames = views_for([(.27, 0., .041, GREEN), (.33, 0., .046, GREEN)])
        frames["left_wrist"] = dict(frames.pop("rear_wrist"), camera="left_wrist")
        self.s.cell.backend.call = lambda device, operation, **kwargs: frames[device]
        task = dict(goal="Measure the height difference between the two ends.", required_effects=["capture_multi", "measure_end_levels"],
                    inputs={"measure_end_levels": {"views": "$step1"}},
                    verification={"id": "near", "value": "$step2.difference_mm", "target": 5., "atol": .001})
        result = self.s.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertFalse(result.actions)
        frames["fixed"]["stale"] = True
        with self.assertRaisesRegex(ValueError, "stale_frame"):
            self.s.call_tool("measure_end_levels", views=frames)
