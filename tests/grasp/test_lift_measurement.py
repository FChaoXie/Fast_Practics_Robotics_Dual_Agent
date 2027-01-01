"""Offline camera, feature, receipt and multi-frame revalidation integration."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from examples.pick_place_offline import Bench
from harness import Journal, ToolSession, Workcell, read_cell
from harness.monitoring.dashboard import _summary
from harness.runtime.execution import Invocation
from harness.runtime.journal import encode
from harness.grasp.lift_measurement import displacement
from harness.planner.planning import ModelPlanner


class PatternBench(Bench):
    """Device counts and textured RGB-D exposures without camera drivers."""

    def __init__(self):
        super().__init__()
        self.tcp[2, 3] = .4
        self.texture = np.random.default_rng(456).integers(15, 221, (32, 128, 3), dtype=np.uint8)
        self.dx, self.trim, self.dz = [0], [0], [0.]
        self.lost = self.duplicate = None

    def call(self, device, operation, **args):
        result = super().call(device, operation, **args)
        if operation == "capture":
            i = self.frames - 4  # Two close exposures and one pre-lift exposure.
            left = 32 + (self.dx[i % len(self.dx)] if i >= 0 else 0)
            trim = self.trim[i % len(self.trim)] if i >= 0 else 0
            depth = self.point[2] + (self.dz[i % len(self.dz)] if i >= 0 else 0.)
            region = np.s_[19:51, left:left+128]
            result["rgb"].fill(0)
            result["depth"].fill(0)
            result["rgb"][region] = self.texture
            result["rgb"][19:51, left:left+trim] = 0
            result["depth"][region] = depth
            result["depth_device_frame_id"] = self.frames - int(self.duplicate == self.frames)
            result["K"] = [[500, 0, 95.5], [0, 500, 34.5], [0, 0, 1.]]
        elif operation == "get_gripper_feedback" and self.frames == self.lost:
            result.update(width_m=0., effort_nm=0.)
        return result


class LiftMeasurementTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(Path(tmp.name) / "log.sqlite3")
        self.addCleanup(self.log.close)
        self.bench = PatternBench()
        self.cell = Workcell(*read_cell("sim"), backend=self.bench)
        self.target = dict(lower=[10, 10, 10], upper=[255, 255, 255])

    def session(self):
        return ToolSession(self.cell, journal=self.log, library=self.library)

    def trial(self, **settings):
        args = dict(arm="left", camera="fixed", target=self.target, tolerance_m=.014)
        task = dict(goal="Lift the selected part", budget=dict(calls=240), steps=[
            dict(tool="probe_grasp", args=args),
            dict(tool="probe_lift", args=dict(args, lift_m=.012, co_motion_tolerance_m=.003,
                                               rise_tolerance_m=.003))],
            feedback_monitor=settings, verification=dict(id="grasp", arm="left", target=self.target))
        self.result = self.session().run_task(task)
        self.job_id = self.result.job_id
        self.assertEqual([op for op, _ in self.bench.writes], ["set_gripper_width", "move_l"])
        return next(e["output"] for e in self.log.events(self.job_id) if e.get("name") == "probe_lift")

    def reply(self, text, advisor=None):
        self.assertTrue(self.log.advise(self.job_id, self.result.version, self.result.question_id, text))
        self.result = self.session().follow(self.job_id, advisor=advisor, wait=False)
        self.assertEqual(len(self.bench.writes), 2)
        return self.result

    def test_xyz_reports_horizontal_norm_and_signed_vertical(self):
        before = dict(T_base_tcp=np.eye(4), point_base_m=[0., 0., .4])
        after = dict(before, point_base_m=[.003, -.004, .398])
        check = displacement(before, after, .004)
        self.assertAlmostEqual(check["lateral_error_m"], .005)
        self.assertAlmostEqual(check["vertical_error_m"], .002)
        self.assertAlmostEqual(check["vertical_residual_m"], -.002)
        self.assertAlmostEqual(check["error_m"], np.sqrt(29) / 1000)

    def test_mask_crop_does_not_move_texture_and_scatter_is_measured(self):
        self.bench.trim = [12, 16, 10]
        self.bench.dz = [-.0005, 0., .0005]
        result = self.trial()
        self.assertTrue(result.get("held"), self.result.reason)
        m = result["measurement"]
        self.assertEqual(m["follow_check"]["method"], "features")
        self.assertGreater(m["follow_check"]["centroid_error_m"], .003)
        self.assertLess(m["follow_check"]["error_m"], .003)
        stats = m["repeatability"]
        self.assertEqual(stats["samples"], 3)
        self.assertEqual(stats["method"], "features")
        self.assertAlmostEqual(stats["vertical_std_m"], .0005)
        self.assertLess(stats["lateral_std_m"], stats["raw_center"]["lateral_std_m"])
        self.assertNotIn("tracking_features", encode(result))
        self.assertIn("tracking_features", self.log.load(self.job_id)["manipulation"]["v1/1"]["before_lift"])

    def test_sam_selection_and_rgb_selector_share_the_tracker(self):
        self.target = "textured part"
        self.bench.trim = [12, 14, 10]
        def segment(ctx, frame, target):
            mask = frame["rgb"][:, :, 0] > 0
            return dict(masks=[~mask, mask], selection=dict(selected_index=1), gaps=[])
        session = self.session()
        with patch.object(self, "session", return_value=session), patch.dict(
                session.catalog.handlers, segment=segment):
            result = self.trial()
        self.assertTrue(result["held"], self.result.reason)
        self.assertEqual(result["measurement"]["follow_check"]["method"], "features")

    def test_subsequent_holding_check_tracks_after_restart_without_exposing_patches(self):
        self.trial()
        self.bench.trim = [16]
        session = self.session()
        job = self.log.load(self.job_id)
        current = Invocation(session, job, "inspect").invoke("check_holding", dict(arm="left"))
        self.assertTrue(current.get("held"), current.get("gaps"))
        check = current["measurement"]["holding_check"]
        self.assertEqual(check["method"], "features")
        self.assertGreater(check["centroid_error_m"], check["tolerance_m"])
        self.assertNotIn("tracking_features", encode(current))
        self.bench.dx, self.bench.trim = [8], [0]
        slipped = Invocation(session, job, "again").invoke("check_holding", dict(arm="left"))
        self.assertIsNone(slipped.get("held"))
        self.assertIn("object_did_not_follow", slipped["gaps"])
        self.assertNotIn("tracking_features", encode(slipped))
        self.assertEqual(len(self.bench.writes), 2)

    def test_real_slip_in_one_frame_is_not_averaged_away(self):
        self.bench.dx = [0, 8, 0]
        result = self.trial()
        self.assertIsNone(result["held"])
        self.assertIn("object_did_not_follow", result["gaps"])
        self.assertGreater(result["follow_check"]["lateral_error_m"], .006)
        self.assertEqual(result["repeatability"]["samples"], 3)
        self.assertIn("Between frames", self.result.reason)
        self.assertIn("XY std", self.result.reason)
        self.assertIn("matched features", self.result.reason)
        self.bench.dx = [0]
        restored = self.reply("recheck and continue")
        self.assertEqual(restored.status, "SUCCEEDED", restored.reason)
        self.assertTrue(restored.facts["probe_lift"]["measurement"]["revalidated"])

    def test_duplicate_depth_and_lost_load_are_not_statistical_samples(self):
        self.bench.duplicate = 5
        result = self.trial()
        self.assertIn("missing_new_frame", result["gaps"])
        self.assertNotIn("repeatability", result)
        self.assertEqual(self.bench.frames, 5)
        self.bench.lost = 7
        self.reply("recheck only")
        self.assertEqual(self.bench.frames, 7)
        state = self.log.load(self.job_id)["grasp_baselines"]["left"]
        self.assertEqual(state["recheck"], "invalid")
        self.assertNotIn("lift", state)

    def test_untextured_object_keeps_metric_fallback_and_configured_count(self):
        self.bench.texture.fill(120)
        result = self.trial(lift_observation_frames=4)
        self.assertTrue(result["held"], self.result.reason)
        m = result["measurement"]
        self.assertEqual(m["follow_check"]["method"], "mask_median")
        self.assertEqual(m["repeatability"]["samples"], 4)
        self.assertEqual(self.bench.frames, 7)

    def test_legacy_trial_uses_centers_across_lift_and_features_between_fresh_frames(self):
        self.bench.dx = [6]
        result = self.trial()
        self.assertIn("object_did_not_follow", result["gaps"])
        j = self.log.load(self.job_id)
        stage = j["manipulation"]["v1/1"]
        stage["before_lift"].pop("tracking_features")
        self.log.save(j)
        self.reply("co_motion_tolerance_m=6mm")
        self.reply("confirm settings")
        snapshot = _summary(self.log.db, self.job_id, self.cell.id)
        self.assertEqual(snapshot["lift_review"]["co_motion_tolerance_m"],
                         dict(original_m=.003, effective_m=.006))
        restored = self.reply("recheck only")
        self.assertEqual(restored.status, "SUCCEEDED", restored.reason)
        m = restored.facts["probe_lift"]["measurement"]
        self.assertEqual(m["follow_check"]["method"], "mask_median")
        self.assertEqual(m["stationary_check"]["method"], "features")
        self.assertEqual(m["review_limits"], snapshot["lift_review"])
        self.assertEqual(m["stationary_check"]["tolerance_m"], .006)

    def test_read_only_review_keeps_descriptors_local(self):
        self.bench.dx = [7]
        self.trial()
        model = Mock(return_value=dict(probes=[], advice="Inspect the part.", retry_observation=False))
        self.reply("recheck only", ModelPlanner(model))
        model.assert_called_once()
        history = model.call_args.args[1]["history"]
        self.assertNotIn("tracking_features", encode(history))
        self.assertIn("repeatability", history["failure"]["observation"])
