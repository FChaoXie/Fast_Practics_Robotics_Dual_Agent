"""One exposure, offline predictors, real task journal and gallery."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.perception.active_view import _measurement
from harness.planner.advice import remember_advice
from harness.registry.catalog import substitute
from harness.runtime.execution import Invocation
from harness.perception.models.learned_vision import register
from harness.perception.segmentation.segmentation_candidates import search_roi
from tools.replay_sam3 import compare


class SearchTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, HARNESS_SAVE_SAM3="1")
        env.start()
        self.addCleanup(env.stop)
        self.cell = Workcell(*read_cell("replay"))
        self.addCleanup(self.cell.backend.close)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        session = ToolSession(self.cell, journal=self.db, library=self.root / "library")
        self.predict = Mock()
        register(session.catalog, segmenter=self.predict)
        job = session._create(dict(goal="Install the RAM module on the motherboard"))
        self.ctx = Invocation(session, job, "test")
        self.frame = dict(rgb=np.full((150, 200, 3), [10, 90, 180], np.uint8),
                          camera="fixed", frame_id="photo-1", depth=np.full((150, 200), .6),
                          K=np.array([[200., 0., 100.], [0., 200., 75.], [0., 0., 1.]]))
        self.board = np.zeros((150, 200), bool)
        self.board[30:91, 70:170] = True
        self.roi = search_roi(self.board, "lower_left")
        self.module = np.zeros_like(self.board)
        self.module[95:100, 45:85] = True
        self.frame["depth"][self.module] = .45

    def hint(self):
        remember_advice(self.ctx.job, dict(text="The RAM module is at the lower left of the motherboard", question="q", version=2))

    def segment(self):
        return self.ctx.call("segment", frame=self.frame, target="RAM stick")

    def test_guided_alias_recovery_full_grid_and_review(self):
        self.hint()
        x, y, u, v = self.roi
        small = self.module[y:v, x:u]
        self.predict.side_effect = [([self.board], [.91]), ([], []), ([], []),
                                    ([self.board[y:v, x:u], small], [.96, .68])]
        result = self.segment()
        self.assertFalse(result["gaps"])
        self.assertEqual(result["selection"]["selected_index"], 1)
        self.assertEqual(result["selection_status"], "selected")
        self.assertIs(result["selected_mask"], result["masks"][1])
        self.assertIs(result["selected_object"], result["objects"][1])
        self.assertEqual(result["objects"][1]["bbox_px"], [45, 95, 40, 5])
        self.assertEqual(result["selection"]["candidates"][1]["depth_m"], .45)
        np.testing.assert_array_equal(result["masks"][1], self.module)
        self.assertEqual([a.args[1:] for a in self.predict.call_args_list], [
            ("computer motherboard", .5), ("RAM stick", .5), ("RAM stick", .5), ("RAM module", .5)])
        self.assertEqual(self.predict.call_args.args[0]["rgb"].shape[:2], small.shape)
        self.assertEqual(self.ctx.job["human_advice"][0]["status"], "applied")
        log = self.db.events(self.ctx.job["id"])
        refs = [Path(e["directory"]) for e in log if e["kind"] == "sam3_review"]
        self.assertEqual(len(refs), 3)
        self.assertEqual([json.loads((d/"metadata.json").read_text())["instances"] for d in refs], [1, 0, 2])
        for folder in refs[1:]:
            np.testing.assert_array_equal(cv2.imread(str(folder/"crop.png"))[:, :, ::-1],
                                          self.frame["rgb"][y:v, x:u])
        np.testing.assert_array_equal(cv2.imread(str(refs[-1]/"mask_001.png"), -1), self.module * 255)
        page = (refs[0].parent/"index.html").read_text()
        self.assertIn("Search crop", page)
        self.assertIn("Candidate #1", page)
        self.assertIn("reference_conflict", page)
        self.assertIn("No detections", page)

    def test_wrong_or_missing_reference_never_becomes_the_target(self):
        self.hint()
        self.predict.return_value = ([self.board, self.module], [.93, .71])
        result = self.segment()
        self.assertEqual(result["gaps"], ["reference_ambiguous"])
        self.assertIsNone(result["selected_mask"])
        self.assertIsNone(result["selected_object"])
        self.assertFalse(result["masks"])
        self.assertEqual(self.predict.call_count, 1)
        self.frame = dict(self.frame)
        self.predict.return_value = [], []
        result = self.segment()
        self.assertEqual(result["gaps"], ["reference_not_found"])
        self.assertEqual(self.ctx.job["human_advice"][0]["status"], "unresolved")

    def test_diagnostic_only_reframes_strict_retry_without_leaking_a_mask(self):
        self.hint()
        x, y, u, v = self.roi
        found = False

        def model(view, prompt, threshold):
            if prompt == "computer motherboard":
                return [self.board], [.93]
            if threshold == .1:
                self.assertEqual(prompt, "RAM module")
                return [self.module[y:v, x:u]], [.12]
            self.assertEqual(threshold, .5)
            if prompt == "RAM":
                self.assertEqual(view["rgb"].shape[:2], (7, 50))
                if found:
                    return [self.module[94:101, 40:90]], [.62]
            return [], []

        self.predict.side_effect = model
        failed = self.segment()
        self.assertEqual(failed["gaps"], ["target_not_found"])
        self.assertEqual(failed["masks"], [])
        self.assertEqual(failed["objects"], [])
        self.assertIsNone(failed["selected_mask"])
        self.assertIsNone(failed["selected_object"])
        self.assertEqual(failed["selection_status"], "missing")
        self.assertIsNone(failed["selection"]["selected_index"])
        self.assertEqual(self.ctx.job["human_advice"][0]["status"], "unresolved")
        self.assertEqual(failed["attempts"][-2]["purpose"], "proposal")
        self.assertEqual(failed["attempts"][-1]["threshold"], .5)
        found = True
        result = self.segment()
        self.assertEqual(result["scores"], [.62])
        self.assertEqual(result["roi_xyxy"], (40, 94, 90, 101))
        self.assertEqual(result["objects"][0]["bbox_px"], [45, 95, 40, 5])
        np.testing.assert_array_equal(result["masks"][0], self.module)
        self.assertEqual(self.ctx.job["human_advice"][0]["status"], "applied")

    def test_guided_diagnostic_handles_an_unseen_part_and_restores_the_normal_threshold(self):
        remember_advice(self.ctx.job, dict(text=json.dumps({"search_hint": dict(
            target="clip", reference="tray", direction="lower_left", camera="fixed")}), question="q", version=2))
        x, y, u, v = self.roi
        def model(view, prompt, threshold):
            if prompt == "tray":
                return [self.board], [.92]
            self.assertEqual(prompt, "clip")
            if threshold == .1:
                return [self.module[y:v, x:u]], [.16]
            if view["rgb"].shape[:2] == (7, 50):
                return [self.module[94:101, 40:90]], [.65]
            return [], []
        self.predict.side_effect = model
        result = self.ctx.call("segment", frame=self.frame, target="clip")
        self.assertEqual([a["threshold"] for a in result["attempts"]], [.5, .5, .1, .5])
        self.assertEqual(result["scores"], [.65])
        self.assertEqual(result["selection"]["selected_index"], 0)
        np.testing.assert_array_equal(result["masks"][0], self.module)

    def test_diagnostic_is_scoped_to_guided_default_search(self):
        self.hint()
        self.predict.side_effect = lambda view, prompt, threshold: (
            ([self.board], [.99]) if prompt == "computer motherboard" else ([], []))
        for camera, target, cutoff in (("fixed", "DIMM", .75), ("rear_wrist", "DIMM", .5),
                                       ("fixed", "DIMM slot", .5)):
            result = self.ctx.call("segment", frame=dict(self.frame, camera=camera), target=target, threshold=cutoff)
            self.assertEqual({a["threshold"] for a in result["attempts"]}, {cutoff})
            self.assertEqual(result["gaps"], ["target_not_found"])

    def test_whole_board_mistaken_for_module_and_ambiguous_target(self):
        self.predict.side_effect = [([self.board], [.94]), ([self.board], [.51])]
        self.assertEqual(self.segment()["gaps"], ["reference_conflict"])
        self.frame = dict(self.frame)
        second = np.roll(self.module, 12, axis=0)
        self.predict.side_effect = [([self.board], [.94]), ([second, self.module], [.92, .68])]
        measured = _measurement(self.ctx, self.frame, "RAM stick")
        self.assertEqual(measured["gaps"], ["ambiguous_instance"])
        self.assertNotIn("point_camera_m", measured)

    def test_find_object_uses_associated_mask_not_first_score(self):
        self.predict.side_effect = [([self.board], [.94]), ([self.board, self.module], [.92, .68])]
        measured = _measurement(self.ctx, self.frame, "RAM stick")
        self.assertEqual(measured["selection"]["selected_index"], 1)
        self.assertAlmostEqual(measured["point_camera_m"][2], .45)
        self.assertFalse(self.db.actions(self.ctx.job["id"]))

    def test_selected_mask_tracks_new_order_without_mutating_old_exposure(self):
        self.predict.side_effect = [([self.board, self.module], [.95, .87]), ([self.module], [.88])]
        first, second = [
            self.ctx.call("segment", frame=dict(self.frame, frame_id=uid), target="part",
                          box_xyxy=[40, 88, 87, 101]) for uid in ("A", "B")
        ]
        self.assertEqual([first["selection"]["selected_index"], second["selection"]["selected_index"]], [1, 0])
        for result in (first, second):
            self.assertEqual(result["selection_status"], "selected")
            np.testing.assert_array_equal(result["selected_mask"], self.module)
            self.assertEqual(result["selected_object"]["pixels"], int(self.module.sum()))

    def test_named_target_requires_a_unique_instance_while_enumeration_preserves_candidates(self):
        self.predict.return_value = [self.module, np.roll(self.module, 12, axis=0)], [.95, .54]
        self.ctx.search_scope = {"method": "segment", "target_id": "slot4"}
        result = self.ctx.call("segment", frame=self.frame, target="part")
        self.assertEqual(result["gaps"], ["ambiguous_instance"])
        self.assertEqual(result["selection_status"], "ambiguous")
        self.assertIsNone(result["selected_mask"])
        self.assertIsNone(result["selected_object"])
        self.assertEqual(len(result["masks"]), 2)
        self.ctx.search_scope = {}
        candidates = self.ctx.call("segment", frame=self.frame, target="part")
        self.assertFalse(candidates["gaps"])
        self.assertIsNone(candidates["selected_mask"])
        self.assertEqual(len(candidates["objects"]), 2)
        for field in ("selected_mask", "selected_object.point_camera_m"):
            with self.assertRaisesRegex(ValueError, "selection_unresolved"):
                substitute(dict(views=[f"$args.part.{field}"]), {"args": {"part": candidates}})
        self.assertEqual(substitute("$$part.selected_mask", {}), "$part.selected_mask")

    def test_nested_skill_cannot_treat_missing_selection_as_full_frame(self):
        session = self.ctx.session
        self.predict.return_value = [self.module, np.roll(self.module, 12, axis=0)], [.95, .54]
        session.create_skill(name="measure_slot", effect="slot_geometry", steps=[
            {"tool": "segment", "as": "seg", "args": {"frame": "$args.frame", "target": "part"}},
            {"tool": "point_cloud", "args": {"frame": "$args.frame", "mask": "$seg.selected_mask"}},
        ])
        read = session.catalog.handlers["point_cloud"] = Mock()
        with self.assertRaisesRegex(ValueError, "selection_unresolved"):
            self.ctx.call("measure_slot", frame=self.frame)
        read.assert_not_called()

    def test_offline_factorial_uses_one_crop_without_aliases(self):
        source = self.root/"scene.png"
        self.assertTrue(cv2.imwrite(str(source), self.frame["rgb"][:, :, ::-1]))
        def fake(frame, prompt, threshold):
            if prompt == "RAM module" and threshold == .1:
                return ([np.ones(frame["rgb"].shape[:2], bool)], [.17])
            return [], []
        self.predict.side_effect = fake
        root, report = compare(source, self.root, ["RAM stick", "RAM module"], [.5, .1],
                               roi=self.roi, predictor=self.predict)
        self.assertEqual([r["scores"] for r in report["rows"]], [[], [], [], [.17]])
        self.assertEqual(len(list(root.glob("*/metadata.json"))), 4)
        self.assertEqual(len({(p/"crop.png").read_bytes() for p in root.iterdir() if p.is_dir()}), 1)
        self.assertEqual(self.predict.call_count, 7)  # three contrast retries

    def test_offline_advice_uses_production_search_and_original_camera(self):
        source = self.root/"original.png"
        self.assertTrue(cv2.imwrite(str(source), self.frame["rgb"][:, :, ::-1]))
        x, y, u, v = self.roi
        self.predict.side_effect = [([self.board], [.91]), ([self.module[y:v, x:u]], [.62])]
        root, _ = compare(source, self.root, camera="fixed", advice="Lower left of the motherboard", predictor=self.predict)
        report = json.loads((root/"result.json").read_text())
        self.assertEqual(report["result"]["roi_xyxy"], list(self.roi))
        self.assertEqual(report["result"]["scores"], [.62])
        self.assertEqual(report["advice"][0]["status"], "applied")
        self.assertNotIn("masks", report["result"])
        with self.assertRaisesRegex(ValueError, "matching search hint"):
            compare(source, self.root, camera="rear_wrist", advice="Fixed camera, lower left of the motherboard", predictor=self.predict)

    def test_box_is_not_a_crop_and_has_a_separate_cache_key(self):
        self.predict.return_value = [self.module], [.85]
        for x in (40, 39, 40):
            result = self.ctx.call("segment", frame=self.frame, target="part", box_xyxy=[x, 88, 87, 101])
            self.assertEqual(result["selection"]["reason"], "box_prompt")
            self.assertIsNone(result["roi_xyxy"])
            self.assertEqual(result["box_xyxy"], [x, 88, 87, 101])
        self.assertEqual(self.predict.call_count, 2)
        self.assertEqual(self.predict.call_args.args[0]["rgb"].shape, self.frame["rgb"].shape)
        self.assertNotIn("sam3_box_xyxy", self.frame)
        result = self.ctx.call("segment", frame=self.frame, target="part", box_xyxy=[2, 4, 9, 11])
        self.assertEqual(result["gaps"], ["outside_prompt_box"])
        self.predict.return_value = [np.ones_like(self.board), self.module], [.95, .83]
        result = self.ctx.call("segment", frame=self.frame, target="part", box_xyxy=[38, 88, 87, 101])
        self.assertEqual(result["selection"]["selected_index"], 1)
        self.assertEqual(result["selection"]["candidates"][0]["rejected"], ["outside_prompt_box"])
        with self.assertRaisesRegex(ValueError, "box_xyxy"):
            self.ctx.call("segment", frame=self.frame, target="part", box_xyxy=[0, 0, 500, 4])
