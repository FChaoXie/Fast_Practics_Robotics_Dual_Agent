"""Synthetic same-frame masks. No model checkpoints or device access."""
import json
from unittest import TestCase

import cv2
import numpy as np

from harness.perception.segmentation.segmentation_candidates import evaluate_candidates, search_roi


def rect(x, y, width, height):
    mask = np.zeros((120, 190), dtype=bool)
    mask[y:y+height, x:x+width] = True
    return mask


class CandidateTests(TestCase):
    def test_crops_extend_beyond_object_and_clip_to_image(self):
        reference = rect(15, 30, 150, 80)
        for direction, (x, y) in {"upper_left": (15, 30), "upper_right": (164, 30),
                                  "lower_left": (15, 109), "lower_right": (164, 109),
                                  "left": (15, 70), "right": (164, 70),
                                  "above": (90, 30), "below": (90, 109)}.items():
            x1, y1, x2, y2 = search_roi(reference, direction)
            self.assertTrue(0 <= x1 < x < x2 <= 190 and 0 <= y1 < y < y2 <= 120)
            self.assertLess((x2-x1)*(y2-y1), reference.size)
        with self.assertRaisesRegex(ValueError, "reference_not_found"):
            search_roi(np.zeros_like(reference), "left")

    def test_empty_single_and_competing_targets_keep_identity_uncertainty(self):
        first, second = rect(10, 20, 30, 8), rect(60, 20, 30, 8)
        self.assertEqual(evaluate_candidates({}, [], [], "RAM")["reason"], "target_not_found")
        self.assertEqual(evaluate_candidates({}, [first], [.65], "part")["selected_index"], 0)
        result = evaluate_candidates(dict(depth=np.full(first.shape, np.nan)), [first, second], [.99, .64], "RAM")
        self.assertEqual(result["reason"], "ambiguous_instance")
        self.assertIsNone(result["selected_index"])
        json.dumps(result, allow_nan=False)

    def test_reference_and_direction_can_exclude_high_scores(self):
        board = rect(50, 25, 100, 70)
        mostly_board = rect(50, 25, 100, 69)
        wrong = rect(140, 10, 42, 10)
        true = rect(55, 75, 42, 10)
        result = evaluate_candidates({}, [mostly_board, wrong, true], [.94, .89, .67], "RAM stick",
                                     reference_mask=board, direction="lower_left")
        self.assertEqual(result["selected_index"], 2)
        refs, other, selected = result["candidates"]
        self.assertIn("reference_conflict", refs["rejected"])
        self.assertIn("direction_conflict", other["rejected"])
        self.assertEqual(selected["rejected"], [])
        self.assertIsNone(evaluate_candidates({}, [mostly_board], [.8], "ram", reference_mask=board)["selected_index"])

    def test_cropped_board_is_still_the_reference(self):
        board = rect(50, 25, 100, 70)
        roi = x1, y1, x2, y2 = search_roi(board, "lower_left")
        partial = np.zeros_like(board)
        partial[y1:y2, x1:x2] = board[y1:y2, x1:x2]
        result = evaluate_candidates({}, [partial], [.92], "RAM stick",
                                     reference_mask=board, direction="lower_left", roi=roi)
        self.assertEqual(result["candidates"][0]["reference_iou"], 1.)
        self.assertEqual(result["reason"], "reference_conflict")
        self.assertIsNone(result["selected_index"])

    def test_crop_edges_are_annotations_and_exclude_sensor_boundaries(self):
        target = rect(0, 25, 30, 30)
        result = evaluate_candidates({}, [target], [.7], "part", roi=(0, 25, 30, 55))
        self.assertEqual(result["selected_index"], 0)
        self.assertEqual(result["candidates"][0]["crop_edges"], ["top", "right", "bottom"])

    def test_rotated_elongated_module_can_lie_inside_reference(self):
        board = rect(50, 25, 100, 70)
        # The shape, not the axis-aligned bounding box, separates a stick from a patch.
        stick = np.zeros_like(board, dtype=np.uint8)
        points = cv2.boxPoints(((78, 55), (45, 8), -38))
        cv2.fillConvexPoly(stick, np.rint(points).astype(np.int32), 1)
        candidates = [rect(52, 56, 36, 34), rect(53, 38, 47, 51), stick.astype(bool)]
        result = evaluate_candidates({}, candidates, [.214, .34, .172], "DIMM",
                                     reference_mask=board, direction="lower_left")
        self.assertEqual(result["selected_index"], 2)
        self.assertEqual(result["reason"], "shape_match")
        self.assertGreater(result["candidates"][2]["aspect_ratio"], 3.)
        # Without the module cue there are still multiple possibilities.
        for target in ("DIMM slot", "RAM module slot", "part"):
            result = evaluate_candidates({}, candidates, [.21, .34, .17], target)
            self.assertIsNone(result["selected_index"])

    def test_measured_depth_can_expose_union_but_not_identify_disjoint_instances(self):
        inner, outer = rect(25, 40, 42, 14), rect(20, 35, 52, 23)
        depth = np.full(inner.shape, .6)
        depth[inner] = .45
        depth[40, 32] = np.nan
        result = evaluate_candidates(dict(depth=depth), [outer, inner], [.89, .75], "part")
        self.assertEqual(result["selected_index"], 1)
        self.assertEqual(result["reason"], "depth_separation")
        self.assertIn("mixed_depth", result["candidates"][0]["rejected"])
        self.assertIsNone(evaluate_candidates({}, [outer, inner], [.89, .75], "part")["selected_index"])
        other = rect(73, 40, 42, 14)
        result = evaluate_candidates(dict(depth=depth), [other, inner], [.89, .75], "part")
        self.assertIsNone(result["selected_index"])
