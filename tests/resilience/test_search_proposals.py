"""Full-frame proposals are advisory and follow the exposure through nested search tools."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from harness.runtime.execution import Invocation
from tests.resilience import test_search_recovery_images as fixtures


class SearchProposals(TestCase):
    setUp = fixtures.SearchImageTests.setUp

    def set_frame(self):
        self.frame["depth"][5:14, 5:30] = .65
        mask = np.zeros((25, 39), bool)
        mask[5:14, 5:30] = True
        self.predict.return_value = [mask], [.94]

    def test_first_success_includes_candidates_even_with_plain_operator_guidance(self):
        self.set_frame()
        job = self.session._create(self.task)
        job["human_advice"] = [dict(text="Keep the selected target.", status="active")]
        output = Invocation(self.session, job, "v1/1").invoke("segment", dict(frame=self.frame, target="washer"))
        self.assertFalse(output["gaps"])
        self.assertFalse(output["region_proposals"]["identity_confirmed"])
        self.assertTrue(output["region_proposals"]["candidates"])
        self.assertNotIn("search_recovery", job)
        events = [e["name"] for e in self.db.events(job["id"]) if e["kind"] == "tool"]
        self.assertEqual(events, ["discover_regions", "segment"])
        self.assertEqual(job["calls"], 2)

    def test_same_exposure_multiple_searches_and_nested_tools_refresh_on_next_frame(self):
        self.set_frame()
        s = self.session
        job = s._create(self.task)
        reader = Invocation(s, job, "v1/0")
        reader.call("discover_regions", frame=self.frame)
        reader.call("segment", frame=self.frame, target="washer")
        reader.call("segment", frame=self.frame, target="ring")
        reader.call("measure_region", frame=self.frame, lower=[20, 20, 20])
        next_frame = dict(self.frame, frame_id="next-frame")
        reader.call("segment", frame=next_frame, target="washer")
        reader.call("segment", frame=dict(next_frame, camera="fixed"), target="washer")
        events = [e for e in self.db.events(job["id"]) if e["kind"] == "tool" and e["name"] == "discover_regions"]
        self.assertEqual([(e["output"]["frame_id"], e["output"]["camera"]) for e in events],
                         [(self.frame["frame_id"], "left_wrist"), ("next-frame", "left_wrist"),
                          ("next-frame", "fixed")])
        self.assertEqual(reader.child, 6)

    def test_explicit_ban_prevents_proposals_even_on_repeated_misses(self):
        self.task["constraints"] = dict(tool_policy=dict(disabled_tools=["discover_regions"]))
        job = self.session._create(self.task)
        reader = Invocation(self.session, job, "v1/0")
        for _ in range(2):
            result = reader.call("segment", frame=self.frame, target="washer")
            self.assertNotIn("region_proposals", result)
        self.assertEqual(result["search_recovery"]["fallback_skipped"], "operator_policy")
        self.assertEqual(job["calls"], 2)

    def test_broken_or_empty_optional_tool_does_not_poison_search_or_leaf_failure(self):
        self.set_frame()
        handler = Mock(side_effect=RuntimeError("proposal service unavailable"))
        self.session.catalog.handlers["discover_regions"] = handler
        job = self.session._create(self.task)
        result = Invocation(self.session, job, "v1/1").invoke("segment", dict(frame=self.frame, target="part"))
        self.assertFalse(result["gaps"])
        self.assertNotIn("failure_origin", job)
        self.assertNotIn("search_recovery", job)
        self.assertEqual(handler.call_count, 1)
        self.assertEqual(job["calls"], 2)

    def test_direct_measurement_and_search_with_no_remaining_slot(self):
        self.set_frame()
        output = self.session.call_tool("measure_region", frame=self.frame, lower=[255, 255, 255])
        self.assertTrue(output["region_proposals"]["candidates"])
        self.assertIn("target_not_found", output["gaps"])
        job = self.session._create(dict(goal="Search", budget=dict(calls=1)))
        output = Invocation(self.session, job, "v1/0").invoke("segment", dict(frame=self.frame, target="part"))
        self.assertNotIn("region_proposals", output)
        self.assertFalse(output["gaps"])
        self.assertEqual(job["calls"], 1)
