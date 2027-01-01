"""Offline stationary recovery, including nested E calls and multiple R turns."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.perception.models.learned_vision import register
from harness.planner.progress import BudgetSpent, charge_request
from harness.resilience.independent import observe


def step(tool, key, **args):
    return {"tool": tool, "args": args, "as": key}


FIXED = step("capture", "fixed", camera="fixed")
WRIST = step("capture", "wrist", camera="left_wrist")
TEXT = step("segment", "part", frame="$fixed", target="component")
BOX = step("segment", "part", frame="$fixed", target="component", box_xyxy=[2, 2, 10, 10])


class IndependentTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        s = self.session = ToolSession(self.cell, journal=self.db, library=Path(root.name) / "library",
                                       experience_mode="off")
        self.supervisor = SimpleNamespace(session=s)
        self.predict = Mock(return_value=([], []))
        register(s.catalog, segmenter=self.predict)
        self.calls = []
        self.cell.capture = Mock(side_effect=self.capture)
        job = self.job = s._create(dict(goal="Inspect geometry", budget=dict(requests=10, calls=100),
                                        constraints=dict(allow_image_upload=True)))
        path, revision = "v1/0", self.cell.revision
        self.report = dict(arm="left", target="piece", path=path, calibration=revision, epoch=None,
                           action_id="lift", close_id="close", observations={}, physical_proof=False)
        job.update(holding_report=self.report,
                   grasp_baselines=dict(left=dict(action_id="close", target="piece",
                                                  calibration=revision, lift_path=path)),
                   manipulation={path: dict(lift=dict(action_id="lift"),
                                            before_lift=dict(calibration_version=revision))},
                   failure_origin=dict(tool="probe_lift"), facts=dict(part="belongs to the task"),
                   search_recovery=dict(original=True), visual_instances=dict(original="untouched"))
        self.original = {key: deepcopy(job[key]) for key in (
            "failure_origin", "search_recovery", "visual_instances", "grasp_baselines", "manipulation", "facts")}
        self.db.save(job)
        self.rounds = []
        self.revisions = []

    def capture(self, camera):
        self.calls.append(camera)
        return dict(frame_id=f"image{len(self.calls)}", camera=camera, rgb=np.zeros((25, 39, 3), np.uint8),
                    depth=np.ones((25, 39), np.float32))

    def revise(self, supervisor, job, report, *, recovery):
        self.assertTrue(supervisor.session._independent_observations)
        self.assertTrue(supervisor.session.observation_only)
        charge_request(job, "repair")
        self.rounds.append(recovery)
        return self.revisions.pop(0) if self.revisions else []

    def execute(self, steps, *, request=None, require_plan=False):
        observe(self.supervisor, self.job, self.report, steps, request_steps=request or self.revise,
                require_plan=require_plan)
        self.assertFalse(self.session.observation_only)
        self.assertFalse(self.session._independent_observations)
        self.assertEqual(self.db.actions(self.job["id"]), [])
        self.assertFalse(self.report["physical_proof"])
        saved = self.db.load(self.job["id"])
        for key, value in self.original.items():
            self.assertEqual(self.job.get(key), value)
            self.assertEqual(saved.get(key), value)
        return self.report["observation_recovery"]

    def test_missed_segment_and_bad_dependency_do_not_abort_siblings_or_revised_methods(self):
        self.report.update(observation_gaps=["old"], observation_error="old", observations={"old": dict(tool="capture")})
        self.session.search_failures[self.job["id"]] = dict(frame_id="original")
        replacement = step("measure_region", "part", frame="$fixed", lower=[0, 0, 0], upper=[10, 10, 10])
        self.revisions = [[BOX], [dict(replacement, target_id="component")]]
        self.session.catalog.register("read_size")(lambda frame: dict(width=len(frame["rgb"][0])))
        state = self.execute([FIXED, TEXT, step("mask_stats", "missing", mask="$part.selected_mask"),
                              step("read_size", "geometry", frame="$fixed")])
        self.assertEqual(state["status"], "complete", self.report)
        self.assertEqual(self.job["requests"], 2)
        first, second = self.rounds
        self.assertIn("geometry", first["available"])
        self.assertNotIn("old", first["available"])
        self.assertIn("old", self.report["observations"])
        self.assertTrue(any("missing_dependency" in r["error"] for r in first["failures"]))
        self.assertEqual(first["images"][0]["frame_id"], "image1")
        self.assertNotIn("depth", first["images"][0])
        self.assertEqual(second["failures"][0]["args"]["box_xyxy"], [2, 2, 10, 10])
        self.assertEqual(self.report["observations"]["part"]["result"]["valid_pixels"], 25 * 39)
        self.assertNotIn("observation_gaps", self.report)
        self.assertNotIn("observation_error", self.report)
        self.assertEqual(self.session.search_failures[self.job["id"]], dict(frame_id="original"))
        self.assertEqual(self.calls, ["fixed"])

    def test_unrelated_success_cannot_resolve_missing_identity(self):
        self.revisions = [[WRIST]]
        state = self.execute([FIXED, TEXT])
        self.assertEqual(state["status"], "exhausted")
        self.assertIn("target_not_found", self.report["observation_gaps"])
        self.assertEqual(self.calls, ["fixed", "left_wrist"])

    def test_proposals_survive_exception_and_supply_one_same_frame_retry(self):
        proposals = Mock(side_effect=lambda ctx, frame: dict(
            camera=frame["camera"], frame_id=frame["frame_id"], identity_confirmed=False,
            candidates=[dict(box_xyxy=[1, 2, 12, 16])], gaps=[]))
        self.session.catalog.handlers["discover_regions"] = proposals

        def segment(ctx, frame, target, box_xyxy=None):
            if box_xyxy is None:
                raise RuntimeError("text search unavailable")
            return dict(frame_id=frame["frame_id"], selected_object=dict(box_xyxy=box_xyxy), gaps=[])

        self.session.catalog.handlers["segment"] = segment
        candidate = step("segment", "part", target="component", frame="$fixed",
                         box_xyxy="$part_regions.candidates.0.box_xyxy")
        self.revisions = [[candidate]]
        state = self.execute([FIXED, TEXT])
        self.assertEqual(state["status"], "complete", self.report)
        proposals.assert_called_once()
        row = self.rounds[0]["failures"][0]
        self.assertIn("text search unavailable", row["error"])
        self.assertEqual(row["region_proposals"]["binding"], "part_regions")
        self.assertFalse(self.rounds[0]["available"]["part_regions"]["result"]["identity_confirmed"])
        self.assertEqual(self.report["observations"]["part"]["result"]["selected_object"]["box_xyxy"],
                         [1, 2, 12, 16])

    def test_unavailable_segmentation_keeps_missing_target_after_quality_only_plan(self):
        self.session.catalog.handlers["segment"] = Mock(side_effect=RuntimeError("unavailable"))
        self.job["task"]["constraints"]["tool_policy"] = dict(disabled_tools=["discover_regions"])
        self.revisions = [[WRIST]]
        state = self.execute([FIXED, TEXT])
        self.assertEqual(state["status"], "exhausted")
        self.assertIn("RuntimeError: unavailable", self.report["observation_error"])
        self.assertEqual(self.rounds[0]["failures"][0]["region_proposals"]["fallback_skipped"],
                         "operator_policy")

    def test_operator_tool_ban_applies_to_replacement_plan(self):
        self.job["task"]["constraints"]["tool_policy"] = {"disabled_tools": ["segment"]}
        self.revisions = [[BOX]]
        self.session.catalog.handlers["segment"] = Mock(side_effect=AssertionError("banned tool"))
        self.execute([FIXED], require_plan=True)
        self.session.catalog.handlers["segment"].assert_not_called()
        self.assertIn("operator_policy", self.report["observation_error"])

    def test_second_live_frame_can_recover_text_but_not_pixels(self):
        calls = []

        def segment(ctx, frame, target, box_xyxy=None):
            calls.append(frame["camera"])
            return dict(frame_id=frame["frame_id"], gaps=["target_not_found"] if frame["camera"] == "fixed" else [])

        self.session.catalog.handlers["segment"] = segment
        state = self.execute([FIXED, WRIST, TEXT])
        self.assertEqual(calls, ["fixed", "left_wrist"])
        self.assertEqual(self.rounds, [])
        self.assertEqual(state["status"], "complete")
        self.assertEqual(self.report["observations"]["part"]["result"]["frame_id"], "image2")
        self.revisions = [[BOX]]
        calls.clear()
        self.execute([FIXED, WRIST], require_plan=True)
        self.assertEqual(calls, ["fixed"])

    def test_wrong_frame_candidate_and_rebound_literal_are_rejected(self):
        self.session.catalog.handlers["discover_regions"] = lambda ctx, frame: dict(
            frame_id=frame["frame_id"], candidates=[dict(box_xyxy=[1, 1, 3, 3])])
        invalid = step("segment", "wrong", frame="$wrist", target="piece",
                       box_xyxy="$regions.candidates.0.box_xyxy")
        self.revisions = [[FIXED, BOX]]
        state = self.execute([FIXED, WRIST, step("discover_regions", "regions", frame="$fixed"), invalid])
        self.assertEqual(state["status"], "exhausted")
        self.assertIn("mixed_frame", self.rounds[0]["failures"][0]["error"])
        self.assertIn("box_frame_changed", self.rounds[1]["failures"][0]["error"])
        self.predict.assert_not_called()

    def test_blocked_upload_and_same_plan_stop_without_transferring_pixels(self):
        self.job["task"]["constraints"]["allow_image_upload"] = False
        self.revisions = [[TEXT], [TEXT]]
        state = self.execute([FIXED, TEXT])
        self.assertEqual(state["status"], "exhausted")
        self.assertLessEqual(len(self.rounds), 2)
        self.assertFalse(any(row["images"] for row in self.rounds))
        self.assertNotIn("rgb", self.rounds[0]["available"]["fixed"]["result"])
        self.assertEqual(self.calls, ["fixed"])

    def test_nested_contact_and_explicit_write_are_blocked_and_other_reads_continue(self):
        @self.session.catalog.register("bad_child", context=True)
        def bad_child(ctx):
            return ctx.call("get_gripper_feedback", arm="left")

        forbidden = Mock(side_effect=AssertionError("unexpected action"))
        self.session.catalog.handlers["get_gripper_feedback"] = forbidden
        self.session.catalog.handlers["probe_lift"] = forbidden
        self.revisions = [[step("probe_lift", "unsafe"), step("bad_child", "nested"), FIXED]]
        state = self.execute([], require_plan=True)
        forbidden.assert_not_called()
        self.assertEqual(state["status"], "exhausted")
        self.assertEqual(self.calls, ["fixed"])
        self.assertIn("cannot invoke get_gripper_feedback", self.report["observation_error"])

    def test_hard_budgets_and_signal_preempt_retries(self):
        self.job["task"]["budget"]["calls"] = 1
        state = self.execute([FIXED, TEXT, WRIST])
        self.assertEqual((state["status"], self.job["exhausted"]), ("budget", "calls"))
        self.assertEqual(self.rounds, [])
        self.assertEqual(self.calls, ["fixed"])

    def test_operator_pause_preempts_local_retry_and_r(self):
        def stop(ctx, **args):
            self.db.signal(self.job["id"], "pause")
            raise RuntimeError("unavailable")

        self.session.catalog.handlers["segment"] = Mock(side_effect=stop)
        state = self.execute([FIXED, WRIST, TEXT, step("capture", "another", camera="left_wrist")])
        self.assertEqual(state["status"], "interrupted")
        self.session.catalog.handlers["segment"].assert_called_once()
        self.assertEqual(self.rounds, [])
        self.assertEqual(self.calls, ["fixed", "left_wrist"])

    def test_callback_budget_and_repair_limits_survive_reentry(self):
        denied = Mock(side_effect=BudgetSpent("no more requests", "requests"))
        self.job["task"]["budget"].update(local_retries=0, replans=1)
        state = self.execute([FIXED, TEXT], request=denied)
        self.assertEqual((state["status"], self.job["exhausted"]), ("budget", "requests"))
        self.assertEqual(self.execute([FIXED, TEXT])["status"], "exhausted")
        self.assertEqual(self.rounds, [])

    def test_failed_malformed_sibling_does_not_prevent_safe_local_provider(self):
        self.session.catalog.register("first_read", "surface_area")(lambda value: dict(gaps=["incomplete"]))
        self.session.catalog.register("fallback_read", "surface_area")(lambda value: dict(area=value))
        state = self.execute(["bad step", step("first_read", "area", value=8), FIXED])
        self.assertEqual(state["status"], "exhausted")
        self.assertEqual(self.report["observations"]["area"], dict(tool="fallback_read", result=dict(area=8)))
        self.assertEqual(self.calls, ["fixed"])
        self.assertNotIn("incomplete", self.report["observation_gaps"])

    def test_exhausted_request_budget_does_not_charge_a_repair(self):
        self.job["task"]["budget"]["requests"] = 0
        state = self.execute([FIXED], require_plan=True)
        self.assertEqual((state["status"], self.job["exhausted"]), ("budget", "requests"))
        self.assertEqual(state["used"]["vision"], dict(local=0, model=0))
        self.assertFalse(self.rounds)

    def test_legacy_miss_shares_model_and_camera_allowance_under_vision(self):
        self.report["observation_gaps"] = ["target_not_found"]
        self.job["task"]["budget"]["vision"] = 2
        self.revisions = [[TEXT], [BOX]]
        state = self.execute([FIXED, WRIST], require_plan=True)
        self.assertEqual(state["status"], "exhausted")
        self.assertEqual(state["used"], {"vision": dict(model=1, local=1)})
        self.assertEqual(len(self.rounds), 1)
        self.assertEqual(set(self.rounds[0]["available"]), {"fixed", "wrist"})
