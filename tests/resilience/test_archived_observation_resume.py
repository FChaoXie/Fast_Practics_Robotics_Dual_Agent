"""Optional local regression for the paused v52 trial. No drivers, network or live journal writes."""
from contextlib import closing
import json
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.planning import ModelPlanner
from harness.runtime.execution import Invocation
from tests.resilience.test_observation_resume import step


ROOT = Path(__file__).resolve().parents[2]
TRIAL = "9e120082d47843ff85b1cb20f2dd7b2d"
MISSING = dict(kind="evidence", reason="Reacquire the original instance before planning a physical step.",
               missing=["current calibrated localization"])


class ArchivedResume(TestCase):
    def setUp(self):
        db = ROOT / "runs/tasks.sqlite3"
        if not db.exists() or db.with_name(db.name + "-wal").exists():
            self.skipTest("Archived checkpoint is unavailable or in use")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "copy.sqlite3"
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as src:
            row = src.execute("SELECT document FROM jobs WHERE id=?", (TRIAL,)).fetchone()
            if not row or json.loads(row[0]).get("version") != 52 or json.loads(row[0]).get("status") != "PAUSED":
                self.skipTest("Archived checkpoint has moved on")
            with closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
        self.log = Journal(path)
        self.addCleanup(self.log.close)
        self.before = self.log.load(TRIAL)
        self.actions = self.log.actions(TRIAL)
        self.seq = self.log.db.execute("SELECT max(seq) FROM events").fetchone()[0]
        self.deny = Mock(side_effect=AssertionError("offline replay cannot call devices, issue actions or connect"))
        # Supply an inert backend with the archived profile's type tag. No driver is constructed.
        offline = type("Hardware", (), dict(__module__="harness.adapters.hardware", call=self.deny))
        for obj, key in ((socket.socket, "connect"), (socket, "getaddrinfo"), (Workcell, "capture"),
                         (Invocation, "submit"), (Journal, "submit")):
            guard = patch.object(obj, key, self.deny)
            guard.start()
            self.addCleanup(guard.stop)
        cell = Workcell(*read_cell("piper"), backend=offline())
        if cell.execution_profile() != self.before["execution_profile"]:
            self.skipTest("The current configuration differs from the archived workcell")
        self.model = Mock(side_effect=self.plan)
        self.callback = Mock(return_value=None)
        self.session = ToolSession(cell, journal=self.log, planner=ModelPlanner(self.model),
                                   library=Path(tmp.name) / "library", experience_mode="off", on_pause=self.callback)
        self.segment = Mock(side_effect=RuntimeError("segment unavailable"))
        self.session.catalog.handlers.update(
            segment=lambda ctx, **kw: self.segment(ctx, **kw), capture_keyframe=lambda ctx, **kw: self.capture(ctx, **kw),
            check_arm_status=lambda ctx, arm, **kw: dict(arm=arm, gaps=[], source="offline fixture"))
        self.observed = []
        self.plans = []

    def capture(self, ctx, camera, arm, **options):
        self.observed.append(camera)
        if not getattr(self, "archive", None) or camera != "fixed":
            raise OSError("camera unavailable")
        with np.load(self.archive, allow_pickle=False) as data:
            frame = dict(json.loads(str(data["metadata_json"])),
                         **{k: data[k] for k in data.files if k != "metadata_json"})
        if (frame["last_action_id"] != self.actions[-1]["id"] or camera != frame["camera"] or arm != frame["arm"]):
            raise AssertionError("Wrong archival exposure")
        ctx.session.__dict__.setdefault("_live_keyframes", {})[camera] = frame
        return frame

    def plan(self, prompt, context):
        h = context["history"]
        if "instance_review" in h:
            review = h["instance_review"]
            return dict(probes=[], same_instance=True, frame_id=review["frame_id"], instance_id=review["instance_id"],
                        evidence_id="card_depth")
        self.plans.append(h)
        if len(self.plans) <= len(self.batches):
            steps = self.batches[len(self.plans) - 1]
            if any(step.get("step_id") == "new_trial" for step in steps):
                return dict(probes=[dict(step_ref="new_trial")], steps=steps)
            return dict(probes=[], steps=steps, blocker=MISSING)
        return dict(probes=[], steps=[], question="Provide an unobstructed view of the selected slot key.",
                    blocker=dict(kind="permission", reason="All available views have failed.",
                                 missing=["access to an unobstructed view"], requires_human=True))

    def run_batches(self, *batches):
        self.batches = list(batches)
        status = [step("check_arm_status", arm, arm=arm, wait_for_reached=True) for arm in ("rear", "left")]
        self.batches[0] = status + self.batches[0]
        result = self.session.follow(TRIAL, wait_for_reply=True, wait=False)
        self.assertEqual(result.question_id, self.before["question"])
        self.model.assert_not_called()
        self.assertEqual(self.before["calls"], self.log.load(TRIAL)["calls"])
        self.assertTrue(self.log.advise(TRIAL, result.version, result.question_id, "recheck and continue"))
        outcome = self.session.follow(TRIAL, wait=False)
        after = self.log.load(TRIAL)
        records = [json.loads(row[0]) for row in self.log.db.execute(
            "SELECT event FROM events WHERE job=? AND seq>? ORDER BY seq", (TRIAL, self.seq))]
        self.assertEqual(outcome.status, "WAITING_INPUT", outcome.reason)
        self.assertTrue(after.get("human_budget_blocked"), outcome.reason)
        self.assertEqual(after["human"], self.before["human"])
        self.assertEqual(after["limits"], self.before["limits"])
        self.assertTrue(self.plans, outcome.reason)
        for call in self.model.call_args_list:
            guidance = call.args[1]["history"]["operator_instruction"]
            self.assertIn("recheck and continue", guidance)
            self.assertNotIn("tolerance=7mm", guidance)
        decision = self.plans[0]["holding_decisions"]["rear"]
        self.assertTrue(decision["accepted"])
        self.assertFalse(decision["physical_proof"])
        self.assertEqual(decision["source"], "operator")
        self.assertEqual(decision["action_id"], self.actions[-1]["id"])
        self.assertEqual(self.actions, self.log.actions(TRIAL))
        self.deny.assert_not_called()
        self.callback.assert_not_called()
        self.assertFalse(any(e["kind"] == "human_request" for e in records))
        self.assertEqual(sum(e["kind"] == "holding_decision_reused" for e in records), 1)
        names = [e["name"] for e in records if e["kind"] == "tool"]
        self.assertEqual(names[:3], ["probe_lift", "check_arm_status", "check_arm_status"])
        self.assertEqual(names.count("probe_lift"), 1)  # original receipt reader
        self.assertFalse(set(names) & {"check_holding", "verify_grasp", "set_gripper_width", "probe_grasp"})
        same = self.session.follow(TRIAL, wait=False, wait_for_reply=True)
        self.assertEqual(same.question_id, outcome.question_id)
        self.assertEqual(self.log.load(TRIAL)["calls"], after["calls"])
        return after, records

    def test_all_unavailable_and_r_repeats_a_camera_then_switches(self):
        def view(camera):
            return step("capture_keyframe", "view_" + camera, camera=camera, arm="rear", save=False)
        after, records = self.run_batches([view("left_wrist"), view("fixed")], [view("fixed")],
                                          [view("rear_wrist")])
        self.assertEqual(self.observed, ["left_wrist", "left_wrist", "fixed", "rear_wrist"], after["reason"])
        self.assertTrue(any(e["kind"] == "repeated_failure" for e in records))
        self.assertEqual(after["main_rounds"], self.before["main_rounds"] + 1)
        self.assertIn("rear_wrist", after["reason"])

    def test_r_cannot_reset_trial_by_changing_step_id(self):
        duplicate = dict(self.before["steps"][0], step_id="new_trial")
        result, records = self.run_batches([duplicate], [
            step("capture_keyframe", "view", camera="left_wrist", arm="rear", save=False)])
        self.assertIn("holding_already_confirmed", self.plans[1]["reason"])
        self.assertTrue(self.observed)
        self.assertIn("left_wrist", result["reason"])
        self.assertTrue(any(e["kind"] == "recovery" and e["strategy"] == "local_diagnosis"
                            for e in records))

    def test_quota_restore_then_new_operator_camera_selection(self):
        archive = next((ROOT / "runs/keyframes" / TRIAL).glob("0c0d806d*.npz"), None)
        if not archive:
            self.skipTest("Optional RGB-D archive missing")
        failed, _ = self.run_batches([step("capture_keyframe", "wide", camera="fixed", arm="rear", save=False)])
        self.assertTrue(self.log.advise(TRIAL, failed["version"], failed["question"], "/extend"))
        question = self.session.follow(TRIAL, wait=False)
        active = self.log.load(TRIAL)
        self.assertEqual(question.reason, failed["deferred_question"])
        self.assertEqual(active["human"], failed["human"] + 1)
        self.assertEqual((active["calls"], active["requests"]), (failed["calls"], failed["requests"]))
        self.callback.assert_called_once()
        self.archive = archive
        instruction = "Use only camera fixed."
        self.assertTrue(self.log.advise(TRIAL, question.version, question.question_id, instruction))
        self.model.reset_mock()
        self.model.side_effect = [
            dict(probes=[], blocker=MISSING, steps=[step("capture_keyframe", "restored", camera="fixed", arm="rear", save=False),
                        step("evaluate_view", "score", frame="$restored"),
                        step("discover_regions", "new_regions", frame="$restored"), dict(tool="replan")]),
            dict(probes=[], steps=[], question="Confirm a reference for the missing notch direction.",
                 blocker=dict(kind="choice", reason="The reference remains ambiguous.", missing=["reference"]))]
        result = self.session.follow(TRIAL, wait=False)
        self.assertIn("new_regions", result.facts, result.reason)
        self.assertEqual(self.observed[-1], "fixed")
        for call in self.model.call_args_list:
            history = call.args[1]["history"]
            self.assertEqual(history["operator_instruction"], instruction)
            self.assertEqual(history["operator_tool_policy"]["allowed_cameras"], ["fixed"])
        self.assertEqual(self.actions, self.log.actions(TRIAL))
        self.deny.assert_not_called()

    def test_no_sam_reuses_measured_fact_in_original_instance(self):
        self.archive = next((ROOT / "runs/keyframes" / TRIAL).glob("0c0d806d*.npz"), None)
        if not self.archive:
            self.skipTest("Optional RGB-D archive missing")
        # Pixel selections are annotations on this recorded exposure, never live targets.
        card = self.before["holding_report"]["target"]
        result, _ = self.run_batches([
            step("capture_keyframe", "wide", camera="fixed", arm="rear", save=False),
            step("discover_regions", "regions", frame="$wide"),
            dict(step("segment", "mask", frame="$wide", target=card["target"],
                      box_xyxy=[218, 245, 311, 300]), target_id="ram_module")], [
            dict(step("measure_region", "card_depth", frame="$wide", roi=[259, 267, 5, 5]), target_id="ram_module"),
            step("point_cloud", "points", frame="$wide"),
            step("crop_cloud", "slice", cloud="$points", lower=[-.121, -.002, .625], upper=[-.033, .044, .713]),
            step("transform_points", "base", points="$slice", matrix="$wide.T_base_camera"),
            step("fit_line", "axis", cloud="$base"), step("fit_plane", "plane", cloud="$base"),
            dict(step("estimate_obb", "obb", cloud="$base"), target_id="ram_module"),
            dict(step("find_object", "relocated", target=card, frame="$wide", arm="rear",
                      evidence=["card_depth", "obb"]), target_id="ram_module"),
            dict(tool="replan")])
        self.assertEqual(self.observed, ["fixed"])
        self.assertEqual(self.segment.call_count, 1)
        self.assertIn("relocated", result["facts"], result["reason"])
        reading = result["facts"]["relocated"]
        self.assertEqual(reading["instance_ref"], card)
        self.assertEqual(reading["selection"]["evidence_id"], "card_depth")
        self.assertEqual(reading["measurement_inputs"], ["card_depth", "obb"])
        self.assertEqual(reading["selection"]["independent_sources"], 1)
        self.assertEqual(reading["arm"], "rear")
        self.assertTrue(np.isfinite(reading["point_base_m"]).all())
        self.assertNotIn("held", reading)
        self.assertIn("slot key", result["reason"])
