"""Offline regressions for changing a task variable while a plan is active."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness import completion, planning_context
from harness.runtime.fact_store import FactStore, StaleReference, bind_plan
from harness.runtime.observations import current


def named(name, tool, **args):
    return {"tool": tool, "as": name, "args": args}


def alias(name, value):
    return dict(tool="remember", args=dict(name=name, value=value))


def segmentation(index=1, count=2, pixels=9):
    masks = [np.zeros((15, 15), bool) for _ in range(count)]
    if index is not None:
        masks[index].flat[:pixels] = True
    return {"selection": {"selected_index": index}, "masks": masks,
            "objects": [{"area": int(mask.sum())} for mask in masks]}


class FactStoreTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.s = self.session()

    def session(self):
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        return ToolSession(cell, journal=self.log, library=self.library)

    def test_task_setting_expires_only_affected_readers_and_descendants(self):
        job = self.s._create(dict(goal="Inspect the part"))
        store = FactStore(self.s, job)
        store.publish("independent", 7, alias("independent", 7), "v1/0", alias=True)
        store.publish("mask", {"area": 12}, dict(tool="segment", args={"target": "$independent", "threshold": .6}), "v1/1")
        store.publish("area", 12, alias("area", "$mask.area"), "v1/2", alias=True)
        criteria = dict(threshold=dict(tool="segment", scope="task", kind="input"))
        self.assertEqual(store.invalidate_settings(criteria), ["area", "mask"])
        self.assertEqual(job["facts"], {"independent": 7})
        self.assertNotIn("area", self.s.memory)
        self.assertIn("mask", job["sources"])

    def test_same_name_eagerly_updates_all_pure_branches_and_memory(self):
        steps = [alias("x", 2), dict(alias("y", "$x"), **{"as": "link"}),
                 alias("z", {"left": "$link", "right": "$x"}), alias("x", 7)]
        result = self.s.run_task(dict(goal="bind", steps=steps,
            verification=dict(id="equals", value="$z", target={"left": 7, "right": 7})))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts, self.s.memory)
        job = self.log.load(result.job_id)
        self.assertEqual(job["fact_versions"], dict(x=2, y=2, link=2, z=2))
        self.assertTrue(current(job, "z"))
        job["fact_versions"]["y"] += 1
        self.assertFalse(current(job, "z"))

    def test_selected_mask_rebinds_without_replaying_unrelated_camera(self):
        steps = [named("frame", "capture", camera="fixed"),
                 named("slot", "segment", frame="$frame", target="slot"),
                 named("area", "mask_stats", mask="$slot.masks.1"),
                 alias("detail", {"pixels": "$area.pixels", "size": "$slot.objects.1.area"}),
                 named("slot", "segment", frame="$frame", target="slot")]
        with patch.dict(self.s.catalog.handlers, segment=Mock(side_effect=[
                segmentation(), segmentation(0, 1, 23)])):
            r = self.s.run_task(dict(goal="segment", steps=steps, verification=dict(
                id="equals", value="$detail", target={"pixels": 23, "size": 23})))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(self.log.load(r.job_id)["captures"], 1)
        self.assertEqual(r.facts["area"]["pixels"], 23)
        self.assertFalse(r.actions)
        job = self.log.load(r.job_id)
        self.assertEqual(job["sources"]["area"]["step"]["args"]["mask"], "$slot.selected_mask")
        self.assertEqual(job["observation_sources"]["area"]["dependencies"], {"slot": 2})
        self.assertIn("area", completion.available(self.s, job))
        job["fact_versions"]["frame"] += 1
        self.assertNotIn("area", completion.available(self.s, job))

    def test_revised_plan_and_verification_both_follow_the_previously_selected_target(self):
        rule = dict(id="equals", value="$slot.objects.1.area", target=42)
        job = self.s._create(dict(goal="segment", verification=rule))
        store = FactStore(self.s, job)
        step = dict(named("slot", "segment", target="DIMM"), target_id="slot4")
        store.publish("slot", segmentation(), step, "1")
        plan = bind_plan([step, named("a", "mask_stats", mask="$slot.masks.1")], job)
        self.assertEqual(plan[1]["args"]["mask"], "$slot.selected_mask")
        store.publish("slot", segmentation(0, 1, 42), step, "2")
        self.assertEqual(store.verification_rule(rule)["value"], "$slot.selected_object.area")
        self.assertEqual(job["task"]["verification"]["value"], "$slot.objects.1.area")
        self.assertEqual(store.verification_rule(rule)["target"], 42)

    def test_unresolved_selection_removes_derived_values_and_pinned_indices(self):
        job = self.s._create(dict(goal="segment"))
        store = FactStore(self.s, job)
        step = named("slot", "segment", target="slot")
        store.publish("slot", segmentation(), step, "s1")
        typed, pinned = bind_plan([named("a", "mask_stats", mask="$slot.masks.1"),
                                  named("b", "mask_stats", mask="$slot.masks.0")], job)
        store.publish("a", {"pixels": 9}, typed, "s2")
        store.publish("b", {"pixels": 0}, pinned, "s3")
        store.publish("other", "unrelated", alias("other", "unrelated"), "s4", alias=True)
        store.publish("slot", segmentation(None), step, "s5")
        for key in ("a", "b"):
            self.assertNotIn(key, job["facts"])
            with self.assertRaises(StaleReference):
                store.ensure(key)
        self.assertEqual(store.facts["other"], "unrelated")
        store.publish("slot", segmentation(0, 1, 35), step, "s6")
        self.assertEqual(store.facts["a"]["pixels"], 35)
        self.assertNotIn("b", job["facts"])

    def test_restores_saved_keyframe_across_sessions_without_a_new_capture(self):
        job = self.s._create(dict(goal="restore"))
        store = FactStore(self.s, job)
        step = named("image", "capture_keyframe", camera="fixed", save=True)
        frame, error = self.s._run_step(job, step, {}, "original")
        self.assertFalse(error, error)
        store.publish("image", frame, step, "original")
        self.s._checkpoint(job)
        second = self.session()
        job = self.log.load(job["id"])
        restored = FactStore(second, job)
        with patch.object(second.cell.backend, "call", side_effect=AssertionError("unexpected device read")):
            restored.ensure("image")
        self.assertEqual(job["captures"], 1)
        self.assertEqual(job["fact_versions"]["image"], 1)
        for channel in ("rgb", "depth"):
            np.testing.assert_array_equal(restored.facts["image"][channel], frame[channel])

    def test_box_does_not_migrate_to_a_different_exposure(self):
        job = self.s._create(dict(goal="bind"))
        store = FactStore(self.s, job)
        capture = named("f", "capture", camera="fixed")
        store.publish("f", {"frame_id": "e1"}, capture, "1")
        store.publish("s", segmentation(), named("s", "segment", frame="$f", target="slot",
                      box_xyxy=[1, 2, 8, 9]), "2")
        store.publish("f", {"frame_id": "e2"}, capture, "3")
        with self.assertRaisesRegex(StaleReference, "box_frame_changed"):
            store.ensure("s")
        self.assertNotIn("s", job["facts"])
        self.assertFalse(job["captures"])

    def test_new_target_cannot_silently_take_over_old_measurement(self):
        job = self.s._create(dict(goal="bind"))
        store = FactStore(self.s, job)
        step = named("s", "segment", target="slot")
        store.publish("s", segmentation(), dict(step, target_id="slot4"), "1")
        store.publish("a", {"pixels": 9}, named("a", "mask_stats", mask="$s.selected_mask"), "2")
        store.publish("s", segmentation(0, 1, 20), dict(step, target_id="slot1"), "3")
        self.assertNotIn("a", job["facts"])
        with self.assertRaisesRegex(StaleReference, "target_identity_changed"):
            store.ensure("a")

    def test_literal_box_bound_on_planning_cannot_use_a_refreshed_input(self):
        job = self.s._create(dict(goal="bind"))
        store = FactStore(self.s, job)
        step = named("f", "capture", camera="fixed")
        store.publish("f", {"frame_id": "old"}, step, "1")
        plan = bind_plan([named("s", "segment", frame="$f", target="slot", box_xyxy=[1, 2, 3, 4])], job)
        store.publish("f", {"frame_id": "new"}, step, "2")
        with self.assertRaisesRegex(StaleReference, "box_frame_changed"):
            store.prepare(plan[0])

    def test_refreshed_alias_never_runs_a_side_effect_or_resurrects_a_missing_input(self):
        job = self.s._create(dict(goal="observe"))
        store = FactStore(self.s, job)
        store.publish("a", 23, alias("a", 23), "1", alias=True)
        store.publish("b", 23, alias("b", "$a"), "2", alias=True)
        store.fail("a")
        self.assertNotIn("b", self.s.memory)
        self.assertNotIn("b", job["facts"])
        with self.assertRaisesRegex(StaleReference, "unavailable_input"):
            store.ensure("b")
        store.publish("a", 43, alias("a", 43), "3", alias=True)
        self.assertEqual(self.s.memory["b"], 43)

    def test_invalidating_one_alias_does_not_drop_a_shared_image(self):
        job = self.s._create(dict(goal="image"))
        store = FactStore(self.s, job)
        for i in (1, 2):
            store.publish(f"f{i}", {"frame_id": str(i)}, named(f"f{i}", "capture"), str(i))
            store.publish(f"q{i}", {"id": "shared"}, named(f"q{i}", "inspect_image", image=f"$f{i}.rgb"), str(i))
        self.s.pending_images[job["id"]] = [{"id": "shared"}]
        store.fail("f1")
        self.assertTrue(self.s.pending_images[job["id"]])
        store.fail("f2")
        self.assertFalse(self.s.pending_images[job["id"]])

    def test_overwrite_does_not_reissue_motion(self):
        steps = [alias("width", .02), named("jaw", "set_gripper_width", arm="left", width_m="$width"),
                 alias("width", .04)]
        r = self.s.run_task(dict(goal="gripper", steps=steps, verification=dict(id="present")))
        self.assertEqual(r.status, "SUCCEEDED", r.reason)
        self.assertEqual(len(r.actions), 1)
        self.assertEqual(self.log.load(r.job_id)["fact_nodes"]["jaw"]["status"], "frozen")

    def test_planning_index_only_condenses_unchanged_irrelevant_values(self):
        job = self.s._create(dict(goal="test"))
        long = dict(frame_id="a", payload="a"*5000)
        store = FactStore(self.s, job)
        store.publish("old", long, alias("old", long), "1", alias=True)
        history = dict(completed=[], remaining=[], previous=[], reference_outline=[])
        job["planned_fact_versions"] = planning_context.project(job, history)
        self.assertEqual(history["facts"]["old"], long)
        planning_context.project(job, history)
        self.assertTrue(history["facts"]["old"]["summary_only"])
        history["remaining"] = [alias("result", "$old.payload")]
        planning_context.project(job, history)
        self.assertEqual(history["facts"]["old"], long)
        store.fail("old")
        planning_context.project(job, history)
        self.assertEqual(history["removed_facts"], ["old"])
        self.assertNotIn("old", history["facts"])
