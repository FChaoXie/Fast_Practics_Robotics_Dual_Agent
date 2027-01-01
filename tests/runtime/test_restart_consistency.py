"""Offline restart and dispatch races. Every journal and device is a private fixture."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.perception.active_view import Stages
from harness.planner import planning_context
from harness.runtime import plan_guard
from harness.runtime.execution import Invocation
from harness.runtime.fact_store import FactStore, StaleReference, begin_run, bind_plan
from harness.runtime.journal import StaleCheckpoint, encode
from harness.runtime.observations import current


def read(key="slot"):
    return {"tool": "read_target", "as": key, "target_id": "fixture", "feature": "position", "args": {}}


def alias(name, value):
    return dict(tool="remember", args=dict(name=name, value=value))


def sample(x, instance="part", reference="base"):
    return dict(x=x, instance_id=instance, reference_frame=reference)


class RestartConsistency(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.library = Path(root.name) / "library"
        self.path = Path(root.name) / "test.sqlite3"
        self.log = Journal(self.path)
        self.addCleanup(self.log.close)
        self.sensor = Mock(return_value=sample(.08))
        self.preview = Mock(return_value=dict(reachable=True))
        self.s = self.session()
        self.job = self.s._create(dict(goal="Offline consistency check", verification=dict(id="present")))
        self.store = FactStore(self.s, self.job)

    def session(self):
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        obj = ToolSession(cell, journal=self.log, library=self.library, experience_mode="off")
        obj.catalog.register("read_target", context=True, observation=True)(lambda ctx: self.sensor())
        obj.catalog.register("make_hover")(lambda x: [x] * 6)
        obj.catalog.register("test_preview", context=True, observation=True)(lambda ctx, q: self.preview(q))
        return obj

    def series(self):
        for n in range(1, 8):
            self.store.publish("slot", sample(n / 100), read(), "v1/0")
        self.store.publish("x", .07, alias("x", "$slot.x"), "v1/1", alias=True)
        hover = dict(tool="make_hover", args=dict(x="$x"))
        check = dict(tool="test_preview", args=dict(q="$hover"))
        self.store.publish("hover", [.07] * 6, hover, "v1/2")
        self.store.publish("preview", dict(reachable=True), check, "v1/3")
        step = dict(tool="move_j", args=dict(arm="left", q_rad="$hover"), when_true="$preview.reachable")
        self.job.update(version=1, steps=[read(), alias("x", "$slot.x"), hover, check, step], position=4)
        self.s._checkpoint(self.job)
        return step

    def reopen(self):
        new = self.session()
        job = self.log.load(self.job["id"])
        self.assertTrue(begin_run(new, job))
        self.assertFalse(begin_run(new, job))
        return new, job, FactStore(new, job)

    def test_new_epoch_rebuilds_numeric_chain_and_dispatches_once(self):
        self.series()
        later = self.session()
        result = later.resume(self.job["id"])
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        job = self.log.load(result.job_id)
        self.assertEqual(job["run_epoch"], 2)
        self.assertEqual(job["fact_versions"]["slot"], 8)
        self.assertEqual(job["fact_nodes"]["preview"]["deps"], {"hover": 2})
        self.sensor.assert_called_once_with()
        self.preview.assert_called_once_with([.08] * 6)
        action, = result.actions
        self.assertEqual(action["intent"]["args"]["q_rad"], [.08] * 6)
        self.assertEqual(action["intent"]["input_versions"], dict(slot=8, x=2, hover=2, preview=2))
        self.assertEqual(len(later.resume(result.job_id).actions), 1)
        self.assertEqual(len(later.cell.backend.writes), 1)

    def test_history_cannot_restore_an_old_preview_or_quantity(self):
        step = self.series()
        new, job, live = self.reopen()
        self.assertFalse(current(job, "slot"))
        self.assertTrue(current(job, "slot", purpose="history"))
        self.assertEqual(live.ensure("slot", purpose="history"), sample(.07))
        self.assertFalse(set(("slot", "x", "hover", "preview")).intersection(live.facts))
        history = dict(completed=[], remaining=[step])
        planning_context.project(job, history, session=new)
        self.assertFalse(history["facts"])
        self.assertNotIn("value", history["historical_facts"]["hover"])
        live.publish("slot", sample(.08), read(), "v2/0")
        self.assertEqual(live.facts["hover"], [.08] * 6)
        self.assertNotIn("preview", live.facts)
        self.preview.assert_not_called()
        live.prepare(step)
        self.preview.assert_called_once_with([.08] * 6)
        self.sensor.assert_not_called()

    def test_old_frames_are_reviewable_but_never_current_after_restart(self):
        step = dict(tool="capture_keyframe", args=dict(camera="fixed", save=True))
        frame, error = self.s._run_step(self.job, step, {}, "v1/0")
        self.assertFalse(error)
        self.store.publish("f", frame, step, "v1/0")
        self.s._checkpoint(self.job)
        new, job, live = self.reopen()
        archived = live.ensure("f", purpose="history")
        self.assertTrue(archived["historical"])
        np.testing.assert_array_equal(archived["depth"], frame["depth"])
        self.assertNotIn("f", live.facts)
        self.assertNotIn("fixed", new._latest_exposures)
        live.ensure("f")
        self.assertNotEqual(live.facts["f"]["frame_id"], frame["frame_id"])
        self.assertEqual(job["captures"], 2)

    def test_changed_instance_or_reference_requires_rebinding(self):
        step = self.series()
        direct, = bind_plan([dict(step, args=dict(q_rad="$slot.x"))], self.job)
        for value in (sample(.12, instance="other"), sample(.11, reference="other")):
            self.store.publish("slot", value, read(), "v2/0")
            self.assertNotIn("hover", self.store.facts)
            with self.assertRaisesRegex(StaleReference, "target_identity_changed"):
                self.store.ensure("hover")
            with self.assertRaisesRegex(StaleReference, "target_identity_changed"):
                self.store.prepare(direct)

    def test_acceptance_and_motion_history_follow_only_the_original_identity(self):
        rule = self.job["task"]["verification"] = dict(id="equals", value="$slot.x", target=.08)
        self.series()
        self.store.publish("slot", sample(.08), read(), "v2/0")
        self.assertEqual(self.store.verification_rule(rule), rule)
        history = dict(completed=[], remaining=[], last_motion_preview=dict(path="v1/3", reachable=True))
        planning_context.project(self.job, history, session=self.s)
        self.assertNotIn("last_motion_preview", history)
        self.store.publish("slot", sample(.08, instance="other"), read(), "v2/1")
        with self.assertRaisesRegex(StaleReference, "target_identity_changed"):
            self.store.verification_rule(rule)

    def test_renamed_slot_rebinds_aliases_and_preserves_independent_samples(self):
        self.series()
        self.store.publish("sample", sample(.01), dict(read("sample"), sample_id="independent"), "sample")
        self.store.begin_refresh("replacement", read("replacement"))
        self.assertFalse(current(self.log.load(self.job["id"]), "slot"))
        self.store.publish("replacement", sample(.09), read("replacement"), "v2/0")
        self.assertEqual(self.store.facts["slot"]["x"], .09)
        self.assertEqual(self.store.facts["hover"], [.09] * 6)
        self.assertEqual(self.store.facts["sample"]["x"], .01)
        self.assertEqual(self.job["fact_nodes"]["slot"]["deps"], {"replacement": 1})

    def test_legacy_numeric_inputs_are_archived_and_static_data_survives(self):
        self.series()
        self.store.publish("constant", 42, alias("constant", 42), "cfg", alias=True)
        self.job.pop("run_epoch")
        self.job.pop("checkpoint_version")
        for row in self.job["fact_nodes"].values():
            row.pop("run_epoch", None)
        with self.log.db:
            self.log.db.execute("UPDATE jobs SET document=? WHERE id=?", (encode(self.job), self.job["id"]))
        new, job, live = self.reopen()
        self.assertTrue(current(job, "constant"))
        self.assertFalse(current(job, "slot"))
        self.assertNotIn("hover", live.facts)
        live.prepare(self.job["steps"][-1])
        self.assertEqual(live.facts["hover"], [.08] * 6)

    def test_when_refresh_is_interrupted_no_alias_or_old_value_returns(self):
        self.series()
        self.store.begin_refresh("slot", read())
        new, job, live = self.reopen()
        for key in ("slot", "hover", "preview"):
            self.assertNotIn(key, job["facts"])
            with self.assertRaisesRegex(StaleReference, "unavailable_input"):
                live.ensure(key)
        self.assertFalse(self.log.actions(job["id"]))

    def test_failed_measurement_and_failed_preview_never_fall_back(self):
        self.series()
        self.sensor.return_value = dict(gaps=["missing_depth"])
        self.assertFalse(self.session().resume(self.job["id"]).actions)
        self.sensor.return_value = sample(.08)
        self.preview.return_value = dict(reachable=False)
        obj, job, live = self.reopen()
        live.publish("slot", sample(.08), read(), "v2/0")
        obj._checkpoint(job)
        result = obj.resume(job["id"])
        self.assertFalse(result.actions)
        self.assertFalse(result.facts["preview"]["reachable"])

    def test_literal_and_late_reply_cannot_move_after_root_changes(self):
        step = self.series()
        literal = dict(tool="make_hover", args=dict(x=.07), depends_on=["$slot"])
        self.store.publish("copied", [.07] * 6, literal, "copy")
        self.store.publish("slot", sample(.08), read(), "v2/0")
        self.assertNotIn("copied", self.store.facts)
        with self.assertRaisesRegex(StaleReference, "stale_literal"):
            self.store.ensure("copied")
        self.s._checkpoint(self.job)
        old_job = deepcopy(self.job)
        new, job, live = self.reopen()
        with self.assertRaises(StaleCheckpoint):
            self.log.assert_current(old_job)
        with self.assertRaises(StaleCheckpoint):
            self.log.save(old_job)
        send = Mock()
        with self.assertRaises(StaleCheckpoint):
            self.log.submit(job["cell"], job["id"], "new", {}, send, checkpoint=old_job)
        send.assert_not_called()
        self.assertFalse(self.log.actions(job["id"]))

    def test_older_checkpoint_in_same_run_cannot_replace_advice(self):
        job = self.job
        job.update(status="WAITING_INPUT", question="q", reason="Need direction")
        self.log.save(job)
        self.assertTrue(self.log.advise(job["id"], job["version"], "q", "Use the permitted view."))
        with self.assertRaises(StaleCheckpoint):
            self.log.save(job)
        self.assertEqual(self.log.load(job["id"])["advice"], "Use the permitted view.")

    def test_waiting_only_does_not_start_an_execution_epoch(self):
        job = self.job
        job.update(status="WAITING_INPUT", question="q", reason="Need direction", clarification="Need direction")
        self.log.save(job)
        saved = self.log.load(job["id"])
        result = self.session().follow(job["id"], wait_for_reply=True, wait=False, advisor=None)
        self.assertEqual(result.question_id, "q")
        self.assertEqual(self.log.load(job["id"]), saved)
        self.assertFalse(result.actions)

    def test_restart_reissues_only_the_missing_feature_request(self):
        self.series()
        old = dict(request_id="earlier", run_epoch=1, phase="orientation", target_id="fixture",
                   instance_id="part", feature="notch", missing_features=["notch"], count=3,
                   located=True, evidence=["center"], frames=["old"], rejections=[dict(point=[.07] * 3)])
        self.job.update(phase="orientation", pending_probe_request=old, probe_guidance=old,
                        phase_contract=dict(phase="orientation", target_id="fixture",
                                            required_features=["notch", "center"]),
                        probes=[dict(tool="probe_view", args=dict(T_base_camera=np.eye(4).tolist()))],
                        feature_progress={"slot": dict(old, satisfied=True)}, attempted_probes=["p1"])
        self.s._checkpoint(self.job)
        new, job, live = self.reopen()
        saved = self.log.load(job["id"])
        for field in ("pending_probe_request", "probes", "probe_guidance"):
            self.assertNotIn(field, saved)
        request = saved["viewpoint_request"]
        self.assertNotEqual(request["request_id"], "earlier")
        self.assertEqual(request["run_epoch"], saved["run_epoch"])
        self.assertEqual(request["instance_id"], "part")
        self.assertEqual(request["missing_features"], ["center", "notch"])
        self.assertFalse(request["located"] or request["frames"] or request["evidence"])
        self.assertNotIn("rejections", request)
        self.assertEqual(saved["attempted_probes"], ["p1"])
        self.assertEqual(saved["feature_progress"]["slot"]["count"], 3)
        self.assertFalse(saved["feature_progress"]["slot"]["satisfied"])
        self.assertFalse(new.cell.backend.writes)

    def test_intervening_motion_invalidates_symbolic_inputs_before_preparation(self):
        step = self.series()
        self.log.submit(self.job["cell"], "peer", "v1/0", {}, lambda: dict(state="COMPLETED"))
        with self.assertRaisesRegex(StaleReference, "stale_action_input"):
            with plan_guard.prepared(self.s, self.job, step):
                self.fail("stale target reached execution")
        self.assertFalse(self.s.cell.backend.writes)

    def test_frame_replacement_keeps_instance_handle_but_drops_its_pixel_box(self):
        token = dict(instance_id="part", target="notch")
        self.job["visual_instances"] = {"part": dict(target="notch", calibration=self.s.cell.revision)}
        frame = dict(tool="capture", args=dict(camera="fixed"))
        self.store.publish("image", dict(frame_id="first"), frame, "v1/0")
        segment = dict(tool="segment", args=dict(frame="$image", target="notch", box_xyxy=[1, 2, 8, 9]))
        self.store.publish("selection", dict(instance_ref=token, box_xyxy=[1, 2, 8, 9]), segment, "v1/1")
        self.store.publish("image", dict(frame_id="next"), frame, "v1/2")
        step = dict(tool="probe_grasp", args=dict(target="$selection.instance_ref"))
        self.store.prepare(step)
        self.assertEqual(self.job["facts"]["selection"], dict(instance_ref=token))
        with self.assertRaisesRegex(StaleReference, "box_frame_changed"):
            self.store.ensure("selection")

    def test_legacy_model_pose_without_a_binding_needs_a_new_plan(self):
        self.series()
        self.job["plan_source"] = "model"
        self.s._checkpoint(self.job)
        new, job, live = self.reopen()
        step = dict(tool="move_j", args=dict(q_rad=[.07] * 6))
        with self.assertRaisesRegex(StaleReference, "legacy geometry"):
            plan_guard.check_inputs(new, job, step)
        self.assertFalse(new.cell.backend.writes)

    def test_late_receipt_is_recorded_independently_of_the_losing_checkpoint(self):
        self.series()
        def send():
            self.reopen()
            return dict(state="COMPLETED")
        receipt = self.log.submit(self.job["cell"], self.job["id"], "v1/4",
                                  dict(operation="move_j"), send, checkpoint=self.job)
        self.assertEqual(receipt.state, "COMPLETED")
        self.assertEqual(self.log.actions(self.job["id"])[0]["id"], receipt.action_id)
        with self.assertRaises(StaleCheckpoint):
            self.log.save(self.job)

    def test_another_job_finishing_during_preparation_blocks_dispatch(self):
        step = self.series()
        with plan_guard.prepared(self.s, self.job, step):
            self.log.submit(self.job["cell"], "peer", "v1/0", {}, lambda: dict(state="COMPLETED"))
            with self.assertRaisesRegex(ValueError, "stale_action_input"):
                Invocation(self.s, self.job, "v1/4").submit("left", "move_j", dict(q_rad=[.07] * 6))
        self.assertFalse(self.log.actions(self.job["id"]))
        self.assertFalse(self.s.cell.backend.writes)

    def test_cached_unsent_stage_refreshes_while_sent_baseline_is_kept(self):
        self.series()
        stage = Stages(Invocation(self.s, self.job, "v1/4"))
        stage.once("estimate", lambda: sample(.07))
        stage.before("origin", "carry", lambda: sample(.07))
        self.log.submit(self.job["cell"], self.job["id"], "v1/4.carry.1", {}, lambda: dict(state="COMPLETED"))
        new, job, live = self.reopen()
        stage = Stages(Invocation(new, job, "v1/4"))
        self.assertEqual(stage.once("estimate", lambda: sample(.08)), sample(.08))
        self.assertEqual(stage.before("origin", "carry", lambda: self.fail("baseline replaced")), sample(.07))
