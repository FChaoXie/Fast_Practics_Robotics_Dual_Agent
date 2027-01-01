"""Human suggestions survive revisions without becoming physical evidence."""
from tests.replies import human_choice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.planner.advice import active_advice, record_search, search_hint, target_aliases
from harness.perception.models.learned_vision import register
from harness.planner.planning import JsonModel, ModelPlanner


class AdviceTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "journal.db"
        self.db = Journal(self.path)
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.cell.inventory.aliases.update(observer="left", operator="rear")

    def answer(self, text):
        job = self.db.load("test")
        self.assertTrue(self.db.advise("test", job["version"], job["question"], text))
        job = self.db.load("test")
        job.pop("advice")
        job["version"] += 1
        job["question"] = f"q{job['version']}"
        self.db.save(job)
        return job

    def waiting(self, goal="Install the RAM module"):
        self.db.create(dict(id="test", version=1, question="q1", cell="sim",
                            status="WAITING_INPUT", task=dict(goal=goal)))

    def test_matching_answer_survives_restart_and_replanning(self):
        ask = ModelPlanner(Mock(return_value=human_choice("Where is the target?")))
        result = ToolSession(self.cell, journal=self.db, planner=ask).run(
            dict(goal="Measure the RAM module", verification={"id": "measured"}), wait=False)
        text = "The RAM module is at the bottom-left corner of the motherboard. You can see it in the fixed camera. If it is hidden, try another viewpoint."
        self.assertFalse(self.db.advise(result.job_id, result.version, "wrong", "Upper right of the motherboard"))
        self.assertTrue(self.db.advise(result.job_id, result.version, result.question_id, text))
        self.assertFalse(self.db.advise(result.job_id, result.version, result.question_id, "Upper right of the motherboard"))
        db = Journal(self.path)
        self.addCleanup(db.close)
        model = Mock(side_effect=[{"probes": [], "steps": [{"tool": "capture"}, {"tool": "replan"}]},
                                  {"probes": [], "steps": [{"tool": "measure"}]}])
        session = ToolSession(self.cell, journal=db, planner=ModelPlanner(model, require_plan=False))
        out = session.follow(result.job_id, wait=False)
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(model.call_count, 2)
        for call in model.call_args_list:
            history = call.args[1]["history"]
            entry, = history["human_advice"]
            self.assertEqual(entry["text"], text)
            self.assertEqual(entry["id"], result.question_id)
            self.assertEqual(entry["search_hint"]["direction"], "lower_left")
            self.assertEqual(history["roles"], {"observer": "left", "operator": "rear"})
        self.assertIsNone(history["advice"])  # only the wake-up token is consumed
        self.assertFalse(out.actions)
        job = db.load(result.job_id)
        self.assertNotIn("human_advice", job["facts"])
        self.assertEqual(search_hint(job, "RAM stick", "fixed")["reference"], "computer motherboard")
        self.assertIsNone(search_hint(job, "RAM stick", "rear_wrist"))
        self.assertIsNone(search_hint(job, "DIMM memory slot", "fixed"))
        self.assertIsNone(search_hint(job, "computer motherboard", "fixed"))
        self.assertFalse(active_advice(session._create(dict(goal="New task"))))

    def test_camera_scoped_corrections_attempts_and_command_exclusion(self):
        self.waiting()
        job = self.answer("Lower left of the motherboard")
        hint = search_hint(job, "RAM module", "fixed")
        self.assertEqual(hint["aliases"], ["RAM module", "DIMM"])
        record_search(job, hint, dict(frame_id="a", camera="fixed", prompt="DIMM",
                                      roi_xyxy=[2, 4, 22, 39], gaps=["target_not_found"]))
        self.assertEqual(active_advice(job)[0]["status"], "unresolved")
        record_search(job, hint, dict(frame_id="b", camera="fixed", selected_index=0, gaps=[]))
        self.db.save(job)
        job = self.answer("In the rear wrist camera, the RAM module is at the lower right of the motherboard.")
        self.assertEqual(search_hint(job, "DIMM", "rear_wrist")["direction"], "lower_right")
        job = self.answer("Correction, the upper right of the motherboard.")
        # With no spent limit a bare /extend only reports status. It must leave
        # both the active question and the operator's camera guidance intact.
        self.assertTrue(self.db.advise("test", job["version"], job["question"], "/extend"))
        current = self.db.load("test")
        self.assertEqual(current["question"], job["question"])
        self.assertNotIn("advice", current)
        self.assertEqual(current["human_advice"], job["human_advice"])
        self.assertIn("Limits unchanged", current["budget_notice"])
        self.assertFalse(self.db.advise("test", job["version"], job["question"], "/extend 20 and move"))
        self.assertEqual(current, self.db.load("test"))
        for command in ("/retry", '/steps [{"tool":"capture"}]', '/verify {"id":"measured"}'):
            job = self.answer(command)
        self.assertEqual(len(active_advice(job)), 2)
        first, old, latest = job["human_advice"]
        self.assertEqual(first["attempts"], 2)
        self.assertEqual(first["status"], "applied")
        self.assertEqual(first["last_search"]["selected_index"], 0)
        self.assertEqual(old["replaced_by"], latest["id"])
        self.assertEqual(search_hint(job, "RAM", "rear_wrist")["direction"], "upper_right")
        self.assertEqual(search_hint(job, "RAM", "fixed")["direction"], "lower_left")
        job = self.answer("Move the observer arm to get a better view of the target.")
        self.assertEqual(len(active_advice(job)), 3)
        self.assertEqual(search_hint(job, "RAM", "fixed")["direction"], "lower_left")
        job = self.answer("In the fixed camera, the RAM module is not at the bottom-left corner of the motherboard.")
        self.assertIsNone(search_hint(job, "RAM", "fixed"))
        self.assertEqual(search_hint(job, "RAM", "rear_wrist")["direction"], "upper_right")

    def test_local_search_changes_after_reply_and_replan_sees_actual_crop(self):
        self._search_after_advice(fresh=False)

    def test_explicit_new_capture_after_human_moves_the_target(self):
        self._search_after_advice(fresh=True)

    def _search_after_advice(self, *, fresh):
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        rgb[64:148, 100:220, 1] = 255  # board
        rgb[160:166, 68:94, 0] = 255  # separate module
        calls = []

        def predict(view, prompt, threshold):
            image = view["rgb"]
            calls.append((prompt, image.shape, threshold))
            if prompt == "computer motherboard":
                return [image[:, :, 1] == 255], [.94]
            if prompt == "RAM module" and image.shape != rgb.shape:
                return [image[:, :, 0] == 255], [.61]
            return [], []

        self.cell.backend.call = Mock(side_effect=[dict(rgb=rgb, frame_id=key) for key in ("f1", "f2")])
        session = ToolSession(self.cell, journal=self.db, library=self.path.parent / "library")
        register(session.catalog, segmenter=predict)
        steps = [{"tool": "capture", "args": {"camera": "fixed"}},
                 {"tool": "segment", "as": "part", "args": {"frame": "$capture", "target": "RAM stick"}},
                 {"tool": "replan"}]
        task = dict(goal="Locate the RAM module next to the motherboard", steps=steps, budget={"local_retries": 0},
                    verification={"id": "equals", "value": "$mask_stats.bbox_px", "target": [68, 160, 26, 6]})
        first = session.run(task, advisor=None, wait=False)
        self.assertEqual(first.status, "WAITING_INPUT")
        self.assertIn("target_not_found", first.reason)
        reply = ("I moved the RAM module. Capture a fresh image. " if fresh else "") + "Lower left of the motherboard"
        self.assertTrue(self.db.advise(first.job_id, first.version, first.question_id, reply))
        revision = [dict(steps[0], step_id="new_photo_after_operator_move"), *steps[1:]] if fresh else steps
        model = Mock(side_effect=[dict(probes=[], steps=revision),
                                  dict(probes=[], steps=[{"tool": "mask_stats", "args": {"mask": "$part.masks.0"}}])])
        final = session.follow(first.job_id, advisor=ModelPlanner(model), wait=False)
        self.assertEqual(final.status, "SUCCEEDED", final.reason)
        self.assertFalse(final.actions)
        searches = [e for e in self.db.events(first.job_id) if e["kind"] == "sam3_search"]
        self.assertIsNone(searches[0]["roi_xyxy"])
        last = searches[-1]
        self.assertEqual(last["advice_id"], first.question_id)
        self.assertEqual(last["selected_index"], 0)
        self.assertEqual(last["frame_id"], "f2" if fresh else "f1")
        self.assertEqual(self.cell.backend.call.call_count, 2 if fresh else 1)
        self.assertEqual(last["camera"], "fixed")
        x1, y1, x2, y2 = last["roi_xyxy"]
        self.assertEqual(calls[-1], ("RAM module", (y2-y1, x2-x1, 3), .5))
        self.assertLess(x2-x1, rgb.shape[1])
        row, = model.call_args.args[1]["history"]["human_advice"]
        self.assertEqual(row["last_search"]["roi_xyxy"], last["roi_xyxy"])
        self.assertEqual(row["status"], "applied")

    def test_only_identification_conflicts_skip_unchanged_local_retries(self):
        for gap in ("reference_not_found", "reference_ambiguous", "reference_conflict",
                    "direction_conflict", "ambiguous_instance", "target_not_found"):
            with self.subTest(gap=gap):
                session = ToolSession(self.cell, journal=self.db)
                advisor = Mock(spec=["plan"])
                advisor.plan.return_value = human_choice("Try another viewpoint?")
                reader = Mock(return_value={"gaps": [gap]})
                session.catalog.register("identify")(reader)
                result = session.run(dict(goal="Find the target", steps=[dict(tool="identify")]),
                                     advisor=advisor, wait=False)
                self.assertEqual(result.status, "WAITING_INPUT")
                self.assertEqual(reader.call_count, 2 if gap == "target_not_found" else 1)
                advisor.plan.assert_called_once()

    def test_structured_hint_for_unseen_target_and_malformed_text(self):
        self.waiting("Find the metal strip")
        msg = dict(target="part", aliases=["metal strip"], camera="side",
                   reference="tray", direction="below")
        self.answer(json.dumps({"search_hint": msg}))
        self.answer('{"search_hint":{"target":4}}')
        job = self.answer("Switch to a different viewpoint")
        self.assertEqual(search_hint(job, "Metal Strip", "side")["reference"], "tray")
        self.assertIsNone(search_hint(job, "RAM module", "side"))
        self.assertFalse(target_aliases("DIMM slot"))
        self.assertFalse(target_aliases("RAM module slot"))
        self.assertFalse(target_aliases("memory socket"))
        self.assertEqual(target_aliases("RAM stick"), ["RAM module", "DIMM"])

    def test_exhausted_guided_search_goes_to_replanning(self):
        session = ToolSession(self.cell, journal=self.db)
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = human_choice("Please mark the target location")
        reader = Mock(return_value={"gaps": ["target_not_found"], "attempts": [{"purpose": "proposal"}]})
        session.catalog.register("identify")(reader)
        result = session.run(dict(goal="Find the target", steps=[dict(tool="identify")]), advisor=advisor, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        reader.assert_called_once()
        advisor.plan.assert_called_once()

    def test_image_policy_is_explicit_without_dashboard_or_hardware(self):
        self.cell.config["platform"] = "piper"  # still uses the synthetic backend
        for allow in (False, True):
            model = Mock(return_value={"probes": [], "steps": [{"tool": "measure"}]})
            session = ToolSession(self.cell, journal=self.db)
            task = dict(goal="Inspect", verification={"id": "measured"}, steps=[
                {"tool": "capture"}, {"tool": "inspect_image", "args": {"image": "$capture"}},
                {"tool": "replan"}])
            if not allow:
                task["constraints"] = {"allow_image_upload": False}
            result = session.run(task, advisor=ModelPlanner(model), wait=False)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            history = model.call_args.args[1]["history"]
            image = history["facts"]["inspect_image"]
            self.assertEqual(image["upload_status"], "queued" if allow else "withheld")
            self.assertEqual(history["image_upload_allowed"], allow)
            self.assertEqual(history["attached_image_ids"], [image["id"]] if allow else [])
            self.assertEqual(isinstance(JsonModel._content({"history": history}), list), allow)
            if not allow:
                self.assertTrue(history["images_withheld"])
                self.assertNotIn("inspect_image", history["completion"]["evidence"])
            self.assertFalse(session.pending_images)
