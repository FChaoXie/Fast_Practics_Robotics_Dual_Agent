"""End-to-end supervision under feedback, camera failure and restricted sensing."""
from tests.replies import human_choice
from unittest import TestCase
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.operator.directives import active_policy, conflict
from harness.planner.planning import ModelPlanner
from harness.resilience.recovery import make_failure, repair_state, reserve_revision
from harness.runtime.execution import Invocation


def step(tool, key, **args):
    return {"tool": tool, "as": key, "args": args}


class ObservationResume(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        config, calibration = read_cell("sim")
        config["devices"].append(dict(id="rear_wrist", kind="camera", mounted_on="rear"))
        self.cell = Workcell(config, calibration)
        self.addCleanup(self.cell.backend.close)
        self.callback = Mock(return_value=None)
        self.session = ToolSession(self.cell, journal=self.log, on_pause=self.callback, experience_mode="off")
        self.cat = self.session.catalog

    def reply(self, result, text, model):
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, text))
        self.assertFalse(self.log.advise(result.job_id, result.version, result.question_id, text))
        return self.session.follow(result.job_id, wait=False, advisor=model)

    def test_repeated_question_after_reply_recovers_with_r_without_another_callback(self):
        for resolve in (True, False):
            with self.subTest(resolve=resolve):
                self.callback.reset_mock()
                question = human_choice("Which camera?", steps=[])
                answer = dict(probes=[], steps=[step("measure", "reading", camera="fixed")])
                model = Mock(side_effect=[question, human_choice("which camera ?"), answer if resolve else question])
                advisor = self.session.planner = ModelPlanner(model, require_plan=False)
                result = self.session.run(dict(goal="Measure", budget=dict(requests=5, human=1),
                                               verification=dict(id="measured")), wait=False)
                self.assertEqual(result.status, "WAITING_INPUT", result.reason)
                result = self.reply(result, "Use only camera fixed.", advisor)
                self.assertEqual(model.call_count, 3, result.reason)
                history = model.call_args.args[1]["history"]
                self.assertEqual(history["answered_question"]["answer"], "Use only camera fixed.")
                self.assertEqual(history["operator_tool_policy"]["allowed_cameras"], ["fixed"])
                self.assertEqual(history["progress"]["request_kind"], "repair")
                self.assertEqual(result.status, "SUCCEEDED" if resolve else "WAITING_INPUT", result.reason)
                self.assertEqual(self.log.load(result.job_id)["human"], 1)
                self.callback.assert_called_once()
                if not resolve:
                    again = self.session.follow(result.job_id, wait=False, wait_for_reply=True)
                    self.assertEqual(result.question_id, again.question_id)
                    self.callback.assert_called_once()
                self.assertFalse(result.actions)

    def test_camera_restriction_applies_to_defaults_frames_and_nested_reads(self):
        job = self.session._create(dict(goal="Inspect", constraints=dict(
            tool_policy=dict(disabled_cameras=["fixed"]))))
        job["human_advice"] = [dict(text="Use only camera left_wrist.", status="active")]
        self.assertIn("not permitted", conflict(self.cat, job, "measure_region",
                                               args={"frame": {"camera": "fixed"}}))
        with patch.object(self.cell, "capture") as capture:
            with self.assertRaisesRegex(ValueError, "operator_policy"):
                Invocation(self.session, job, "v1/0").invoke("capture_multi", {})
            with self.assertRaisesRegex(ValueError, "operator_policy"):
                Invocation(self.session, job, "v1/1").invoke("measure", dict(camera="fixed"))
            capture.assert_not_called()
        job["human_advice"].append(dict(text="Only use fixed camera.", status="active"))
        self.assertEqual(active_policy(self.cat, job), dict(allowed_cameras=["fixed"]))
        self.assertIsNone(conflict(self.cat, job, "capture", args=dict(camera="fixed")))

    def test_target_scope_survives_method_camera_symptom_and_restart(self):
        job = self.session._create(dict(goal="Locate", budget=dict(vision=2)))
        for i, name in enumerate(("segment", "find_object", "locate")):
            read = dict(step(name, "alias" + str(i), camera=("left_wrist", "rear_wrist", "fixed")[i]),
                        target_id="part")
            job["failure"] = make_failure(job, self.cat, read, ("target_not_found", "poor_depth", "occluded")[i], {})
            self.assertEqual(reserve_revision(job, self.cat), i < 2)
            self.log.save(job)
            job = self.log.load(job["id"])
        self.assertEqual(len(job["failure"]["attempted_reads"]), 3)
        other = dict(read, target_id="destination")
        failure = make_failure(job, self.cat, other, "occluded", {})
        self.assertEqual(repair_state(job, self.cat, failure)[0], dict(local=0, model=0))

    def test_all_cameras_fail_then_one_question_and_same_token_on_reattach(self):
        calls = []
        cameras = self.cell.inventory.candidates("camera")
        self.assertGreaterEqual(len(cameras), 3)
        outage = OSError("camera unavailable")

        def capture(ctx, camera, **kwargs):
            calls.append(camera)
            raise outage

        def request(index):
            return dict(probes=[], steps=[step("capture_keyframe", "frame", camera=cameras[index], save=False)])

        model = Mock(side_effect=[request(1), request(2), human_choice("Restore the camera feed.", steps=[])])
        with patch.dict(self.cat.handlers, capture_keyframe=capture):
            result = self.session.run(dict(goal="Locate", **request(0), budget=dict(human=1, requests=5)),
                                      advisor=ModelPlanner(model), wait=False)
        saved = self.log.load(result.job_id)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(calls, [cameras[0], *cameras[:3]], result.reason)
        self.assertEqual([r["camera"] for r in saved["failure"]["attempted_reads"]], cameras[:3])
        self.assertEqual(saved["main_rounds"], 0)
        self.assertEqual(saved["human"], 1)
        self.assertFalse(result.actions)
        self.assertEqual(result.question_id, self.session.follow(result.job_id, wait_for_reply=True,
                                                                wait=False).question_id)
        self.callback.assert_called_once()
        self.assertEqual(model.call_count, 3)

    def test_outage_keeps_proposals_and_same_exposure_for_independent_method(self):
        failing = Mock(side_effect=RuntimeError("segment unavailable"))
        revised = dict(probes=[], steps=[step("measure_region", "measurement", frame="$source")])
        advisor = Mock(return_value=revised)
        task = dict(goal="Locate", steps=[step("capture", "source", camera="fixed"),
                    dict(step("segment", "object", frame="$source", target="fixture"), target_id="fixture")],
                    verification=dict(id="measured"))
        with patch.dict(self.cat.handlers, segment=failing):
            result = self.session.run(task, advisor=ModelPlanner(advisor), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(failing.call_count, 1)
        history = advisor.call_args.args[1]["history"]
        self.assertEqual(history["search_recovery"]["reason"], "segment_unavailable")
        self.assertEqual(history["search_recovery"]["regions"]["frame_id"], result.facts["source"]["frame_id"])
        self.assertEqual(result.facts["measurement"]["frame_id"], result.facts["source"]["frame_id"])
        self.assertFalse(result.actions)
        self.callback.assert_not_called()
