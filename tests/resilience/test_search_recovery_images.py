"""Verify the actual multimodal payload locally, with neither camera nor remote API."""
from tests.replies import human_choice
import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import cv2
import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.perception.models.learned_vision import register
from harness.planner.planning import ImagePayloadTooLarge, InvalidPlan, JsonModel, ModelPlanner
from tools import capture_sam3


class SearchImageTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.cell.config["allow_image_upload"] = read_cell("piper")[0]["allow_image_upload"]
        self.session = ToolSession(self.cell, journal=self.db, library=self.root/"library")
        self.predict = Mock(return_value=([], []))
        register(self.session.catalog, segmenter=self.predict)
        self.frame = dict(rgb=np.full((25, 39, 3), [0, 30, 255], np.uint8), frame_id="wrist-color-12",
                          camera="left_wrist", depth=np.ones((25, 39), dtype=np.float32))
        self.session.catalog.register("snapshot")(lambda: self.frame)
        self.model = Mock(return_value=human_choice("Please adjust the viewing direction"))
        self.task = dict(goal="Find the part", steps=[dict(tool="snapshot"),
                         dict(tool="segment", args=dict(frame="$snapshot", target="part"))],
                         budget={"local_retries": 0})

    def recover(self):
        outcome = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.assertEqual(outcome.status, "WAITING_INPUT", outcome.reason)
        self.model.assert_called_once()
        self.assertFalse(self.session.search_failures)
        self.assertFalse(outcome.actions)
        return self.model.call_args.args[1]["history"]

    def test_failed_segmentation_attaches_original_once_without_extra_request(self):
        history = self.recover()
        img, = history["images"]
        meta = history["sam3_failure_image"]
        self.assertEqual(meta["status"], "attached")
        self.assertEqual(history["attached_image_ids"], [meta["id"]])
        self.assertEqual(img["camera"], "left_wrist")
        self.assertEqual(img["frame_id"], self.frame["frame_id"])
        self.assertNotIn("depth", img)
        self.assertFalse(history["completion"]["evidence"])
        text, part = JsonModel._content({"history": history})
        data = base64.b64decode(part["image_url"]["url"].split(",")[1])
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(pixels[:, :, ::-1], self.frame["rgb"])
        self.assertNotIn("base64", text["text"])
        events = self.db.events(self.session.active_job_id)
        req, = [e for e in events if e["kind"] == "reasoning_request"]
        self.assertEqual(req["sam3_failure_image"], meta)
        self.assertNotIn("rgb", req["sam3_failure_image"])

    def test_explicit_false_keeps_raw_image_local(self):
        self.task["constraints"] = {"allow_image_upload": False}
        history = self.recover()
        self.assertEqual(history["sam3_failure_image"]["status"], "withheld")
        self.assertEqual(history["attached_image_ids"], [])
        self.assertNotIn("images", history)
        self.assertIsInstance(JsonModel._content({"history": history}), str)

    def test_duplicate_explicit_image_is_not_sent_twice(self):
        self.task["steps"].insert(1, dict(tool="inspect_image", args=dict(image="$snapshot")))
        history = self.recover()
        self.assertEqual(len(history["images"]), 1)
        self.assertEqual(history["sam3_failure_image"]["id"], history["facts"]["inspect_image"]["id"])

    def queue_views(self, count):
        self.frame["views"] = [np.full_like(self.frame["rgb"], i) for i in range(count)]
        self.task["steps"][1:1] = [
            {"tool": "inspect_image", "as": f"view{i}", "args": {"image": f"$snapshot.views.{i}"}}
            for i in range(count)
        ]

    def test_explicit_queue_accepts_many_unique_images_and_still_attaches_failure(self):
        self.queue_views(7)
        self.task["steps"].insert(-1, {"tool": "inspect_image", "as": "repeat",
                                       "args": {"image": "$snapshot.views.2"}})
        history = self.recover()
        self.assertEqual(len(history["images"]), 8)
        self.assertEqual(len(set(history["attached_image_ids"])), 8)
        self.assertEqual(history["facts"]["repeat"]["id"], history["facts"]["view2"]["id"])
        self.assertEqual(history["sam3_failure_image"]["id"], history["attached_image_ids"][-1])
        content = JsonModel._content({"history": history})
        self.assertEqual(len(content), 9)
        self.assertTrue(all(item["image_url"]["url"].startswith("data:image/png") for item in content[1:]))
        self.assertFalse(self.session.pending_images)

    def test_size_rejection_has_no_hidden_http_retry_or_loss_of_local_pixels(self):
        rgb = np.random.default_rng(7).integers(0, 256, (101, 141, 3), np.uint8)
        original = rgb.copy()
        history = dict(images=[dict(id="A", rgb=rgb, shape=list(rgb.shape))])
        context = dict(history=history)
        for status, payload, count_error in ((413, b"", False), (400, b"Too many images", True),
                                             (422, b"At most 6 images are allowed", True)):
            with patch("harness.planning.urlopen", side_effect=HTTPError(
                    "https://example.invalid", status, "private", {}, BytesIO(payload))) as send:
                with self.assertRaises(ImagePayloadTooLarge) as error:
                    JsonModel(api_key="offline")("test", context)
                self.assertEqual(error.exception.count_limit, count_error)
                self.assertEqual(error.exception.max_images, 6 if status == 422 else None)
                self.assertNotIn("private", str(error.exception))
                send.assert_called_once()
        history["image_batch"] = dict(compression="jpeg-high")
        part = JsonModel._content(context)[1]
        uri = part["image_url"]["url"]
        self.assertTrue(uri.startswith("data:image/jpeg;base64,"))
        compressed = np.frombuffer(base64.b64decode(uri.split(",")[1]), np.uint8)
        self.assertEqual(cv2.imdecode(compressed, cv2.IMREAD_COLOR).shape, original.shape)
        np.testing.assert_array_equal(rgb, original)

    def test_partial_batch_cannot_issue_actions_or_accept_an_empty_summary(self):
        self.model.side_effect = [
            dict(probes=[], image_summary="Images A and B show two surfaces.", steps=[dict(tool="move_l")]),
            dict(probes=[], steps=[dict(tool="move_l")]),
        ]
        planner = ModelPlanner(self.model)
        history = dict(image_batch=dict(partial=True))
        self.assertEqual(planner.plan({}, [], self.cell.inventory, history),
                         {"probes": [], "image_summary": "Images A and B show two surfaces."})
        with self.assertRaisesRegex(InvalidPlan, "image_summary"):
            planner.plan({}, [], self.cell.inventory, history)

    def test_large_payload_compresses_then_splits_and_delivers_failure_on_the_last_request(self):
        self.queue_views(5)
        self.task["budget"]["requests"] = 5
        self.model.side_effect = [
            ImagePayloadTooLarge(), ImagePayloadTooLarge(),
            dict(probes=[], image_summary="The first three views show the workbench.", steps=[dict(tool="move_l")]),
            human_choice("Please identify the target."),
        ]
        outcome = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.assertEqual(outcome.status, "WAITING_INPUT", outcome.reason)
        self.assertFalse(outcome.actions)
        histories = [call.args[1]["history"] for call in self.model.call_args_list]
        self.assertEqual([len(h["images"]) for h in histories], [6, 6, 3, 3])
        initial, retry, partial, last = histories
        self.assertEqual(retry["image_batch"]["compression"], "jpeg-high")
        self.assertTrue(partial["image_batch"]["partial"])
        self.assertEqual(partial["sam3_failure_image"]["status"], "pending")
        self.assertFalse(last["image_batch"]["partial"])
        self.assertEqual(last["sam3_failure_image"]["status"], "attached")
        self.assertEqual(last["image_batch"]["summaries"][0]["image_ids"], partial["attached_image_ids"])
        self.assertEqual(last["image_batch"]["summaries"][0]["summary"], "The first three views show the workbench.")
        self.assertEqual(partial["attached_image_ids"] + last["attached_image_ids"], initial["attached_image_ids"])
        self.assertEqual(last["progress"]["model_requests"], 4)
        self.assertFalse(self.session.pending_images)

    def test_rejected_image_batch_obeys_explicit_request_limit_and_preserves_pixels(self):
        self.queue_views(4)
        self.task["budget"]["requests"] = 1
        self.model.side_effect = ImagePayloadTooLarge(count_limit=True)
        outcome = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.model.assert_called_once()
        self.assertEqual(outcome.status, "WAITING_INPUT", outcome.reason)
        self.assertIn("requests budget", outcome.reason)
        self.assertEqual(len(self.session.pending_images[outcome.job_id]), 4)
        np.testing.assert_array_equal(self.session.search_failures[outcome.job_id]["rgb"], self.frame["rgb"])
        self.assertFalse(outcome.actions)

    def test_single_rejected_image_stops_after_compression_and_retains_the_original(self):
        self.task["budget"]["requests"] = 5
        self.model.side_effect = ImagePayloadTooLarge()
        outcome = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.assertEqual(outcome.status, "WAITING_INPUT", outcome.reason)
        self.assertIn("Image delivery failed", outcome.reason)
        self.assertEqual(self.model.call_count, 3)
        np.testing.assert_array_equal(self.session.search_failures[outcome.job_id]["rgb"], self.frame["rgb"])
        self.assertFalse(outcome.actions)

    def test_successful_local_retry_discards_failure_image_before_replan(self):
        self.task["budget"]["local_retries"] = 1
        self.task["steps"].append({"tool": "replan"})
        self.predict.side_effect = [([], []), ([np.ones((25,39), bool)], [.92])]
        history = self.recover()
        self.assertNotIn("images", history)
        self.assertNotIn("sam3_failure_image", history)

    def test_nested_find_object_miss_can_attach_its_own_exposure(self):
        self.session.catalog.handlers["capture_keyframe"] = Mock(return_value=self.frame)
        self.task["steps"] = [dict(tool="find_object", args=dict(target="part", camera="left_wrist"))]
        history = self.recover()
        self.assertEqual(history["sam3_failure_image"]["camera"], "left_wrist")
        self.assertEqual(history["sam3_failure_image"]["status"], "attached")

    def test_local_and_direct_never_request_a_model(self):
        self.session.planner_mode = "local"
        self.session.run(self.task, advisor=None, wait=False)
        self.session.call_tool("segment", frame=self.frame, target="part")
        self.assertFalse(self.session.search_failures)
        self.assertFalse(self.session.pending_images)
        self.model.assert_not_called()

    def test_snapshot_uses_only_left_camera_saves_input_even_on_miss(self):
        with patch.object(Workcell, "capture", return_value=self.frame) as capture, \
                patch("harness.learned_vision._predict", return_value=([], [])), \
                patch.dict("os.environ", HARNESS_SAVE_SAM3="1"):
            root, report = capture_sam3.capture(output=self.root)
        capture.assert_called_once_with("left_wrist", discard_buffer=True)
        self.assertEqual(report["gaps"], ["target_not_found"])
        self.assertTrue((root/"left_wrist.png").exists())
        self.assertTrue((root/"index.html").exists())
        with np.load(root/"frame.npz") as frame:
            np.testing.assert_array_equal(frame["rgb"], self.frame["rgb"])

    def test_multimethod_miss_supplies_regions_and_accepts_box_on_exact_uploaded_frame(self):
        self.frame["depth"][7:11, 5:31] = .7
        self.task["steps"][-1]["args"]["target"] = "RAM stick"
        self.task["verification"] = dict(id="equals", value="$retry.objects.0.bbox_px", target=[5, 7, 26, 4])

        def answer(_, context):
            history = context["history"]
            self.assertEqual(history["tool_request"]["tried"], ["segment", "discover_regions"])
            self.assertIn("create_tool", history["tool_request"]["available"])
            self.assertFalse(history["search_recovery"]["regions"]["identity_confirmed"])
            self.assertTrue(history["search_recovery"]["regions"]["candidates"])
            return dict(probes=[], steps=[dict(tool="segment", **{"as": "retry"}, args=dict(
                frame={"recovery_image_id": history["sam3_failure_image"]["id"]},
                target="RAM stick", box_xyxy=[4, 6, 32, 12]))])
        self.model.side_effect = answer

        def infer(frame, prompt, cutoff):
            if not frame.get("sam3_box_xyxy"):
                return [], []
            self.assertEqual(frame["sam3_box_xyxy"], (4, 6, 32, 12))
            self.assertNotIn("depth", frame)
            np.testing.assert_array_equal(frame["rgb"], self.frame["rgb"])
            mask = np.zeros((25, 39), bool)
            mask[7:11, 5:31] = True
            return [mask], [.93]

        self.predict.side_effect = infer
        result = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.model.assert_called_once()
        events = self.db.events(result.job_id)
        tools = [e["name"] for e in events if e["kind"] == "tool"]
        self.assertEqual(tools.count("discover_regions"), 1)
        self.assertEqual(tools.count("snapshot"), 1)
        self.assertEqual(tools.count("segment"), 2)
        self.assertFalse(self.session.retry_frames)
        self.assertFalse(result.actions)

    def test_generic_miss_switches_only_after_two_attempts_and_honors_budget(self):
        for allowed, expected in [(False, 0), (True, 1)]:
            self.model.reset_mock()
            self.task["budget"].update(local_retries=3, max_read_methods=3 if allowed else 1)
            h = self.recover()
            calls = [e for e in self.db.events(self.session.active_job_id) if e["kind"]=="tool"]
            self.assertEqual(sum(e["name"] == "segment" for e in calls), 2)
            self.assertEqual(sum(e["name"] == "discover_regions" for e in calls), expected)
            self.assertEqual(h["search_recovery"]["failed_searches"], 2)

    def test_common_target_id_survives_a_new_description_frame_and_plan(self):
        self.task["budget"]["replans"] = 2
        self.task["steps"][-1].update(target_id="bolt_7")
        self.task["steps"][-1]["args"]["target"] = "hex bolt"
        self.frame["depth"][7:11, 5:31] = .7
        self.session.catalog.register("next_view")(lambda: dict(self.frame, frame_id="next"))
        self.model.side_effect = [
            dict(probes=[], steps=[dict(tool="next_view"), dict(tool="segment", target_id="bolt_7",
                        args=dict(frame="$next_view", target="threaded metal fastener"))]),
            human_choice("Confirm the proposed region?")]
        outcome = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.assertFalse(outcome.actions)
        self.assertEqual(self.model.call_count, 2, outcome.reason)
        first, second = [call.args[1]["history"] for call in self.model.call_args_list]
        self.assertNotIn("search_recovery", first)
        self.assertEqual(second["search_recovery"]["failed_searches"], 2)
        self.assertEqual(second["search_recovery"]["frame_id"], "next")
        self.assertTrue(second["search_recovery"]["regions"]["candidates"])
        self.assertEqual(second["tool_request"]["target_id"], "bolt_7")
        self.assertEqual(second["tool_request"]["tried"], ["segment", "discover_regions"])

    def test_scope_separates_targets_views_and_actions_and_success_resets(self):
        job = self.session._create(dict(goal="Detect the nut"))
        def read(target_id="A", camera="fixed", scene="tray"):
            step = dict(tool="segment", target_id=target_id, scene=scene, args=dict(frame="$f", target="nut"))
            result, _ = self.session._run_step(job, step, dict(f=dict(self.frame, camera=camera)))
            return result.get("search_recovery")
        self.assertIsNone(read())
        self.assertIsNone(read("B"))
        self.assertIsNone(read(camera="side"))
        self.assertIsNone(read(scene="bin"))
        job["last_action_id"] = "changed"
        self.assertIsNone(read())
        self.assertEqual(read()["failed_searches"], 2)
        self.predict.return_value = [np.ones((25, 39), bool)], [.84]
        self.assertIsNone(read())
        self.predict.return_value = [], []
        self.assertIsNone(read())

    def test_colour_misses_reuse_rgbd_without_sam_or_claiming_identity(self):
        self.task["budget"]["local_retries"] = 2
        self.frame["depth"][7:11, 5:31] = .7
        self.task["steps"][-1] = dict(tool="measure_region", target_id="washer",
                                      args=dict(frame="$snapshot", lower=[150, 0, 0], upper=[255, 30, 30]))
        history = self.recover()
        self.predict.assert_not_called()
        self.assertEqual(history["tool_request"]["tried"], ["measure_region", "discover_regions"])
        self.assertEqual(history["tool_request"]["effect"], "measure_region")
        self.assertEqual(history["search_recovery"]["target_id"], "washer")
        self.assertEqual(history["failure"]["error"], "target_not_found")
        self.assertFalse(history["search_recovery"]["regions"]["identity_confirmed"])
        self.assertTrue(history["search_recovery"]["regions"]["candidates"])

    def test_pure_geometry_failure_requests_a_new_method(self):
        self.task["budget"]["local_retries"] = 2
        self.task["steps"] = [dict(tool="fit_line", args=dict(cloud=[[1, 2, 3]]))]
        history = self.recover()
        self.assertEqual(history["tool_request"]["tried"], ["fit_line"])
        self.assertIn("create_tool", history["tool_request"]["available"])
        self.assertNotIn("search_recovery", history)

    def test_planner_can_answer_a_request_by_creating_and_using_a_tool(self):
        self.session.catalog.register("old_span")(lambda samples: dict(gaps=["missing_span"]))
        self.task.update(steps=[dict(tool="old_span", args=dict(samples=[2, 5, 9]))],
                         budget=dict(local_retries=2),
                         verification=dict(id="equals", value="$span", target=7))
        def answer(_, context):
            history = context["history"]
            self.assertEqual(history["tool_request"]["tried"], ["old_span"])
            return dict(probes=[], steps=[
                dict(tool="create_tool", args=dict(name="new_span", expression=dict(op="sub", values=[
                    dict(op="max", values=["$args.samples"]), dict(op="min", values=["$args.samples"])]))),
                {"tool": "new_span", "as": "span", "args": history["failure"]["step"]["args"]}])
        self.model.side_effect = answer
        result = self.session.run(self.task, advisor=ModelPlanner(self.model), wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["span"], 7)
        self.assertFalse(result.actions)
        self.model.assert_called_once()

    def test_read_only_switch_preserves_camera_and_excludes_alias_and_write(self):
        catalog = self.session.catalog
        calls = []

        def record(method, ok=False):
            def read(camera):
                calls.append((method, camera))
                return dict(count=3, gaps=[] if ok else ["no_result"])
            return read
        catalog.register("original", "feature_candidates", observation=True)(record("original"))
        catalog.register("write", "feature_candidates", observation=True, writes=True)(record("write"))
        catalog.register("wrapper", "feature_candidates", observation=True,
                         dependencies=("original",))(record("wrapper"))
        catalog.register("incompatible", "feature_candidates", observation=True)(
            lambda camera, missing_required_input: {})
        catalog.register("other", "feature_candidates", observation=True)(record("other", True))
        task = dict(goal="Measure", steps=[dict(tool="original", args={"camera":"left_wrist"})],
                    verification=dict(id="equals", value="$original.count", target=3))
        result = self.session.run(task, advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(calls, [("original", "left_wrist")]*2 + [("other", "left_wrist")])
        self.assertFalse(any(e.get("method") == "incompatible" for e in self.db.events(result.job_id)))
        self.assertFalse(result.actions)

    def test_exhausted_reads_request_new_method_before_more_identical_retries(self):
        catalog = self.session.catalog
        for name in ("read_a", "read_b"):
            catalog.register(name, "empty_search", observation=True)(lambda camera: dict(gaps=["no_result"]))
        self.task.update(steps=[dict(tool="read_a", args=dict(camera="left_wrist"))],
                         budget=dict(local_retries=4))
        history = self.recover()
        self.assertEqual(history["tool_request"]["tried"], ["read_a", "read_b"])
        tools = [e["name"] for e in self.db.events(self.session.active_job_id) if e["kind"] == "tool"]
        self.assertEqual(tools, ["read_a", "read_a", "read_b"])
