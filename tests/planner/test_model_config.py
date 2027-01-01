"""Model tests always use an isolated key file and a mock network transport."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np

from harness.planner.planning import JsonModel, english_prompt


class ModelConfig(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "apikey.txt"
        settings = patch.dict(os.environ, {}, clear=True)
        root = patch("harness.planning.ROOT", self.file.parent)
        transport = patch("harness.planning.urlopen")
        for context in (settings, root, transport):
            self.addCleanup(context.stop)
        settings.start()
        root.start()
        self.send = transport.start()
        self.send.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": '{"steps":[]}'}}], "usage": {"total_tokens": 17}
        }).encode()

    def request(self, model):
        self.assertEqual(model("Return JSON", {}), {"steps": []})
        return self.send.call_args.args[0]

    def test_transport_sets_language_once_without_rewriting_history_or_calling_again(self):
        model = JsonModel(api_key="dummy-key")
        context = {"history": {"advice": "Mesurer le cylindre", "target_id": "AX_07"}}
        for prompt in ("Diagnose the pending action.", english_prompt("Review the goal.")):
            self.send.reset_mock()
            model(prompt, context)
            self.send.assert_called_once()
            system, user = json.loads(self.send.call_args.args[0].data)["messages"]
            self.assertEqual(system["role"], "system")
            self.assertEqual(system["content"].count("English only"), 1)
            self.assertIn(prompt, system["content"])
            self.assertEqual(json.loads(user["content"]), context)

    def test_r_transport_declares_probes_on_both_reply_modes(self):
        from harness.planner.probe_contract import PLANNING, READ_ONLY
        for instruction in (PLANNING, READ_ONLY):
            JsonModel(api_key="dummy")(english_prompt(instruction), {})
            payload = json.loads(self.send.call_args.args[0].data)
            schema = payload["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["required"], ["probes"])
            self.assertEqual(schema["properties"]["probes"]["type"], "array")

    def test_default_reads_file_only_at_call_time(self):
        model = JsonModel()
        self.file.write_text("  file-example\n", encoding="utf-8-sig")
        req = self.request(model)
        self.assertEqual(req.full_url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(req.unredirected_hdrs["Authorization"], "Bearer file-example")
        self.assertNotIn("Authorization", req.headers)
        self.assertNotIn(b"file-example", req.data)
        payload = json.loads(req.data)
        self.assertEqual(payload["model"], "gpt-6.3-astra")
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertFalse(payload["store"])
        self.assertEqual(model.usage["total_tokens"], 17)
        self.file.write_text("rotated", encoding="utf-8")
        self.assertEqual(self.request(model).get_header("Authorization"), "Bearer rotated")

    def test_missing_file_does_not_affect_construction(self):
        model = JsonModel()
        with self.assertRaisesRegex(RuntimeError, "apikey.txt"):
            model("Return JSON", {})
        self.send.assert_not_called()

    def test_teamorouter_astra_high_for_text_and_images(self):
        endpoint = "https://api.teamorouter.com/v1/chat/completions"
        os.environ.update(HARNESS_ENDPOINT=endpoint, HARNESS_MODEL="gpt-6.3-astra",
                          HARNESS_API_KEY="router-example")
        image = {"rgb": np.zeros((2, 2, 3), dtype=np.uint8)}
        for context in ({}, {"history": {"images": [image]}}):
            with self.subTest(images=bool(context)):
                self.send.reset_mock()
                model = JsonModel()
                self.assertEqual(model("Return JSON", context), {"steps": []})
                self.send.assert_called_once()
                req = self.send.call_args.args[0]
                self.assertEqual(req.full_url, endpoint)
                self.assertEqual(req.get_header("Authorization"), "Bearer router-example")
                payload = json.loads(req.data)
                self.assertEqual(payload["model"], "gpt-6.3-astra")
                self.assertEqual(payload.get("reasoning_effort"), "high")
                self.assertNotIn("store", payload)
                self.assertNotIn("response_format", payload)

    def test_teamorouter_effort_does_not_change_credentials_or_other_routes(self):
        endpoint = "https://api.teamorouter.com/v1/chat/completions"
        self.file.write_text("file-example", encoding="utf-8")
        os.environ["OPENAI_API_KEY"] = "official-example"
        req = self.request(JsonModel(endpoint=endpoint + "/"))
        self.assertIsNone(req.get_header("Authorization"))
        self.assertEqual(json.loads(req.data).get("reasoning_effort"), "high")
        other = self.request(JsonModel(endpoint=endpoint, model="alternative"))
        self.assertNotIn("reasoning_effort", json.loads(other.data))

    def test_overrides(self):
        self.file.write_text("file-example", encoding="utf-8")
        os.environ.update(OPENAI_API_KEY="env-example", HARNESS_MODEL="alternative")
        req = self.request(JsonModel())
        self.assertEqual(req.get_header("Authorization"), "Bearer env-example")
        self.assertEqual(json.loads(req.data)["model"], "alternative")
        self.assertNotIn("reasoning_effort", json.loads(req.data))
        os.environ["HARNESS_API_KEY"] = "harness-example"
        self.assertEqual(JsonModel().api_key, "harness-example")
        self.assertEqual(JsonModel(api_key="explicit").api_key, "explicit")

    def test_custom_endpoint_uses_only_its_own_credentials(self):
        os.environ["HARNESS_ENDPOINT"] = "https://api.openai.com.example.invalid/v1/chat/completions"
        self.file.write_text("file-example", encoding="utf-8")
        model = JsonModel()
        self.assertIsNone(self.request(model).get_header("Authorization"))
        os.environ["OPENAI_API_KEY"] = "env-example"
        req = self.request(model)
        self.assertEqual(req.full_url, os.environ["HARNESS_ENDPOINT"])
        self.assertIsNone(req.get_header("Authorization"))
        self.assertNotIn("store", json.loads(req.data))
        self.assertNotIn("reasoning_effort", json.loads(req.data))
        os.environ["HARNESS_API_KEY"] = "custom-example"
        self.assertEqual(self.request(model).get_header("Authorization"), "Bearer custom-example")

    def test_errors_do_not_leak_request_or_response_data(self):
        model = JsonModel(api_key="dummy-key")
        self.request(model)
        for exc in (HTTPError("url", 401, "dummy-key", {}, None),
                    URLError("dummy-key"), ValueError("dummy-key")):
            self.send.side_effect = exc
            with self.assertRaises(RuntimeError) as error:
                model("Return JSON", {})
            self.assertNotIn("dummy-key", str(error.exception))
            self.assertIsNone(model.usage)

    def test_private_file_and_official_only_read_check(self):
        from harness.analysis.diagnostics import model_access
        private = self.file.parent / "private"
        private.write_text("private-file-value")
        os.environ["HARNESS_API_KEY_FILE"] = str(private)
        model = JsonModel()
        self.assertEqual(model.api_key, "private-file-value")
        with patch("harness.diagnostics.urlopen") as send:
            send.return_value.__enter__.return_value.read.return_value = json.dumps({"id":model.model}).encode()
            self.assertEqual(model_access(model), "accessible")
            req = send.call_args.args[0]
            self.assertIsNone(req.data)
            self.assertEqual(req.get_method(), "GET")
            self.assertNotIn("Authorization", req.headers)
            self.assertIsNone(JsonModel(endpoint="https://example.invalid").api_key)
            model_access(JsonModel(endpoint="https://example.invalid"))
            self.assertEqual(send.call_count, 1)

    def test_retry_only_transient_connections(self):
        import ssl
        self.file.write_text("dummy-key")
        self.send.side_effect = [URLError(ConnectionResetError("test")), self.send.return_value]
        with patch("harness.planning.time.sleep"):
            self.request(JsonModel())
        self.assertEqual(self.send.call_count, 2)
        self.send.reset_mock()
        self.send.side_effect = URLError(ssl.SSLCertVerificationError("fail"))
        with self.assertRaises(RuntimeError):
            JsonModel()("json", {})
        self.assertEqual(self.send.call_count, 1)
