"""Token accounting without loading a model, credentials or a vision service."""
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness.perception.models import sam3_prompt as prompts
from harness.perception.models import vision_service as wire
from harness.perception.models.learned_vision import register
from harness.registry.tools import build_catalog


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens
        return SimpleNamespace(ids=[0, *text.split(), 1])


class PromptBudget(TestCase):
    def setUp(self):
        fake = patch.object(prompts, "_tokenizer", return_value=(Tokenizer(), 32))
        fake.start()
        self.addCleanup(fake.stop)

    def test_untruncated_boundaries_and_no_silent_identifier_loss(self):
        for count in (31, 32):
            phrase = " ".join(["part"] * (count-2))
            self.assertEqual(prompts.short_prompt(phrase), (phrase, None))
        for count in (33, 51, 54):
            phrase = " ".join(["part"] * (count-2))
            with self.assertRaises(prompts.PromptTooLong) as caught:
                prompts.short_prompt(phrase)
            self.assertEqual((caught.exception.length, caught.exception.limit), (count, 32))
        for label in ("number 4", "socket B", "first slot"):
            suffix = "red block, " + "color " * 45 + label
            with self.assertRaises(prompts.PromptTooLong):
                prompts.short_prompt(suffix, boxed=True)

    def test_shortened_actual_inference_keeps_identity_and_box(self):
        frame = dict(rgb=np.zeros((16, 16, 3), np.uint8), frame_id="one", camera="fixed")
        calls = []

        def predict(op, data, text, threshold):
            calls.append((text, data.get("sam3_box_xyxy")))
            return [], []

        catalog = build_catalog()
        register(catalog, predictor=predict)
        for count in (33, 51, 54):
            target = "outer slot 4, " + " ".join(["black"] * (count-5))
            result = catalog.handlers["segment"](None, frame, target, box_xyxy=[1, 2, 14, 15])
            self.assertEqual(result["target"], target)
            self.assertEqual(result["prompt"], "outer slot 4")
            self.assertEqual(calls[-1], ("outer slot 4", (1, 2, 14, 15)))
            self.assertEqual(result["prompt_budget"]["original_tokens"], count)
        # No box. Only redundant articles may be removed in this example.
        text = "the " * 40 + "outer slot 4"
        result = catalog.handlers["segment"](None, frame, text)
        self.assertEqual(calls[-1], ("outer slot 4", None))
        self.assertEqual(result["attempts"][0]["prompt"], "outer slot 4")

    def test_rejected_input_is_not_a_search_failure_or_empty_mask(self):
        catalog = build_catalog()
        predict = Mock()
        register(catalog, predictor=predict)
        frame = dict(rgb=np.zeros((16, 16, 3), np.uint8), camera="fixed")
        with self.assertRaises(prompts.PromptTooLong):
            catalog.handlers["segment"](None, frame, "bad " * 50)
        predict.assert_not_called()

    def test_transport_preserves_typed_length_and_attempts(self):
        # Both the managed worker and the local server use these two functions.
        payload = BytesIO()
        stream = Mock()
        stream.sendall.side_effect = payload.write
        stream.recv_into.side_effect = payload.readinto
        problem = prompts.PromptTooLong(51, 32, [dict(prompt="example", tokens=33)])
        wire._send_error(stream, problem)
        payload.seek(0)
        with self.assertRaises(prompts.PromptTooLong) as caught:
            wire._header(stream)
        self.assertEqual(caught.exception.attempts, problem.attempts)
        self.assertEqual(caught.exception.length, 51)
        self.assertEqual(caught.exception.limit, 32)
