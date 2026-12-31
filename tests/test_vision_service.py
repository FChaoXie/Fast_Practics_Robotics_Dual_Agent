"""No weights, hardware or listening ports. Exercise both protocol endpoints in memory."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cached_property
from io import BytesIO
import os
from pathlib import Path
import signal
import struct
import sys
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from harness import build_catalog
from harness import learned_vision as vision
from harness import vision_service as service
from tools import vision_server


def sample(value=1):
    return {
        "rgb": np.full((3, 5, 3), value, dtype=np.uint8),
        "depth": np.full((3, 5), .5, dtype=np.float32),
        "K": np.eye(3, dtype=np.float32),
        "private": "not a model input",
    }


class ModelRegistration(TestCase):
    def setUp(self):
        vision._predictors.cache_clear()
        self.addCleanup(vision._predictors.cache_clear)
        ctx = patch.dict(os.environ, HARNESS_VISION_SERVICE="off")
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_lazy_single_load_across_concurrent_catalogs_without_sharing_frames(self):
        loads = []
        calls = []

        class Segment:
            @cached_property
            def components(self):
                loads.append("sam3")
                return None, SimpleNamespace(device="cpu")

            def __call__(self, frame, target, threshold):
                _ = self.components
                calls.append("segment")
                return (frame["rgb"][None, :, :, 0] > 0), [.9]

        class Depth:
            @cached_property
            def model(self):
                loads.append("lingbot-depth")
                return SimpleNamespace(device="cpu")

            def __call__(self, frame):
                _ = self.model
                calls.append("depth")
                return frame["depth"] + frame["rgb"][:, :, 0]

        def run_one(entry):
            i, catalog = entry
            frame = sample(i)
            catalog.handlers["segment"](None, frame=frame, target="item")
            depth = catalog.handlers["depth"](None, frame=frame)
            return depth["depth"][0, 0]

        with patch.object(vision, "Sam3", Segment), patch.object(vision, "LingBotDepth", Depth):
            items = [build_catalog() for _ in range(4)]
            self.assertFalse(loads)
            with ThreadPoolExecutor(4) as pool:
                depths = list(pool.map(run_one, enumerate(items, 1)))
            self.assertEqual(depths, [1.5, 2.5, 3.5, 4.5])
            self.assertCountEqual(calls, ["segment", "depth"] * 4)
            self.assertEqual(vision.predict_local("load"), {"sam3": "cpu", "lingbot-depth": "cpu"})
            self.assertEqual(loads, ["sam3", "lingbot-depth"])
            with patch.dict(os.environ, HARNESS_MODEL_ROOT="/different"):
                vision.predict_local("load")
                self.assertEqual(len(loads), 4)

    def test_model_service_dispatch_and_error_do_not_allocate_local_copy(self):
        with patch.object(service, "request") as client, patch.object(vision, "predict_local") as local:
            os.environ["HARNESS_VISION_SERVICE"] = "required"
            frame = sample()
            client.return_value = None
            with self.assertRaisesRegex(RuntimeError, "vision_server"):
                vision._predict("depth", frame)
            local.assert_not_called()
            os.environ["HARNESS_VISION_SERVICE"] = "auto"
            client.side_effect = RuntimeError("resident prediction failed")
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                vision._predict("depth", frame)
            local.assert_not_called()
            client.side_effect = None
            vision._predict("depth", frame)
            local.assert_called_once()

    def test_socket_creation_denied_respects_service_mode(self):
        with patch.object(service.socket, "socket", side_effect=PermissionError), \
                patch.object(vision, "predict_local") as local:
            os.environ["HARNESS_VISION_SERVICE"] = "auto"
            vision._predict("depth", sample())
            os.environ["HARNESS_VISION_SERVICE"] = "required"
            with self.assertRaisesRegex(RuntimeError, "vision_server"):
                vision._predict("depth", sample())
            local.assert_called_once()

    def test_server_reserves_address_before_preloading_and_status_never_loads(self):
        with patch.object(vision_server.socketserver, "UnixStreamServer") as unix, \
                patch.object(vision_server, "predict_local") as load, \
                patch.object(vision_server, "request", return_value={"pid": 123}), patch("builtins.print"):
            self.assertEqual(vision_server.main(["--status"]), 0)
            self.assertEqual(load.call_count, 0)
            load.return_value = {"sam3": "cpu", "lingbot-depth": "cpu"}
            vision_server.main([])
            load.assert_called_once_with("load")
            server = unix.return_value.__enter__.return_value
            server.serve_forever.assert_called_once_with()
            self.assertEqual(server.status["models"], load.return_value)

    def test_shared_stop_only_targets_verified_server_and_never_loads_models(self):
        with patch.object(vision_server, "predict_local") as load, \
                patch.object(vision_server, "request") as request, \
                patch.object(vision_server, "_stop_shared") as stop, patch("builtins.print"):
            request.return_value = None
            self.assertEqual(vision_server.main(["--stop"]), 0)
            stop.assert_not_called()
            request.side_effect = PermissionError("denied")
            for flag in ("--stop", "--status"):
                self.assertEqual(vision_server.main([flag]), 2)
            stop.assert_not_called()
            request.side_effect = None
            request.return_value = {"pid": 42}
            self.assertEqual(vision_server.main(["--stop"]), 0)
            stop.assert_called_once_with(42)
            load.assert_not_called()

    def test_stop_checks_command_and_project_before_signalling(self):
        with patch.object(vision_server.os, "pidfd_open", return_value=23, create=True), \
                patch.object(vision_server.os, "close") as close, \
                patch.object(signal, "pidfd_send_signal", create=True) as send, \
                patch.object(Path, "samefile", return_value=False) as same, \
                patch.object(Path, "read_bytes") as cmdline:
            cmdline.return_value = b"python\0-m\0harness.managed_vision\0"
            with self.assertRaises(PermissionError):
                vision_server._stop_shared(42)
            cmdline.return_value = b"python\0-m\0tools.vision_server\0"
            with self.assertRaises(PermissionError):
                vision_server._stop_shared(42)
            send.assert_not_called()
            same.return_value = True
            cmdline.side_effect = [cmdline.return_value, b""]
            vision_server._stop_shared(42)
            send.assert_called_once_with(23, signal.SIGTERM)
            self.assertEqual(close.call_count, 3)

    def test_status_reports_inaccessible_socket(self):
        with patch.object(service.socket, "socket") as mock_socket:
            mock_socket.return_value.__enter__.return_value.connect.side_effect = PermissionError
            with self.assertRaises(PermissionError):
                service.request(Path("."))
            self.assertIsNone(service.request(Path("."), "depth", sample()))


@skipUnless(sys.platform.startswith("linux"), "Linux task service")
class LocalProtocol(TestCase):
    @contextmanager
    def worker(self, predict):
        service_info = SimpleNamespace(status={"pid": 42}, predict=predict)
        inbound, outbound = BytesIO(), BytesIO()
        client, server = Mock(), Mock()
        client.getsockopt.return_value = server.getsockopt.return_value = struct.pack(
            "iII", service_info.status["pid"], os.geteuid(), os.getegid())
        client.sendall.side_effect = inbound.write
        server.recv_into.side_effect = inbound.readinto
        server.sendall.side_effect = outbound.write

        def receive(dest):
            inbound.seek(0)
            service.InferenceHandler(server, None, service_info)
            outbound.seek(0)
            client.recv_into.side_effect = outbound.readinto
            return outbound.readinto(dest)

        client.recv_into.side_effect = receive
        yield client

    def test_status_and_current_user_only(self):
        self.assertNotEqual(service.address(Path("a")), service.address(Path("b")))
        with self.worker(None) as client:
            self.assertEqual(service._exchange(client, "status"), {"pid": 42})
        with self.worker(None) as untrusted:
            with patch.object(os, "geteuid", return_value=-1), self.assertRaises(PermissionError):
                service._same_user(untrusted)
        with self.worker(None) as wrong_pid:
            wrong_pid.getsockopt.return_value = struct.pack("iII", 101, os.geteuid(), os.getegid())
            with self.assertRaisesRegex(PermissionError, "PID"):
                service._exchange(wrong_pid, "status")

    def test_separate_catalog_clients_reuse_service_without_local_predictors(self):
        def infer(op, data, *args):
            if op == "segment":
                return data["rgb"][None, :, :, 0] > 0, [.95]
            return data["depth"] + np.float32(.25)

        registry = Mock(side_effect=infer)
        with patch.dict(os.environ, HARNESS_VISION_SERVICE="required"), \
                patch.object(vision, "_predictors") as local, \
                patch.object(service.socket, "socket") as socket:
            for value in (1, 2):
                handlers = build_catalog().handlers
                frame = sample(value)
                with self.worker(registry) as client:
                    socket.return_value.__enter__.return_value = client
                    result = handlers["segment"](None, frame=frame, target="item")
                    self.assertEqual(result["scores"], [.95])
                with self.worker(registry) as client:
                    socket.return_value.__enter__.return_value = client
                    result = handlers["depth"](None, frame=frame)
                    np.testing.assert_array_equal(result["depth"], frame["depth"] + .25)
            local.assert_not_called()
        self.assertEqual(registry.call_count, 4)

    def test_service_passes_box_in_original_pixels(self):
        frame = dict(sample(), sam3_box_xyxy=(1, 1, 4, 3))
        def infer(op, data, text, threshold):
            self.assertEqual(data["sam3_box_xyxy"], [1, 1, 4, 3])
            return np.ones((1, 3, 5), bool), [.91]
        with self.worker(infer) as client:
            _, scores = service._exchange(client, "segment", frame, "part", .5)
        self.assertEqual(scores, [.91])

    def test_multi_masks_packed_across_unaligned_rows_and_no_unrelated_fields(self):
        frame = sample(2)
        masks = (np.arange(30).reshape(2, 3, 5) % 3) == 1

        def infer(op, data, target, threshold):
            self.assertEqual((op, target, threshold), ("segment", "RAM module", .4))
            self.assertEqual(set(data), {"rgb"})
            np.testing.assert_array_equal(data["rgb"], frame["rgb"])
            return masks, [.92, .75]

        with self.worker(infer) as client:
            predicted, scores = service._exchange(client, "segment", frame, "RAM module", .4)
        self.assertEqual(scores, [.92, .75])
        self.assertEqual(predicted.dtype, bool)
        np.testing.assert_array_equal(predicted, masks)
        with self.worker(lambda *_: (masks[:0], [])) as client:
            result, scores = service._exchange(client, "segment", frame, "missing", .4)
        self.assertEqual(result.shape, (0, 3, 5))

    def test_rgbd_and_intrinsics_round_trip(self):
        frame = sample()
        frame["rgb"] = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)[:, ::-1]
        frame["depth"] = np.arange(15, dtype=np.float64).reshape(3, 5)[::-1]
        frame["K"] = frame["K"].tolist()

        def infer(op, data):
            self.assertEqual(op, "depth")
            self.assertEqual(set(data), {"rgb", "depth", "K"})
            self.assertEqual(data["depth"].dtype, np.float32)
            for key in data:
                np.testing.assert_array_equal(data[key], frame[key])
            return data["depth"] + .25

        with self.worker(infer) as client:
            depth = service._exchange(client, "depth", frame)
        np.testing.assert_array_equal(depth, frame["depth"] + .25)

    def test_reject_unknown_commands_oversized_and_malformed_predictions(self):
        with self.worker(None) as client:
            service._send_header(client, op="capture")
            with self.assertRaisesRegex(RuntimeError, "Unknown operation"):
                service._header(client)
        with self.worker(None) as client:
            service._send_header(client, op="depth", height=10**10, width=1000)
            with self.assertRaisesRegex(RuntimeError, "dimensions"):
                service._header(client)
        with self.worker(lambda *args: np.array([1.0])) as client:
            with self.assertRaisesRegex(RuntimeError, "model depth"):
                service._exchange(client, "depth", sample())
