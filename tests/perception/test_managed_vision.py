"""Offline lifecycle tests. Run the real worker protocol with small fake predictors."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from harness import build_catalog
from harness import learned_vision, managed_vision as managed
from harness.cli import execute, parser
from harness.perception.models.vision_service import exchange_frames

# Replace the two neural networks inside the child only. Exercise the real
# parent-death setup, model loading, persistent pipes and shutdown paths.
_WORKER = """
import os, sys
import numpy as np
from harness import managed_vision as worker
def predict(op, frame=None, target=None, threshold=None, **kwargs):
    if op == 'load':
        assert os.environ['HF_HUB_OFFLINE'] == '1'
        return {'sam3': 'fake', 'lingbot-depth': 'fake'}
    if op == 'depth':
        return frame['depth'] + .25
    if target == 'crash':
        os._exit(7)
    if target == 'bad':
        raise ConnectionError('test prediction failed')
    mask = np.zeros(frame['rgb'].shape[:2], dtype=bool)
    x1, y1, x2, y2 = frame['sam3_box_xyxy']
    mask[y1:y2, x1:x2] = True
    return mask[None], [.91]
worker.learned_vision.predict_local = predict
worker._serve(*map(int, sys.argv[1:]))
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "Managed Linux worker")
class ManagedVisionTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, OPENBLAS_NUM_THREADS="1")
        env.start()
        os.environ.pop("HARNESS_VISION_SERVICE", None)
        self.addCleanup(env.stop)
        self.frame = dict(rgb=np.zeros((241, 320, 3), np.uint8),
                          depth=np.ones((241, 320), np.float32), K=np.eye(3))
        self.children = []
        popen = subprocess.Popen

        def start(command, **kwargs):
            self.assertEqual(command[:3], [sys.executable, "-m", "harness.managed_vision"])
            child = popen([sys.executable, "-c", _WORKER, *command[3:]], **kwargs)
            self.children.append(child)
            return child

        worker = patch.object(managed.subprocess, "Popen", side_effect=start)
        worker.start()
        self.addCleanup(worker.stop)

    def test_catalog_reuses_worker_for_box_and_depth_after_model_error(self):
        with patch.object(learned_vision, "predict_local") as local, \
                patch("harness.vision_service.request") as shared, managed.ManagedVision.for_task() as worker:
            pid = worker.process.pid
            status = exchange_frames(worker._stream, "status")
            self.assertEqual(status, dict(pid=pid, models={"sam3": "fake", "lingbot-depth": "fake"}))
            with self.assertRaisesRegex(RuntimeError, "test prediction failed"):
                worker.predict("segment", self.frame, "bad", .5)
            handlers = deepcopy(build_catalog(vision_predict=worker.predict)).handlers
            box = [5, 7, 103, 50]
            result = handlers["segment"](None, self.frame, "part", box_xyxy=box)
            self.assertEqual(result["objects"][0]["bbox_px"], [5, 7, 98, 43])
            self.assertEqual(result["selection"]["reason"], "box_prompt")
            depth = handlers["depth"](None, frame=self.frame)
            np.testing.assert_array_equal(depth["depth"], self.frame["depth"] + .25)
            self.assertEqual(worker.process.pid, pid)
            shared.assert_not_called()
            local.assert_not_called()
        self.assertEqual(len(self.children), 1)
        self.assertIsNotNone(self.children[0].returncode)

    def test_dead_worker_restarted_before_next_request(self):
        with managed.ManagedVision() as worker:
            first = worker.process
            first.kill()
            first.wait()
            depth = worker.predict("depth", self.frame)
            np.testing.assert_array_equal(depth, self.frame["depth"] + .25)
            self.assertIsNot(worker.process, first)
        self.assertEqual(len(self.children), 2)
        self.assertTrue(all(child.returncode is not None for child in self.children))

    def test_repeated_transport_failure_reaps_workers_before_local_fallback(self):
        with patch.object(learned_vision, "predict_local", return_value="fallback") as local, \
                managed.ManagedVision() as worker:
            self.assertEqual(worker.predict("segment", self.frame, "crash", .5), "fallback")
            self.assertEqual([p.returncode for p in self.children], [7, 7])
            self.assertIsNone(worker.process)
            self.assertEqual(worker.predict("depth", self.frame), "fallback")
            self.assertEqual(local.call_count, 2)
            self.assertEqual(len(self.children), 2)

    def test_start_failure_does_not_block_task(self):
        with patch.object(managed.os, "pipe", side_effect=OSError("cannot start")), \
                patch.object(learned_vision, "predict_local", return_value="fallback"), \
                managed.ManagedVision() as worker:
            self.assertEqual(worker.predict("depth", self.frame), "fallback")
            self.assertFalse(self.children)

    def test_interrupt_during_startup_releases_only_own_worker(self):
        with managed.ManagedVision() as other:
            with self.assertRaises(KeyboardInterrupt), managed.ManagedVision() as current:
                child = current.process
                raise KeyboardInterrupt
            self.assertIsNotNone(child.returncode)
            self.assertIsNone(other.process.poll())
        self.assertIsNotNone(self.children[0].returncode)

    def test_cli_owns_worker_across_dashboard_and_releases_on_exception(self):
        def dashboard(*args):
            self.assertEqual(len(self.children), 1)
            self.assertIsNone(self.children[0].poll())
            raise RuntimeError("dashboard test")

        with patch("harness.dashboard.Dashboard") as ui:
            ui.return_value.__enter__.return_value.run.side_effect = dashboard
            with self.assertRaisesRegex(RuntimeError, "dashboard test"):
                execute(parser().parse_args(["--database", ":memory:", "run", "--dashboard",
                                             "--goal", "observe", "--planner", "local"]))
        self.assertIsNotNone(self.children[0].returncode)

    def test_run_once_and_resume_use_separate_workers_and_leave_legacy_modes_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "journal.db")

            def cli(*args):
                return execute(parser().parse_args(["--database", path, "--library", directory, *args]))

            task = ["run", "--task", "measure", "--planner", "local", "--once", "--max-tool-calls", "0"]
            result = cli(*task)
            self.assertEqual(result.status, "WAITING_INPUT")
            self.assertIsNotNone(self.children[0].returncode)
            cli("resume", result.job_id, "--once")
            self.assertEqual(len(self.children), 2)
            self.assertIsNotNone(self.children[1].returncode)
            cli("status", result.job_id)
            cli("catalog")
            cli("call", "get_joints")
            for mode in ("required", "auto", "off"):
                with patch.dict(os.environ, HARNESS_VISION_SERVICE=mode):
                    cli(*task)
            self.assertEqual(len(self.children), 2)
