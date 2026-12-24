"""Configuration contract and integration checks, without network or hardware."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dual_agent.autonomy import MissionControl
from dual_agent.config import CONFIG, CONFIG_PATH, load_config
from dual_agent.perception import measure
from dual_agent.sim import VirtualStation
from dual_agent.system import DualAgent
from dual_agent.vision_tools import region_estimate, ray_estimate


class ConfigTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "override.json"
        self.data = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))

    def write(self):
        self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf8")

    def test_comments_are_documentation(self):
        self.data["mission"]["max_questions"].update(value=3, comment="说明文字不会改变取值")
        self.write()
        self.assertEqual(load_config(self.path).mission.max_questions, 3)

    def test_reject_wrong_types_ranges_and_inconsistent_thresholds(self):
        for path, value in [
            ("mission.max_questions", True), ("mission.max_questions", -1),
            ("mission.poll_interval_s", 0), ("recovery.max_recoveries", 1.5),
            ("planning.max_dynamic_choices", 0), ("vision.segment.threshold", 1),
            ("recipes.probe_sim.max_trials", 5),
            ("recipes.reframe_sim.max_center_error_px", float("nan")),
            ("recipes.inspect.fine_min_valid_fraction", 0.1),
            ("recipes.measure.contrast_red_min", 254),
        ]:
            with self.subTest(path=path, value=value):
                item = self.data
                for key in path.split("."):
                    item = item[key]
                with patch.dict(item, value=value):
                    self.write()
                    with self.assertRaisesRegex(ValueError, path):
                        load_config(self.path)

    def test_reject_missing_unknown_duplicate(self):
        self.path.write_text('{"mission": {}, "mission": {}}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "重复字段"):
            load_config(self.path)
        with patch.dict(self.data["mission"], max_question={}):
            self.write()
            with self.assertRaisesRegex(ValueError, "未知字段"):
                load_config(self.path)
        del self.data["mission"]["max_questions"]
        self.write()
        with self.assertRaisesRegex(ValueError, "max_questions"):
            load_config(self.path)

    def test_question_limit_never_closes_advice_queue(self):
        agent = DualAgent(runs=self.root, planner="local")
        for limit in (0, 1, 3):
            with self.subTest(limit=limit), patch.object(CONFIG.mission, "max_questions", limit):
                notices, pauses = [], []
                job = f"paused-{limit}"

                def reply(job, ready):
                    state = agent.control.status(job)
                    pauses.append(state["question"])
                    return {"advice": "重新检查", "sensor": "normal" if len(pauses) == 4 else "empty"}

                with patch.object(MissionControl, "wait", side_effect=reply):
                    out = agent.run(task="inspect", job=job, station=VirtualStation(sensor="empty"),
                                    on_pause=notices.append)
                self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
                self.assertEqual([bool(q) for q in pauses], [True]*limit + [False]*(4-limit))
                self.assertEqual(len(notices), limit)
                self.assertEqual(agent.control.status(job)["questions"], limit)

    def test_quality_and_probe_limits(self):
        frame = VirtualStation(sensor="partial").capture()
        with patch.object(CONFIG.recipes.inspect, "fine_min_valid_fraction", 0.5):
            self.assertEqual(measure(frame, "standard").precision, "fine")
        with patch.object(CONFIG.recipes.probe_sim, "max_trials", 1):
            station = VirtualStation()
            result = DualAgent(runs=self.root, planner="local").simulate(task="probe_sim", station=station)
            self.assertEqual(result["execution"]["note"], "trial_limit")
            self.assertFalse(station.snapshot().extended)
            self.assertEqual(len(station.sent), 2)

    def test_projection_methods_share_min_support(self):
        mask = np.ones((2, 2), dtype=bool)
        with patch.object(CONFIG.vision.locate, "min_support_points", 5):
            for estimate in (region_estimate, ray_estimate):
                self.assertIsNone(estimate(mask, mask.astype(float), np.eye(3)))

    def test_cli_reads_override_before_initialization(self):
        self.data["recipes"]["reframe_sim"]["max_center_error_px"]["value"] = 24
        self.data["planning"]["max_dynamic_choices"]["value"] = 1
        self.write()
        # The virtual marker starts 24 px from center. Both dispatch and final check
        # must honor the same inclusive threshold. Only one bundled choice is needed.
        result = subprocess.run(
            [sys.executable, "-m", "dual_agent", "sim", "--task", "reframe_sim",
             "--dynamic", "--once", "--planner", "local", "--runs", str(self.root)],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "DUAL_AGENT_CONFIG": str(self.path)},
            capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        out = json.loads(result.stdout)
        self.assertEqual(out["plan"]["steps"], ["measure", "verify_frame"])
        self.assertEqual(out["execution"]["submissions"], 0)
        self.assertEqual(out["progress"]["evidence"]["verify_frame"]["center_error_px"], 24)

    def test_fixed_and_dynamic_shared_center_threshold(self):
        agent = DualAgent(runs=self.root, planner="local")
        for dynamic in (False, True):
            # Force a residual error at verification to check both execution paths.
            station = VirtualStation()
            station.candidate_view = lambda origin, xyz: origin.slot
            with patch.object(CONFIG.recipes.reframe_sim, "max_center_error_px", 23):
                out = agent.simulate(task="reframe_sim", station=station, dynamic=dynamic)
                self.assertEqual(out["execution"]["note"], "target_not_centered")
            with patch.object(CONFIG.recipes.reframe_sim, "max_center_error_px", 24):
                out = agent.simulate(task="reframe_sim", station=station, dynamic=dynamic)
                self.assertEqual(out["execution"]["status"], "VERIFIED_SIM")
