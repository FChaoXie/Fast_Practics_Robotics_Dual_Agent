import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from assembly.piper_calibration import ROOT, SERIALS, PiperCalibration
from dual_agent.vision_tools import RGBD


class TestPiperCalibration(unittest.TestCase):
    def setUp(self):
        self.cal = PiperCalibration()

    def test_a_chain_and_units(self):
        np.testing.assert_allclose(
            self.cal.operator_T_camera("main")[:3, 3], [0.6442226473, -0.7701660349, 0.3801096827]
        )
        t = self.cal.operator_T_camera("left_wrist", can_A_mm_deg=[100, 0, 0, 0, 0, 90])
        np.testing.assert_allclose(t[:3, 3], [0.0958211982, -0.0610169962, 0.0440124667])
        with self.assertRaises(ValueError):
            self.cal.operator_T_camera("left_wrist")

    def test_no_static_fallback(self):
        self.assertFalse(np.allclose(self.cal.reference_main_T_right, self.cal.b_capture_main_T_right))
        with self.assertRaises(ValueError):
            self.cal.operator_T_camera("right_wrist", can_A_mm_deg=[0] * 6)

    def test_measured_pixel(self):
        rgbd = RGBD(
            np.zeros((3, 3, 3), np.uint8),
            np.ones((3, 3), np.float32),
            np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]),
        )
        frame = self.cal.frame("main", SERIALS["main"], rgbd, 12.0)
        t = self.cal.operator_T_main
        np.testing.assert_allclose(frame.point(1, 1), t[:3, 3] + t[:3, 2])
        with self.assertRaises(ValueError):
            self.cal.frame("main", SERIALS["right_wrist"], rgbd, 12.0)

    def test_invalid_files(self):
        for field, wrong in [("units", "m"), ("serials", list(SERIALS.values())[::-1])]:
            with self.subTest(field=field), TemporaryDirectory() as tmp:
                for path in ROOT.glob("*.json"):
                    (Path(tmp) / path.name).write_bytes(path.read_bytes())
                path = Path(tmp) / "arm_a.json"
                data = json.loads(path.read_text())
                data[field] = wrong
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    PiperCalibration(Path(tmp))
