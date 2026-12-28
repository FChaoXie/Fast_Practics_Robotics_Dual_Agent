"""Independent camera registration and firmware checks. No physical I/O."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from assembly.piper_calibration import ROOT, SERIALS, PiperCalibration
from assembly.piper_cameras import camera_models, PiperCameras
from assembly.piper_feedback import FRAME
from assembly.piper_firmware import query_firmware, VERSION_ID
from assembly.piper_streams import Streams
from dual_agent.rgbd_registration import RGBDRegistration


class TestRegistration(unittest.TestCase):
    def test_projection_and_occlusion(self):
        # RGB pixel 2 receives points from columns 0 at 0.5 m and 1 at 1 m.
        k = np.array([[100,0,2],[0,100,1],[0,0,1]])
        t = np.eye(4)
        t[0,3] = .01
        model = RGBDRegistration((5,3), k, np.zeros(5), k, t, .001)
        bgr = np.zeros((3,5,3), np.uint8)
        bgr[1,2] = [4,5,6]
        raw = np.zeros((3,5), np.uint16)
        raw[1] = [500,1000,0,0,500]
        rgb, depth = model.rectify(bgr,raw,.001)
        self.assertEqual(rgb[1,2].tolist(), [6,5,4])
        self.assertEqual(np.count_nonzero(depth), 1)
        self.assertAlmostEqual(depth[1,2], .5)
        self.assertEqual(depth.dtype, np.float32)
        with self.assertRaisesRegex(ValueError, "unit"):
            model.rectify(bgr,raw,.0001)
        with self.assertRaisesRegex(ValueError, "no_valid"):
            model.rectify(bgr,raw*0,.001)
        with self.assertRaisesRegex(ValueError, "invalid_depth_to_color"):
            RGBDRegistration((5,3), k, np.zeros(5), k, np.zeros((4,4)), .001)

    def test_runtime_profile(self):
        models = camera_models()
        self.assertEqual(set(models), set(SERIALS))
        self.assertAlmostEqual(models["main"].K[0,0],603.85123118)
        self.assertAlmostEqual(models["left_wrist"].K[0,0],369.5161438)
        self.assertAlmostEqual(models["right_wrist"].K[0,0],370.3611145)
        self.assertAlmostEqual(models["main"].offset[0], .0147531247)
        stream = Mock()
        stream.read.return_value = {
            name:(np.zeros((480,640,3),np.uint8),
                  np.full((480,640),round(1/model.unit),np.uint16),model.unit)
            for name,model in models.items()}
        cal = PiperCalibration()
        frames = PiperCameras(stream,models,cal).capture()
        self.assertEqual(stream.read.call_count,4)
        for name,frame in frames.items():
            self.assertFalse(frame.synchronized)
            frame.rgbd().check(True)
            self.assertGreater(np.count_nonzero(frame.depth_m),10000)
            if name == "main":
                np.testing.assert_allclose(frame.operator_T_camera,cal.operator_T_main)
            else:
                self.assertIsNone(frame.operator_T_camera)

    def test_reject_mismatches_before_open(self):
        for name,field,value in (("head_calibration","serial","wrong"),
                                 ("head_calibration","passed",False),
                                 ("camera_intrinsics","units","m"),
                                 ("camera_intrinsics","camera_serials",{}),
                                 ("camera_intrinsics","size",[1280,800])):
            with self.subTest(field=field), TemporaryDirectory() as tmp:
                for stem in ("camera_intrinsics","head_calibration"):
                    f = ROOT/(stem+".json")
                    doc = json.loads(f.read_text())
                    if stem==name:
                        doc[field]=value
                    (Path(tmp)/f.name).write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    camera_models(Path(tmp))

    def test_reject_stale_pairs(self):
        stream=Streams({k:Mock(return_value=(None,None,.001,(3,4))) for k in SERIALS})
        stream.read()
        with self.assertRaisesRegex(RuntimeError,"repeated_camera_frame"):
            stream.read()


class TestFirmware(unittest.TestCase):
    def setUp(self):
        self.ports={"operator":"mock-a","observer":"mock-b"}
        def stub(name):
            p=patch("assembly.piper_firmware."+name)
            self.addCleanup(p.stop)
            return p.start()
        self.feedback=stub("PiperFeedback").return_value
        self.feedback.ports=self.ports
        self.discover=stub("discover")
        self.discover.return_value=self.ports
        stub("verify_ports")
        self.sock=stub("socket.socket")
        self.bus=self.sock.return_value.__enter__.return_value
        self.bus.send.return_value=FRAME.size

    def test_query(self):
        self.bus.recv.side_effect=[FRAME.pack(VERSION_ID,5,b"S-V1."),
                                   FRAME.pack(VERSION_ID,3,b"9-1"),TimeoutError()]
        self.assertEqual(query_firmware("observer",self.ports),"S-V1.9-1")
        self.bus.bind.assert_called_once_with(("mock-b",))
        self.bus.send.assert_called_once_with(FRAME.pack(VERSION_ID,8,b"\x01"))

    def test_fixed_width_version_with_real_numeric_suffixes(self):
        for role, suffix in (("operator", b"261019"), ("observer", b"261224")):
            with self.subTest(role=role):
                self.bus.recv.side_effect = [
                    FRAME.pack(VERSION_ID, 8, b"S-V1.9-1"),
                    FRAME.pack(VERSION_ID, 8, suffix + b"\x00\x00"),
                    TimeoutError(),
                ]
                self.assertEqual(query_firmware(role, self.ports), "S-V1.9-1")

    def test_invalid_or_ambiguous_version_is_rejected(self):
        for payload in (b"S-V1.9-", b"S-V1.9-X", b"S-V1.9-1S-V1.9-2"):
            with self.subTest(payload=payload):
                self.bus.recv.side_effect = [
                    FRAME.pack(VERSION_ID, len(chunk), chunk)
                    for chunk in (payload[:8], payload[8:]) if chunk
                ] + [TimeoutError()]
                with self.assertRaisesRegex(RuntimeError, "missing_or_ambiguous"):
                    query_firmware("operator", self.ports)

    def test_bad_identity_never_sends(self):
        self.discover.return_value={"operator":"swapped"}
        with self.assertRaisesRegex(RuntimeError,"device_changed"):
            query_firmware("operator",self.ports)
        self.bus.send.assert_not_called()

    def test_no_feedback_or_missing_version(self):
        self.feedback.read.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):
            query_firmware("operator",self.ports)
        self.sock.assert_not_called()
        self.feedback.read.side_effect=None
        self.bus.recv.side_effect=TimeoutError()
        with self.assertRaisesRegex(RuntimeError,"missing_or_ambiguous"):
            query_firmware("operator",self.ports)
        self.bus.send.assert_called_once()
