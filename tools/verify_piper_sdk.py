"""Offline SDK regression. Run with the station Python, with no robot attached."""
from contextlib import ExitStack
import socket
import unittest
from unittest.mock import Mock, patch

import numpy as np

from assembly.piper import transform
from assembly.piper_host import _writers
from assembly.piper_path import LOW, HIGH, links
from tests.test_piper_motion import fake_profile


class TestOfflineSDK(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        # Fail immediately if anything tries to create a real CAN socket.
        self.stack.enter_context(patch.object(socket, "socket", side_effect=AssertionError("hardware_io")))

    def test_model_matches_installed_fk(self):
        from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
        fk = C_PiperForwardKinematics(1)
        for q in np.random.default_rng(42).uniform(LOW,HIGH,size=(100,6)):
            measured = np.asarray(fk.CalFK(q.tolist())[-1])
            expected = transform(np.r_[measured[:3]/1000, np.deg2rad(measured[3:])])
            np.testing.assert_allclose(links(q)[-1],expected,rtol=0,atol=1e-8)

    def test_wrong_firmware_blocks_both_writers(self):
        ports = {"operator": "offline-A", "observer": "offline-B"}
        with patch("assembly.piper_host.query_firmware", side_effect=["S-V1.9-1", "S-V1.9-2"]), \
                patch("piper_sdk.C_PiperInterface_V3") as sdk:
            with self.assertRaisesRegex(RuntimeError, "observer: adapter_or_firmware_mismatch"):
                _writers(self.stack, ports, fake_profile())
            sdk.assert_not_called()

    def test_v3_packet_encoding_on_both_mock_ports(self):
        from piper_sdk import C_PiperInterface_V3
        ports = {"operator":"offline-A", "observer":"offline-B"}
        traces = {}

        def fake_sdk(**kwargs):
            sdk = C_PiperInterface_V3(**kwargs, can_auto_init=False, judge_flag=False)
            sdk.ConnectPort, sdk.DisconnectPort = Mock(), Mock()
            sdk._arm_can = Mock()
            send = sdk._arm_can.SendCanMessage
            send.return_value = sdk._arm_can.CAN_STATUS.SEND_MESSAGE_SUCCESS
            traces[kwargs["can_name"]] = send
            return sdk

        self.stack.enter_context(patch("piper_sdk.C_PiperInterface_V3", side_effect=fake_sdk))
        query = self.stack.enter_context(patch("assembly.piper_host.query_firmware", return_value="S-V1.9-1"))
        writers = _writers(self.stack, ports, fake_profile())
        self.assertEqual([c.args for c in query.call_args_list], [(role, ports) for role in ports])
        self.assertEqual(set(writers), set(ports))
        for role, sdk in writers.items():
            sdk.ConnectPort.assert_called_once_with(piper_init=False)
            tx = traces[ports[role]]
            tx.assert_not_called()
            sdk.MotionCtrl_2(1,1,2,0)
            sdk.JointCtrl(1000,60000,-45000,0,45000,0)
            expected = [(0x151,"0101020000000000"), (0x155,"000003e80000ea60"),
                        (0x156,"ffff503800000000"), (0x157,"0000afc800000000")]
            if role == "operator":
                sdk.GripperCtrl_V3(11000,100,1,0)
                expected.append((0x159,"00002af800640100"))
            sdk.EmergencyStop(1)
            expected.append((0x150,"0100000000000000"))
            self.assertEqual([(c.args[0],bytes(c.args[1]).hex()) for c in tx.call_args_list],expected)


if __name__ == "__main__":
    unittest.main()
