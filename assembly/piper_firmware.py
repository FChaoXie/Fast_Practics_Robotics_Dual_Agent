"""One firmware identification request, exclusively from the authorized writer setup."""
import re
import socket
import struct
from time import monotonic

from .piper_feedback import ADAPTERS, FRAME, PiperFeedback, discover, verify_ports

VERSION_ID = 0x4AF
VERSION_BYTES = 8


def query_firmware(role, ports):
    """Require live feedback and the original USB mapping before transmitting."""
    feedback = PiperFeedback()
    if role not in ADAPTERS or ports != feedback.ports:
        raise RuntimeError("firmware_adapter_mismatch")
    feedback.read((role,))
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II", VERSION_ID, mask))
        if discover(ADAPTERS) != ports:
            raise RuntimeError("can_device_changed")
        verify_ports(ports)
        bus.bind((ports[role],))
        request = FRAME.pack(VERSION_ID, 8, b"\x01")
        if bus.send(request) != len(request):
            raise OSError("firmware_query_incomplete")
        deadline = monotonic() + .3
        payload = bytearray()
        while (remaining := deadline - monotonic()) > 0:
            bus.settimeout(remaining)
            try:
                message = bus.recv(FRAME.size)
            except TimeoutError:
                break
            ident, size, data = FRAME.unpack(message)
            if ident != VERSION_ID or not 1 <= size <= 8 or len(payload) + size > 1024:
                raise ValueError("invalid_firmware_response")
            payload.extend(data[:size])
    # PiPER SDK GetPiperFirmwareVersion reads eight bytes starting at S-V.
    # The next field can start with digits and has no separator.
    start = payload.find(b"S-V")
    version = payload[start:start + VERSION_BYTES] if start >= 0 else b""
    if (payload.count(b"S-V") != 1 or not re.fullmatch(rb"S-V\d\.\d-\d", version)
            or discover(ADAPTERS) != ports):
        raise RuntimeError(f"{role}: missing_or_ambiguous_firmware")
    return version.decode("ascii")
