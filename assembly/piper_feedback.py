"""Passive Linux SocketCAN adapter for standard PiPER status messages.

No SDK initialization, CAN writes, interface configuration or motor commands.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import select
import socket
import struct
import subprocess
import time

import numpy as np

from .hardware import ArmSpec, CameraSpec, HardwareCell
from .piper import transform
from .ports import ArmState, GripperFeedback

ADAPTERS = {"operator": "0023001F4648570B20303731", "observer": "003300285246571220393733"}
POSE = range(0x2A2, 0x2A5)
JOINTS = range(0x2A5, 0x2A8)
DRIVES = range(0x261, 0x267)
FAST = (0x2A1, *POSE, *JOINTS, 0x2A8)
IDS = (*FAST, *DRIVES)
FRAME = struct.Struct("=IB3x8s")
# Linux SO_TIMESTAMPNS_OLD, native timespec on the 64-bit host.
TIMESTAMPNS = getattr(socket, "SO_TIMESTAMPNS", 35)
TIMESPEC = struct.Struct("@ll")


def discover(adapters, sysfs=Path("/sys/class/net")):
    if not adapters or len(set(adapters.values())) != len(adapters):
        raise ValueError("duplicate_or_missing_adapter")
    devices = {}
    for net in sysfs.iterdir():
        serial = net / "device/../serial"
        if serial.is_file():
            devices.setdefault(serial.read_text().strip(), []).append(net.name)
    result = {}
    for role, sn in adapters.items():
        names = devices.get(sn, [])
        if len(names) != 1:
            raise RuntimeError(f"{role}: adapter_missing_or_ambiguous")
        result[role] = names[0]
    return result


def verify_ports(ports):
    rows = json.loads(subprocess.check_output(
        ["ip", "-j", "-details", "link", "show", "type", "can"], timeout=2))
    links = {r["ifname"]: r for r in rows}
    for role, port in ports.items():
        row = links.get(port, {})
        info = row.get("linkinfo", {}).get("info_data", {})
        if ("UP" not in row.get("flags", []) or info.get("state") != "ERROR-ACTIVE"
                or info.get("bittiming", {}).get("bitrate") != 1_000_000):
            raise RuntimeError(f"{role}: can_link_not_ready")


def _values(records, ids):
    return np.array([x for i in ids for x in struct.unpack(">ii", records[i][1])], float)


def decode(latest, now, first=None):
    """Convert one bounded set of timestamped PiPER frames to role-local SI."""
    for i in IDS:
        if i not in latest:
            raise TimeoutError(f"missing_can_frame_{i:#x}")
        stamp, payload = latest[i]
        if len(payload) != 8 or not 0 <= now - stamp <= (0.2 if i in DRIVES else 0.08):
            raise TimeoutError(f"invalid_or_stale_can_frame_{i:#x}")
    stamps = [latest[i][0] for i in FAST]
    if max(stamps) - min(stamps) > .020:
        raise TimeoutError("incoherent_can_sample")
    q = np.deg2rad(_values(latest, JOINTS) / 1000)
    dq = None
    if first and all(i in first for i in JOINTS):
        dt = np.repeat([latest[i][0] - first[i][0] for i in JOINTS], 2)
        if np.all((dt >= .015) & (dt <= .2)):
            dq = (q - np.deg2rad(_values(first, JOINTS) / 1000)) / dt
    pose = _values(latest, POSE)
    end = transform(np.r_[pose[:3] / 1e6, np.deg2rad(pose[3:] / 1000)])
    g_stamp, raw = latest[0x2A8]
    value, torque, bits, mode = struct.unpack(">ihBB", raw)
    if mode not in (0, 1) or (mode == 0 and value < 0):
        raise ValueError("invalid_gripper_mode_or_value")
    width = value / 1e6 if mode == 0 and not bits & 63 else None
    grip = GripperFeedback("width" if mode == 0 else "angle", g_stamp, torque / 1000,
                           float(np.deg2rad(value / 1000)) if mode == 1 else None,
                           bool(bits & 64), bits & 63)
    s = latest[0x2A1][1]
    flags = [latest[i][1][5] for i in DRIVES]
    status = dict(ctrl_mode=s[0], arm_status=s[1], mode_feedback=s[2], teach_status=s[3],
                  motion_status=s[4], error_code=int.from_bytes(s[6:], "big"),
                  drive_flags=flags, enabled=all(x & 64 for x in flags))
    return ArmState(q, dq, width, None, min(stamps), base_T_end=end, gripper=grip,
                    status=status, dq_source="finite_difference" if dq is not None else None)


def _receive(bus, offset):
    data, control, flags, _ = bus.recvmsg(FRAME.size, socket.CMSG_SPACE(TIMESPEC.size))
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(data) != FRAME.size:
        raise RuntimeError("invalid_can_packet")
    ident, size, payload = FRAME.unpack(data)
    if ident not in IDS or size != 8:
        raise RuntimeError("invalid_can_frame")
    for level, kind, raw in control:
        if level == socket.SOL_SOCKET and kind == TIMESTAMPNS:
            sec, ns = TIMESPEC.unpack(raw)
            return ident, (sec + ns * 1e-9 + offset, payload)
    raise RuntimeError("can_timestamp_unavailable")


class PiperFeedback:
    """Open fresh filtered sockets per request. No unread queue between planner turns."""

    def __init__(self, adapters=None):
        self.adapters = dict(ADAPTERS if adapters is None else adapters)
        self.ports = discover(self.adapters)
        verify_ports(self.ports)

    def read(self, roles):
        if not roles or set(roles) - self.ports.keys():
            raise ValueError("unknown_arm")
        if discover(self.adapters) != self.ports:
            raise RuntimeError("can_device_changed")
        verify_ports(self.ports)
        latest = {role: {} for role in roles}
        first = {role: {} for role in roles}
        # Match standard data frames. CAN_ERR_FLAG in a mask selects errors instead.
        mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
        filters = b"".join(struct.pack("=II", i, mask) for i in IDS)
        with ExitStack() as stack:
            buses = {}
            for role in roles:
                bus = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
                bus.setsockopt(socket.SOL_SOCKET, TIMESTAMPNS, 1)
                bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
                bus.bind((self.ports[role],))
                buses[bus] = role
            offset = time.monotonic() - time.time()
            deadline = time.monotonic() + .35
            while (remaining := deadline - time.monotonic()) > 0:
                ready, _, _ = select.select(list(buses), [], [], remaining)
                for bus in ready:
                    role = buses[bus]
                    i, sample = _receive(bus, offset)
                    if i in latest[role] and sample[0] < latest[role][i][0]:
                        raise RuntimeError("can_clock_reversed")
                    first[role].setdefault(i, sample)
                    latest[role][i] = sample
                if all(len(latest[r]) == len(IDS) and
                       all(latest[r][i][0] - first[r][i][0] >= .02 for i in JOINTS)
                       for r in roles):
                    break
        if abs(time.monotonic() - time.time() - offset) > .002:
            raise RuntimeError("can_clock_changed")
        now = time.monotonic()
        states = {}
        for role in roles:
            try:
                states[role] = decode(latest[role], now, first[role])
            except TimeoutError as exc:
                raise TimeoutError(f"{role}: {exc}") from exc
        times = [s.stamp for s in states.values()]
        if max(times) - min(times) > .020:
            raise TimeoutError("incoherent_dual_feedback")
        return states


def piper_cell(*, feedback=None, cameras=None, end_T_tcp=None, calibration=None):
    """Compose this station. Missing calibrations stay unavailable."""
    from .piper_calibration import PiperCalibration
    cal = calibration if calibration is not None else PiperCalibration()
    observer_base, observer_mount = cal.observer_mounts()
    tools = end_T_tcp or {}
    if set(tools) - ADAPTERS.keys():
        raise ValueError("unknown_tool_role")
    return HardwareCell(
        PiperFeedback() if feedback is None else feedback,
        {role: ArmSpec("PiPER", 6, operator_T_base=observer_base if role == "observer" else None,
                       end_T_tcp=tools.get(role)) for role in ADAPTERS},
        cameras=cameras, mounts={
            "main": CameraSpec(None, cal.operator_T_main),
            "left_wrist": CameraSpec("operator", cal.end_A_T_left_wrist),
            "right_wrist": CameraSpec("observer", observer_mount),
        })
