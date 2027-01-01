"""Local inference for successive FPMA commands. Linux abstract sockets need no cleanup.

Only the task's supplied RGB, optional depth/intrinsics and prompt cross the
socket. No pickle, file names, device commands, credentials or camera access.
"""
from contextlib import ExitStack
import hashlib
import json
import os
import socket
import socketserver
import struct
import sys

import numpy as np

from harness.runtime.cell import ROOT
from harness.perception.models.sam3_prompt import PromptTooLong

_MAX_HEADER = 64 * 1024
_MAX_PIXELS = 16 * 1024 * 1024
_MAX_MASK_BYTES = 256 * 1024 * 1024
_TIMEOUT = 600


class VisionDisconnected(ConnectionError):
    """The peer closed its stream before a complete frame was received."""


def address(model_root):
    """Do not mix projects, users or checkpoint directories."""
    key = os.fsencode(ROOT.resolve()) + b'\0' + os.fsencode(model_root.resolve())
    return f"\0fpma-vision-v1-{os.geteuid()}-{hashlib.sha256(key).hexdigest()[:24]}"


def _same_user(stream):
    credentials = stream.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    pid, uid, _ = struct.unpack("iII", credentials)
    if uid != os.geteuid():
        raise PermissionError("Expected same-user local vision service")
    return pid


def _read(stream, size):
    data = bytearray(size)
    dest = memoryview(data)
    while dest:
        n = stream.recv_into(dest)
        if not n:
            raise VisionDisconnected("Truncated local vision message")
        dest = dest[n:]
    return data


def _send_header(stream, **fields):
    raw = json.dumps(fields, allow_nan=False).encode()
    if len(raw) > _MAX_HEADER:
        raise ValueError("Vision header too large")
    stream.sendall(struct.pack("!I", len(raw)) + raw)


def _send_error(stream, exc):
    if isinstance(exc, PromptTooLong):
        return _send_header(stream, error="prompt_too_long", length=exc.length, limit=exc.limit,
                            attempts=exc.attempts)
    return _send_header(stream, error=f"{type(exc).__name__}: {str(exc)[:512]}")


def _header(stream):
    length, = struct.unpack("!I", _read(stream, 4))
    if not 0 < length <= _MAX_HEADER:
        raise ValueError("Invalid vision header length")
    info = json.loads(_read(stream, length))
    if not isinstance(info, dict):
        raise ValueError("Invalid vision header")
    if info.get("error") == "prompt_too_long":
        raise PromptTooLong(info["length"], info["limit"], info.get("attempts", ()))
    if "error" in info:
        raise RuntimeError("Local vision service: " + str(info["error"]))
    return info


def _shape(height, width):
    if (type(height) is not int or type(width) is not int or min(height, width) < 2
            or height * width > _MAX_PIXELS):
        raise ValueError("Invalid vision dimensions")
    return height * width


def _exchange(stream, op, frame=None, target=None, threshold=None):
    peer = _same_user(stream)
    result = exchange_frames(stream, op, frame, target, threshold)
    if op == "status" and (type(result.get("pid")) is not int or result["pid"] != peer or peer <= 1):
        raise PermissionError("Vision service PID does not match its local socket")
    return result


def exchange_frames(stream, op, frame=None, target=None, threshold=None):
    """Use the same frame format on authenticated sockets and private child pipes."""
    if op == "status":
        _send_header(stream, op=op)
        return _header(stream)
    # sendall consumes buffer bytes. Ensure a strided ROI and a depth grid
    # produced as float64 have the same layout as the fixed wire format.
    rgb = np.ascontiguousarray(frame["rgb"])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 image")
    height, width = rgb.shape[:2]
    pixels = _shape(height, width)
    depth = frame.get("depth") if op == "depth" else None
    if depth is not None:
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        if depth.shape != (height, width):
            raise ValueError("Expected aligned depth")
    k = frame.get("K") if op == "depth" else None
    box = frame.get("sam3_box_xyxy") if op == "segment" else None
    _send_header(stream, op=op, height=height, width=width, target=target, threshold=threshold,
                 box_xyxy=box, has_depth=depth is not None, K=None if k is None else np.asarray(k).tolist())
    stream.sendall(rgb)
    if depth is not None:
        stream.sendall(depth)
    result = _header(stream)
    if op == "depth":
        return np.frombuffer(_read(stream, 4 * pixels), np.float32).reshape(height, width)
    if box is not None and result.get("box_xyxy") != list(box):
        raise RuntimeError("Restart the local SAM3 service to enable box prompts")
    scores = result["scores"]
    n = len(scores) * pixels
    if n > _MAX_MASK_BYTES:
        raise ValueError("Too many predicted masks")
    bits = np.frombuffer(_read(stream, (n + 7) // 8), np.uint8)
    return np.unpackbits(bits, count=n).view(bool).reshape(len(scores), height, width), scores


def request(model_root, op="status", frame=None, target=None, threshold=None):
    """Return None only when no service can be reached. Never retry failed inference locally."""
    if not sys.platform.startswith("linux"):
        return None
    with ExitStack() as stack:
        try:
            stream = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            stream.settimeout(_TIMEOUT)
            stream.connect(address(model_root))
        except (ConnectionRefusedError, FileNotFoundError):
            return None
        except PermissionError:
            # Auto inference can still run locally. An administrative status
            # query must distinguish an inaccessible server from an absent one.
            if op == "status":
                raise
            return None
        return _exchange(stream, op, frame, target, threshold)


def _dispatch(stream, predict, status):
    from harness.perception.models.learned_vision import _inputs

    info = _header(stream)
    op = info["op"]
    if op == "status":
        return _send_header(stream, **status)
    if op not in ("segment", "depth"):
        raise ValueError("Unknown operation")
    h, w = info["height"], info["width"]
    pixels = _shape(h, w)
    frame = {"rgb": np.frombuffer(_read(stream, 3 * pixels), np.uint8).reshape(h, w, 3)}
    if op == "depth":
        if info["has_depth"]:
            frame["depth"] = np.frombuffer(_read(stream, 4 * pixels), np.float32).reshape(h, w)
        frame["K"] = info.get("K")
        depth = np.ascontiguousarray(predict(op, _inputs(frame, depth=True)), np.float32)
        if depth.shape != (h, w):
            raise ValueError("Invalid model depth dimensions")
        _send_header(stream, ok=True)
        stream.sendall(depth)
    else:
        target, threshold = info["target"], info["threshold"]
        box = info.get("box_xyxy")
        if box is not None:
            frame["sam3_box_xyxy"] = box
        if not isinstance(target, str) or not target.strip() or not 0 < threshold < 1:
            raise ValueError("Invalid SAM3 prompt or threshold")
        masks, scores = predict(op, frame, target, threshold)
        if masks.shape != (len(scores), h, w) or masks.dtype != bool or masks.size > _MAX_MASK_BYTES:
            raise ValueError("Invalid model masks")
        _send_header(stream, scores=scores, box_xyxy=box)
        stream.sendall(np.packbits(masks))


class InferenceHandler(socketserver.BaseRequestHandler):
    """One frame per connection. A synchronous server serializes GPU calls."""

    def handle(self):
        stream = self.request
        try:
            _same_user(stream)
            stream.settimeout(30)
            try:
                _dispatch(stream, self.server.predict, self.server.status)
            except Exception as exc:
                _send_error(stream, exc)
        except OSError:
            # A disconnected client cannot interrupt other tasks.
            return
