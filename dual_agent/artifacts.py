"""Bounded immutable array handles. Only explicit exports create durable files."""
from collections import OrderedDict
import hashlib
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from .config import CONFIG
from .toolmaking import ToolError, scalar


def read_packet(stream, scalars, meta, names):
    """Check the untrusted worker header before reading or allocating any array."""
    if (type(scalars) is not dict or type(meta) is not dict or set(scalars) & set(meta)
            or set(scalars) | set(meta) != set(names)):
        raise ToolError("worker_output_mismatch")
    out = {k: scalar(v) for k, v in scalars.items()}
    budget = 32 * 1024**2
    for name, spec in meta.items():
        if type(spec) is not list or len(spec) != 2:
            raise ToolError("bad_packet")
        dtype, shape = spec
        if (dtype not in ("|b1", "|u1", "|i1", "<i2", "<u2", "<i4", "<u4", "<i8",
                          "<u8", "<f2", "<f4", "<f8") or type(shape) is not list
                or not 1 <= len(shape) <= 3 or any(type(x) is not int or x <= 0 for x in shape)):
            raise ToolError("bad_array_header")
        size = math.prod(shape) * np.dtype(dtype).itemsize
        budget -= size
        if budget < 0:
            raise ToolError("output_budget")
        buf = stream.read(size)
        if len(buf) != size:
            raise ToolError("truncated_array")
        out[name] = np.frombuffer(buf, dtype).reshape(shape)
    if stream.read(1):
        raise ToolError("trailing_bytes")
    return out


KINDS = {"image", "depth", "mask", "matrix", "cloud"}


def checked(kind, a):
    if (not isinstance(a, np.ndarray) or not a.size or a.dtype.kind not in "buif"
            or not 1 <= a.ndim <= 3 or (a.dtype.kind == "f" and not np.isfinite(a).all())):
        raise ToolError("invalid_array")
    if kind == "image" and not (a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3):
        raise ToolError("expected_rgb8")
    if kind == "mask" and (a.ndim != 2 or a.dtype != np.bool_):
        raise ToolError("expected_boolean_mask")
    if kind == "cloud" and (a.ndim != 2 or a.shape[1] != 3):
        raise ToolError("expected_xyz")
    if kind == "depth" and (a.ndim != 2 or a.dtype.kind != "f" or np.any(a < 0)):
        raise ToolError("expected_depth_metres")
    if kind not in KINDS:
        raise ToolError("invalid_kind")


class ArtifactStore:
    def __init__(self, root, memory_mb=None):
        self.root = Path(root) / "artifacts" / uuid4().hex
        self.limit = (CONFIG.session.memory_mb if memory_mb is None else memory_mb) * 1024**2
        if not isinstance(self.limit,int) or self.limit<=0:
            raise ToolError("invalid_memory_limit")
        self.items = OrderedDict()
        self.exports = {}
        self.origins, self.producers = {}, {}
        self.writes = self.evictions = self.bytes = 0

    def put_many(self, entries):
        entries = list(entries)
        for kind, a in entries:
            checked(kind, a)
        required = sum(a.nbytes for _, a in entries)
        if required > self.limit or len(entries)>1024:
            raise ToolError("increase_session_memory")
        while self.bytes + required > self.limit or len(self.items)+len(entries)>1024:
            ref, (_, old) = self.items.popitem(last=False)
            self.bytes -= old.nbytes
            self.evictions += 1
            self.exports.pop(ref, None)
            self.origins.pop(ref,None)
            self.producers.pop(ref,None)
        refs = []
        for kind, a in entries:
            # Immutable backing even if the sensor or caller reuses its buffers.
            data = np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)
            ref = "a_" + uuid4().hex[:16]
            self.items[ref] = (kind, data)
            self.bytes += data.nbytes
            refs.append(ref)
        return refs

    def put(self, kind, array):
        return self.put_many([(kind, array)])[0]

    def get(self, ref, kind=None):
        if not isinstance(ref, str) or ref not in self.items:
            raise ToolError("unknown_or_evicted_artifact")
        name, a = self.items[ref]
        if kind and name != kind:
            raise ToolError("artifact_type_mismatch")
        self.items.move_to_end(ref)
        return a

    def describe(self, ref):
        a = self.get(ref)
        return dict(id=ref, kind=self.items[ref][0], shape=list(a.shape), dtype=str(a.dtype))

    def save(self, ref, fmt=None):
        a = self.get(ref)
        kind = self.items[ref][0]
        fmt = fmt or ("png" if kind in ("image","mask") else "npy")
        if not (fmt=="npy" or fmt=="png" and kind in ("image","mask") or fmt=="ply" and kind=="cloud"):
            raise ToolError("unsupported_export")
        memo = self.exports.setdefault(ref, {})
        if fmt in memo and memo[fmt].is_file():
            return str(memo[fmt])
        h = hashlib.blake2b(digest_size=16)
        h.update(str((kind,a.shape,a.dtype.str)).encode())
        h.update(memoryview(a).cast("B"))
        dest = self.root / (h.hexdigest()+"."+fmt)
        if not dest.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / (uuid4().hex+".tmp")
            try:
                with tmp.open("xb") as f:
                    if fmt=="png":
                        Image.fromarray(a if kind=="image" else a.astype("u1")*255).save(f,"PNG")
                    elif fmt=="npy":
                        np.save(f,a,allow_pickle=False)
                    else:
                        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                                 "property double x\nproperty double y\nproperty double z\nend_header\n"
                                 % len(a)).encode())
                        f.write(a.astype("<f8",copy=False).tobytes())
                tmp.replace(dest)
                self.writes += 1
            finally:
                tmp.unlink(missing_ok=True)
        memo[fmt] = dest
        return str(dest)
