"""Workcell composition. No model, task, or device SDK is needed to read the inventory."""
from __future__ import annotations

import hashlib
import json
from collections import deque
from functools import cached_property
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_cell(name):
    """Read a named or explicit station file and its adjacent calibration, without device I/O."""
    path = Path(name).expanduser()
    if not path.is_file() and path.parent == Path("."):
        path = ROOT / "configs" / (path.name if path.suffix == ".json" else f"{path.name}.json")
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path} 需要 JSON 对象")
    missing = [k for k in ("workcell_id", "platform", "devices") if k not in config]
    if missing:
        raise ValueError(f"{path} 缺少工位参数 {', '.join(missing)}")
    if not isinstance(config["devices"], list):
        raise ValueError("devices 需要设备数组")
    seen = set()
    for i, device in enumerate(config["devices"]):
        required = ("id", "kind", "driver") if config["platform"] == "piper" else ("id", "kind")
        if not isinstance(device, dict) or not all(isinstance(device.get(k), str)
                                                   and device[k].strip() for k in required):
            raise ValueError(f"devices[{i}] 需要非空字段 {', '.join(required)}")
        if device["id"] in seen:
            raise ValueError(f"重复的设备 ID {device['id']}")
        seen.add(device["id"])
    calibration = read_json(path.parent / config["calibration"]) if config.get("calibration") else {}
    if config.get("kinematics_file"):
        models = read_json(path.parent / config["kinematics_file"])
        if not isinstance(models, dict):
            raise ValueError("kinematics_file 需要按设备 ID 索引的对象")
        for device in config["devices"]:
            if device["kind"] == "arm" and device["id"] in models:
                if "kinematics" in device:
                    raise ValueError(f"{device['id']} 运动学模型重复配置")
                device["kinematics"] = models[device["id"]]
    checks = config.get("motion_checks", {})
    if "inter_arm" in checks:
        spec = checks["inter_arm"]
        # A missing capsule file must block guarded moves, not stop requests.
        try:
            spec["model"] = read_json(path.parent / spec["model_file"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            checks["inter_arm"] = {"model_error": str(exc)}
    config["directory"] = str(path.resolve().parent)
    return config, calibration


class Inventory:
    """Assign distinct devices within a phase. Later phases can reuse them."""

    def __init__(self, config, calibration):
        self.devices = {}
        self.platform = config.get("platform")
        self.motion_checks = config.get("motion_checks", {})
        self.feedback_monitor = config.get("feedback_monitor", {})
        self.inter_arm = "inter_arm" in self.motion_checks
        self.aliases = dict(config.get("aliases", {}))
        for device in config["devices"]:
            key = device["id"]
            meta = calibration.get("arms", {}).get(key, calibration.get("cameras", {}).get(key, {}))
            self.devices[key] = {**meta, **device}
            if meta.get("alias"):
                self.aliases[meta["alias"]] = key

    def candidates(self, kind=None, **needs):
        return [key for key, dev in self.devices.items()
                if (kind is None or dev["kind"] == kind)
                and all(dev.get(attr) == value for attr, value in needs.items())]

    def bind(self, requirements):
        pools = {}
        for role, need in requirements.items():
            if isinstance(need, str):
                pools[role] = self.candidates(id=self.aliases.get(need, need))
            else:
                pools[role] = self.candidates(**need)
        order = sorted(pools, key=lambda role: len(pools[role]))

        def match(mapping):
            if len(mapping) == len(order):
                return mapping
            role = order[len(mapping)]
            for key in pools[role]:
                if key not in mapping.values():
                    found = match({**mapping, role: key})
                    if found is not None:
                        return found
            return None

        result = match({})
        if result is None:
            raise LookupError(f"no distinct assignment for roles {pools}")
        return result

    def choose(self, kind, key=None, **needs):
        if key is not None:
            return self.aliases.get(key, key)
        choices = self.candidates(kind, **needs)
        if not choices:
            raise LookupError(f"no {kind} with {needs}")
        return choices[0]


class Frames:
    """Column vectors and metres. Dynamic transforms are scoped to one observation."""

    def __init__(self, config, calibration):
        self.static = {}
        self.reference = config.get("reference_frame", "world")
        if self.reference != "world":
            self.static["world", self.reference] = np.eye(4)
        # Frame IDs contain underscores. Split at a full frame boundary.
        names = set(calibration.get("cameras", {}))
        for arm in calibration.get("arms", {}):
            names.update(f"{arm}_{part}" for part in ("base", "link6", "tcp"))
        for key, matrix in calibration.get("transforms_m", {}).items():
            a, b = next((a, key[len(a)+3:]) for a in names
                        if key.startswith(f"T_{a}_") and key[len(a)+3:] in names)
            self.static[a, b] = np.asarray(matrix, dtype=float)
        for arm, spec in calibration.get("arms", {}).items():
            flange, tcp, cam = f"{arm}_link6", f"{arm}_tcp", spec.get("wrist_camera")
            if (flange, cam) in self.static and (tcp, cam) in self.static:
                self.static[flange, tcp] = self.static[flange, cam] @ np.linalg.inv(self.static[tcp, cam])
        for item in config.get("frames", []):
            self.static[item["target"], item["source"]] = np.array(item["matrix"], dtype=float)

    def lookup(self, target, source, *, poses=None, frame=None):
        edges = dict(self.static)
        for arm, pose in (poses or {}).items():
            if "T_world_base" in pose:
                edges["world", f"{arm}_base"] = np.asarray(pose["T_world_base"])
            for name in ("link6", "tcp"):
                if f"T_base_{name}" in pose:
                    edges[f"{arm}_base", f"{arm}_{name}"] = np.asarray(pose[f"T_base_{name}"])
        if frame is not None and frame.get("T_world_camera") is not None:
            edges["world", frame["camera"]] = np.asarray(frame["T_world_camera"])
        graph = {}
        for (dst, src), mat in edges.items():
            graph.setdefault(src, {})[dst] = mat
            graph.setdefault(dst, {})[src] = np.linalg.inv(mat)
        queue, seen = deque([(source, np.eye(4))]), {source}
        while queue:
            name, transform = queue.popleft()
            if name == target:
                return transform
            for neighbor, mat in graph.get(name, {}).items():
                if neighbor not in seen:
                    queue.append((neighbor, mat @ transform))
                    seen.add(neighbor)
        raise LookupError(f"no transform {target} <- {source} for this observation")


class Workcell:
    def __init__(self, config, calibration=None, backend=None):
        self.config = config
        self.id = config["workcell_id"]
        self.calibration = calibration or {}
        models = {d["id"]: d["kinematics"] for d in config["devices"] if "kinematics" in d}
        revision_data = [self.calibration, models] if models else self.calibration
        if "inter_arm" in config.get("motion_checks", {}):
            revision_data = [revision_data, config["motion_checks"]["inter_arm"],
                             config.get("frames", []), config.get("reference_frame")]
        self.revision = hashlib.sha256(json.dumps(revision_data, sort_keys=True).encode()).hexdigest()[:16]
        self.inventory = Inventory(config, self.calibration)
        self.frames = Frames(config, self.calibration)
        self.backend = backend if backend is not None else self._backend(config["platform"])

    @cached_property
    def inter_arm(self):
        """Compile the stationary geometry once, without reading any devices."""
        from .inter_arm import InterArmModel
        return InterArmModel(self)

    def _backend(self, platform):
        if platform == "piper":
            from .adapters.hardware import Hardware
            return Hardware(self.config, self.calibration)
        if platform == "mujoco":
            from .adapters.mujoco import Mujoco
            return Mujoco(self.config, self.calibration)
        from .adapters.synthetic import Replay, Sim
        return {"sim": Sim, "replay": Replay}[platform](self.config, self.calibration)

    def capture(self, camera, **options):
        key = self.inventory.choose("camera", camera)
        frame = dict(self.backend.call(key, "capture", **options), camera=key, calibration_version=self.revision)
        if frame.get("T_world_camera") is None:
            try:
                frame["T_world_camera"] = self.frames.lookup("world", key)
            except LookupError:
                pass  # A wrist image still supports single-camera measurements.
        return frame

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.backend.close()
