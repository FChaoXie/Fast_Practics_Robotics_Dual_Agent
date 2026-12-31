"""Workcell composition. No model, task, or device SDK is needed to read the inventory."""
from __future__ import annotations

import hashlib
import json
from collections import deque
from functools import cached_property
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

# Existing receipts include the calibration revision, which also hashes labels.
# Preserve the two original revisions only for these exact English translations.
# Any change to geometry, offsets, or other revision inputs still gets a new ID.
_TRANSLATED_REVISIONS = {
    "65a9c1fcb7d88e4a156447323329705153e656973cd937abd2206244aca58120": "e571b7898c881f0a",  # piper
    "bf60ca152cf6f8c0d8078cfd4d0d039d7e5b8cd9379f48be11779a0576f86a92": "49bff5f24b0f7206",  # piper_left
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_cell(name):
    """Read a named or explicit station file and its adjacent calibration, without device I/O."""
    path = Path(name).expanduser()
    if not path.is_file() and path.parent == Path("."):
        path = ROOT / "configs" / (path.name if path.suffix == ".json" else f"{path.name}.json")
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    missing = [k for k in ("workcell_id", "platform", "devices") if k not in config]
    if missing:
        raise ValueError(f"{path} is missing workcell fields {', '.join(missing)}")
    if not isinstance(config["devices"], list):
        raise ValueError("devices must be an array")
    seen = set()
    for i, device in enumerate(config["devices"]):
        required = ("id", "kind", "driver") if config["platform"] == "piper" else ("id", "kind")
        if not isinstance(device, dict) or not all(isinstance(device.get(k), str)
                                                   and device[k].strip() for k in required):
            raise ValueError(f"devices[{i}] requires nonempty fields {', '.join(required)}")
        if device["id"] in seen:
            raise ValueError(f"Duplicate device ID {device['id']}")
        seen.add(device["id"])
    calibration = read_json(path.parent / config["calibration"]) if config.get("calibration") else {}
    if config.get("kinematics_file"):
        models = read_json(path.parent / config["kinematics_file"])
        if not isinstance(models, dict):
            raise ValueError("kinematics_file must contain an object keyed by device ID")
        for device in config["devices"]:
            if device["kind"] == "arm" and device["id"] in models:
                if "kinematics" in device:
                    raise ValueError(f"{device['id']} has two kinematics definitions")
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
        self._config = config
        self.platform = config.get("platform")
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

    @property
    def motion_checks(self):
        return self._config.get("motion_checks", {})

    @property
    def feedback_monitor(self):
        return self._config.get("feedback_monitor", {})

    @property
    def inter_arm(self):
        return "inter_arm" in self.motion_checks

    @property
    def _piper_station(self):
        return self.platform == "piper" and bool(self.candidates("arm", driver="piper"))

    @property
    def guarded_dispatch(self):
        return self.inter_arm or self._piper_station or bool(self.motion_checks.get("enabled"))

    def dispatch_configuration_gap(self):
        """Static prerequisites shared by discovery and motion. Stop remains independent."""
        if not self.guarded_dispatch:
            return None
        arms = self.candidates("arm")
        checked = self.motion_checks.get("enabled") is True
        modeled = [arm for arm in arms if self.devices[arm].get("kinematics")]
        if self.inter_arm or (self._piper_station and len(arms) > 1):
            # The available capsule model has exactly one stationary peer.
            # Omitting the model must never downgrade a PiPER bench to single-arm checks.
            spec = self.motion_checks.get("inter_arm")
            if (not checked or len(arms) != 2 or len(modeled) != 2
                    or not isinstance(spec, dict) or not spec.get("model") or "model_error" in spec):
                return "inter_arm_configuration"
        if not checked or not modeled:
            return "active_arm_configuration"
        return None

    def resolve_roles(self, requirements=None):
        """Expose the planner's default roles without reserving unused devices."""
        roles = {role: self.aliases[role] for role in ("operator", "observer")
                 if self.aliases.get(role) in self.devices}
        if requirements is not None:
            roles.update(self.bind(requirements))
        return roles

    def bind(self, requirements):
        pools = {}
        named = set()
        for role, need in requirements.items():
            if isinstance(need, str):
                pools[role] = self.candidates(id=self.aliases.get(need, need))
            else:
                pools[role] = self.candidates(**need)
                preferred = self.aliases.get(role)
                if preferred in pools[role]:
                    named.add(role)
                elif need.get("kind") == "arm":
                    preferred = self.aliases.get("operator")
                if preferred in pools[role]:
                    pools[role].remove(preferred)
                    pools[role].insert(0, preferred)
        # Assign named roles before a generic arm can claim their preferred
        # device. Keep all compatible candidates for backtracking.
        order = sorted(pools, key=lambda role: (role not in named, len(pools[role])))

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
        if kind == "arm" and self.aliases.get("operator") in choices:
            return self.aliases["operator"]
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
        digest = hashlib.sha256(json.dumps(revision_data, sort_keys=True).encode()).hexdigest()
        self.revision = _TRANSLATED_REVISIONS.get(digest, digest[:16])
        self.inventory = Inventory(config, self.calibration)
        self.frames = Frames(config, self.calibration)
        self.backend = backend if backend is not None else self._backend(config["platform"])

    def execution_profile(self):
        """Bind a resumable plan to the effective devices, frames and command policy.

        Workcell IDs deliberately span several deployments of the same bench so
        they can share motion locks. They cannot identify an execution profile.
        Device order is significant for unqualified role selection.
        """
        inv = self.inventory
        backend = type(self.backend)
        profile = dict(platform=inv.platform, calibration=self.revision,
                       backend=f"{backend.__module__}.{backend.__qualname__}",
                       roles=inv.resolve_roles(), devices=list(inv.devices))
        # Drivers can retain their original device dictionaries, while role
        # selection and planning use metadata merged by Inventory.
        state = dict(profile=profile, aliases=inv.aliases, devices=inv.devices,
                     cell=self.id, platform=self.config["platform"],
                     driver_devices=self.config["devices"], calibration=self.calibration,
                     model_path=self.config.get("model_path"), inter_arm=inv.inter_arm,
                     reference_frame=self.frames.reference,
                     frames=self.config.get("frames", []),
                     motion_checks=self.config.get("motion_checks", {}),
                     feedback_monitor=self.config.get("feedback_monitor", {}))
        def encode(value):
            if isinstance(value, (np.ndarray, np.generic)):
                return value.tolist()
            if isinstance(value, Path):
                return str(value)
            raise TypeError(f"Unsupported execution profile value: {type(value).__name__}")

        payload = json.dumps(state, sort_keys=True, default=encode, separators=(",", ":"))
        return dict(profile, fingerprint=hashlib.sha256(payload.encode()).hexdigest())

    @cached_property
    def inter_arm(self):
        """Compile the stationary geometry once, without reading any devices."""
        from harness.motion.inter_arm import InterArmModel
        return InterArmModel(self)

    def _backend(self, platform):
        if platform == "piper":
            from harness.adapters.hardware import Hardware
            return Hardware(self.config, self.calibration)
        if platform == "mujoco":
            from harness.adapters.mujoco import Mujoco
            return Mujoco(self.config, self.calibration)
        from harness.adapters.synthetic import Replay, Sim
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
