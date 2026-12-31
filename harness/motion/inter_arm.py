"""PiPER capsule checks for a moving arm and one stationary peer. No device I/O."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from harness.perception import geometry
from harness.motion import kinematics
from harness.motion.capsules import capsule_clearances


class ArmGeometry:
    """Bind local capsule endpoints to MDH frames once per workcell."""

    def __init__(self, cell, arm, model):
        dev, dh, tcp, info = kinematics._model(cell, arm)
        if info["dh_is_offset"] != model["dh_is_offset"]:
            raise ValueError(f"{arm}: capsule model does not match PiPER firmware")
        capsules = model["capsules"]
        if info["gaps"]:
            raise ValueError(f"{arm}: {info['gaps']}")
        self.base = kinematics._transform(cell.frames.lookup("world", arm + "_base"))
        # A modified DH row is T(q=0) Rz(q). Use the same offsets as robot_fk.
        self.zero = np.stack([geometry._fk([row], [0.], None, "modified") for row in dh])
        wrist = kinematics._transform(cell.frames.lookup(arm + "_link6", dev["wrist_camera"]))
        frames = {"base": (0, np.eye(4)), "tcp": (6, tcp), "wrist": (6, wrist)}
        frames.update({f"link{i}": (i, np.eye(4)) for i in range(1, 7)})
        names, indices, points, radii = [], [], [], []
        self.reach = np.zeros(6)
        lengths = np.hypot(dh[:, 0], dh[:, 2])
        for item in capsules:
            name, r = item["name"], item["radius_m"]
            if (not isinstance(name, str) or not name or name in names or isinstance(r, bool)
                    or not math.isfinite(r) or r <= 0.):
                raise ValueError(f"Invalid capsule name or radius: {name}")
            index, mount = frames[item["frame"]]
            ends = np.asarray([item["a_m"], item["b_m"]], dtype=float)
            if ends.shape != (2, 3) or not np.isfinite(ends).all():
                raise ValueError(f"Invalid capsule endpoints: {name}")
            ends = ends @ mount[:3, :3].T + mount[:3, 3]
            names.append(name)
            indices.append(index)
            radii.append(r)
            points.append(np.column_stack((ends, [1., 1.])))
            # The distance from any downstream endpoint to axis j is bounded
            # by the sum of intervening MDH translations and its local offset.
            offset = np.max(np.linalg.norm(ends, axis=1))
            for j in range(index):
                self.reach[j] = max(self.reach[j], sum(lengths[j+1:index]) + offset)
        self.names = names
        self.indices = np.asarray(indices)
        self.points = np.asarray(points)
        self.radii = np.asarray(radii)

    def world(self, path):
        """Return (sample, capsule, xyz xyz radius) using calibrated radians."""
        c, s = np.cos(path)[..., None], np.sin(path)[..., None]
        local = np.broadcast_to(self.zero, (len(path), 6, 4, 4)).copy()
        x, y = self.zero[:, :, 0], self.zero[:, :, 1]
        local[..., 0] = c*x + s*y
        local[..., 1] = c*y - s*x
        frames = np.empty((len(path), 7, 4, 4))
        frames[:, 0] = self.base
        for i in range(6):
            frames[:, i+1] = frames[:, i] @ local[:, i]
        coords = self.points @ frames[:, self.indices, :3, :].swapaxes(-2, -1)
        out = np.empty((len(path), len(self.names), 7))
        out[..., :6] = coords.reshape(len(path), -1, 6)
        out[..., 6] = self.radii
        return out


class InterArmModel:
    """Bound clearance along each piecewise joint-linear segment, subdividing as needed."""

    def __init__(self, cell):
        config = cell.config["motion_checks"]["inter_arm"]
        if "model_error" in config:
            raise ValueError(config["model_error"])
        self.minimum = config["min_clearance_m"]
        self.drift = config["max_drift_m"]
        self.budget = config["max_samples"]
        if (any(isinstance(v, bool) or not math.isfinite(v) or v < 0.
                for v in (self.minimum, self.drift))
                or type(self.budget) is not int or self.budget < 2):
            raise ValueError("Invalid inter-arm clearance, drift or sample budget")
        arms = cell.inventory.candidates("arm")
        if len(arms) != 2:
            raise ValueError("The inter-arm check requires exactly two configured arms")
        model = config["model"]
        required = {"base_link": "base", "wrist_camera": "wrist", "gripper_base": "link6",
                    "link7": "link6", "link8": "link6", **{f"link{i}": f"link{i}" for i in range(1, 7)}}
        parts = {c["name"]: c["frame"] for c in model["capsules"]}
        if (model["model"] != "PiPER" or model["gripper_width_m"] != [0., .07]
                or any(parts.get(name) != frame for name, frame in required.items())):
            raise ValueError("Incomplete or incompatible PiPER capsule model")
        self.peers = {arms[0]: arms[1], arms[1]: arms[0]}
        self.arms = {a: ArmGeometry(cell, a, model) for a in arms}

    def check(self, arm, path_rad, peer_q_rad):
        """Adaptive check. A missing proof or exhausted budget never counts as clear."""
        start = perf_counter()
        peer = self.peers[arm]
        moving, other = self.arms[arm], self.arms[peer]
        path = np.asarray(path_rad, dtype=float)
        if path.ndim != 2 or path.shape[1] != 6 or not len(path) or not np.isfinite(path).all():
            raise ValueError("Expected at least one finite six-axis pose")
        fixed = other.world(kinematics._joints(peer_q_rad)[None])[0]
        threshold = self.minimum + self.drift + 1e-12
        result = dict(arm=arm, peer=peer, min_clearance_m=self.minimum,
                      max_drift_m=self.drift, samples=0, min_distance_m=None,
                      gaps=[], pair=None, path_fraction=None)

        def measure(q, fractions):
            clearances = capsule_clearances(moving.world(q), fixed)
            if not np.isfinite(clearances).all():
                raise ValueError("Nonfinite capsule distance")
            k, i, j = np.unravel_index(clearances.argmin(), clearances.shape)
            best = float(clearances[k, i, j])
            if result["min_distance_m"] is None or best < result["min_distance_m"]:
                result.update(min_distance_m=best, pair=[moving.names[i], other.names[j]],
                              path_fraction=float(fractions[k]))
            result["samples"] += len(q)
            return clearances.min(axis=(1, 2))

        if len(path) > self.budget:
            result["gaps"] = ["inter_arm_sample_budget"]
        else:
            f = np.linspace(0., 1., len(path))
            distances = measure(path, f)
            a, b, left, right = path[:-1], path[1:], f[:-1], f[1:]
            da, db = distances[:-1], distances[1:]
            while result["min_distance_m"] > threshold and len(a):
                # Clearance changes by at most L along a segment. At fraction t
                # it is >= max(da-tL, db-(1-t)L), hence >= (da+db-L)/2.
                length = np.abs(b-a) @ moving.reach
                uncertain = (da + db - length) <= 2*threshold
                count = int(uncertain.sum())
                if not count:
                    break
                if count + result["samples"] > self.budget:
                    result["gaps"] = ["inter_arm_sample_budget"]
                    break
                a, b, left, right, da, db = (v[uncertain] for v in (a, b, left, right, da, db))
                mid, fm = (a+b)/2, (left+right)/2
                dm = measure(mid, fm)
                a, b = np.concatenate((a, mid)), np.concatenate((mid, b))
                left, right = np.r_[left, fm], np.r_[fm, right]
                da, db = np.r_[da, dm], np.r_[dm, db]
            if result["min_distance_m"] <= threshold:
                result["gaps"] = ["inter_arm_collision" if result["min_distance_m"] <= 0.
                                  else "inter_arm_clearance"]
        result["elapsed_ms"] = (perf_counter()-start)*1000
        return result
