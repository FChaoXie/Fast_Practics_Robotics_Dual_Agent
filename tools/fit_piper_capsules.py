"""Fit and verify radii for the axes in configs/piper_capsules.json, offline.

Run ./run.sh python -m tools.fit_piper_capsules /path/to/src/piper_description
using the Git revision listed in the config. No meshes or ROS needed at runtime.
Each STL has one convex enclosing capsule. Checking its vertices covers all
triangles, and both extreme translations cover the entire prismatic stroke.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from harness.geometry import solve_fk
from harness.kinematics import piper_mdh


def _origin(node):
    origin = node.find("origin")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
    T[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
    return T


def _vertices(root, link):
    mesh = link.find("collision/geometry/mesh")
    if len(link.findall("collision")) != 1 or mesh.get("scale") or not np.array_equal(
            _origin(link.find("collision")), np.eye(4)):
        raise ValueError("Expected one unscaled, link-local collision mesh")
    name = Path(mesh.get("filename")).name
    path = root / "meshes" / name if (root / "meshes").is_dir() else root / name
    # Binary STL consists of an 80-byte header, a uint32 count and 50-byte triangles.
    count = int(np.fromfile(path, "<u4", count=1, offset=80)[0])
    if not count or path.stat().st_size != 84 + 50 * count:
        raise ValueError(f"Expected a complete binary STL at {path}")
    tri = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    return np.fromfile(path, tri, offset=84)["points"].reshape(-1, 3).astype(float)


def _models(root, config):
    folder = root / "urdf" if (root / "urdf").is_dir() else root
    model = ET.parse(folder / "piper_description.urdf")
    joints = {j.find("child").get("link"): j for j in model.findall("joint")}
    links = {link.get("name"): link for link in model.findall("link")}
    parent = "base_link"
    yield parent, "base", _vertices(root, links[parent]), 0.
    dp = dR = 0.
    for i, row in enumerate(piper_mdh(config["dh_is_offset"]), 1):
        name = f"link{i}"
        j = joints[name]
        if (j.get("type") != "revolute" or j.find("parent").get("link") != parent
                or not np.array_equal(np.fromstring(j.find("axis").get("xyz"), sep=" "), [0, 0, 1])):
            raise ValueError(f"Unexpected kinematic chain at {name}")
        # Both descriptions post-multiply each joint origin by the same Rz(q).
        # Norm bounds propagate to *any* q, including between trajectory samples.
        U, M = _origin(j), np.array(solve_fk([row], [0.], convention="modified"))
        dp += np.linalg.norm(U[:3, 3] - M[:3, 3]) + dR * np.linalg.norm(U[:3, 3])
        dR += np.linalg.norm(U[:3, :3] - M[:3, :3], ord=2)
        points = _vertices(root, links[name])
        yield name, name, points, dp + dR * np.linalg.norm(points, axis=1).max()
        parent = name

    mount = joints["gripper_base"]
    if (mount.get("type") != "fixed" or mount.find("parent").get("link") != "link6"
            or not np.array_equal(_origin(mount), np.eye(4))):
        raise ValueError("Expected a gripper mounted directly on link6")
    for name in ("gripper_base", "link7", "link8"):
        points = _vertices(root, links[name])
        if name != "gripper_base":
            j = joints[name]
            T = _origin(j)
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            limits = [float(j.find("limit").get(key)) for key in ("lower", "upper")]
            if (j.get("type") != "prismatic" or j.find("parent").get("link") != "gripper_base"
                    or sorted(2 * abs(q) for q in limits) != config["gripper_width_m"]):
                raise ValueError(f"Unexpected gripper stroke at {name}")
            points = np.vstack([(points + axis * q) @ T[:3, :3].T + T[:3, 3] for q in limits])
        yield name, "link6", points, dp + dR * np.linalg.norm(points, axis=1).max()
    # The entire camera lies within one diagonal of any point in its housing.
    yield "wrist_camera", "wrist", np.zeros((1, 3)), np.linalg.norm([.042, .042, .023])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]
                        / "configs" / "piper_capsules.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    capsules = {c["name"]: c for c in config["capsules"]}
    print("Part                 vertices    required mm   configured mm")
    for name, frame, points, allowance in _models(args.description, config):
        c = capsules[name]
        a, b = np.array(c["a_m"]), np.array(c["b_m"])
        line = b - a
        t = np.clip(((points - a) @ line) / (line @ line), 0., 1.)
        radius = np.linalg.norm(points - a - t[:, None] * line, axis=1).max() + allowance + .001
        print(f"{name:20s} {len(points):8d} {radius*1000:14.4f} {c['radius_m']*1000:15.4f}")
        if frame != c["frame"] or not radius <= c["radius_m"]:
            raise SystemExit(f"Insufficient coverage or incorrect frame for {name}")


if __name__ == "__main__":
    main()
