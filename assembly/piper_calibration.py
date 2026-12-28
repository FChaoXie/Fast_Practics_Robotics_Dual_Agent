"""Offline PiPER calibration for assembly.ports.Frame. No SDK or motion commands."""

import argparse
import json
from pathlib import Path

import numpy as np

from .piper import transform
from .ports import Frame

ROOT = Path(__file__).resolve().parent / "calibration" / "piper"
RESULT = Path(__file__).resolve().parents[1] / "result.json"
PAIRS = (("end_A", "wrist_A"), ("base_A", "D435i"),
         ("end_B", "wrist_B"), ("base_B", "D435i"),
         ("D435i_ref", "A_ref"), ("D435i_ref", "B_ref"), ("B_ref", "A_ref"))
SERIALS = {"left_wrist": "CV2B9610004M", "right_wrist": "CV2B9610000F", "main": "337122072504"}
SNAPSHOT_NAMES = {"main": "head", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
def _read(path):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("Duplicate calibration field")
        return obj
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)


def _matrix_m(raw):
    """Convert a column-vector rigid transform from mm to m, leaving rotation unchanged."""
    t = np.array(raw, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError("Invalid 4x4 transform")
    r = t[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-7) or not np.isclose(np.linalg.det(r), 1, rtol=0, atol=1e-7):
        raise ValueError("Invalid rotation")
    t[:3, 3] /= 1000
    return t


def _pair(transforms, dest, src):
    t = _matrix_m(transforms[f"T_{dest}_from_{src}"])
    inverse = _matrix_m(transforms[f"T_{src}_from_{dest}"])
    if not np.allclose(t @ inverse, np.eye(4), rtol=0, atol=1e-8):
        raise ValueError(f"Inconsistent transform pair: {dest}, {src}")
    return t


class PiperCalibration:
    """A is operator, B is observer. Historical references stay outside the world chain."""

    def __init__(self, root=ROOT, *, result=RESULT):
        a = _read(root / "arm_a.json")
        rig = _read(root / "rig_reference.json")
        for doc, mode in ((a, "A"), (rig, "rig")):
            if (
                doc["mode"] != mode
                or doc["units"] != "mm"
                or doc["metrics"]["passed"] is not True
                or doc["serials"] != list(SERIALS.values())
            ):
                raise ValueError(f"Unexpected calibration, units, quality or camera order: {mode}")
        if a["intrinsics"] != rig["intrinsics"]:
            raise ValueError("Inconsistent camera intrinsics across batches")
        self.calibration_intrinsics = dict(zip(SERIALS, a["intrinsics"], strict=True))
        # Archived files only validate provenance. The pose chain itself uses
        # the matrices in result.json, with no fallback to a past calibration.
        refs = rig["transforms"]

        b = _read(root / "b_reference.json")
        check = _read(root / "b_validation.json")
        if (
            b["scope"] != "fixed_pose_camera_pair_only"
            or b["hand_eye"] is not False
            or b["units"] != "mm"
            or b["serials"] != list(SERIALS.values())[1:]
            or check["end_pose_count"] != 1
            or check["excluded"] != list(range(1, 6))
            or b["train_ids"] != list(range(6, 17))
            or b["validation_ids"] != list(range(17, 21))
            or any(b[k] != check[k] for k in ("serials", "batch", "units", "hand_eye", "train_ids", "validation_ids"))
        ):
            raise ValueError("Inconsistent B fixed-pose reference")
        self.b_capture_main_T_right = _matrix_m(b["T_D435i_from_wrist_B_at_capture"])
        self.b_capture_pose_mm_deg = b["can_pose_mm_deg"]
        self._load_result(_read(Path(result)), {**a["transforms"], **refs})

    def _load_result(self, doc, originals):
        expected = {"wrist_A": SERIALS["left_wrist"], "wrist_B": SERIALS["right_wrist"],
                    "D435i": SERIALS["main"]}
        if doc["units"] != "mm" or doc["camera_serials"] != expected:
            raise ValueError("result.json units or camera mismatch")
        raw = doc["transforms"]
        names = {f"T_{x}_from_{y}" for a,b in PAIRS for x,y in ((a,b),(b,a))}
        if set(raw) != names or set(doc["matrix_descriptions"]) != names:
            raise ValueError("result.json must contain the seven named transform pairs")
        self.transforms_m = {}
        self.scope = {}
        for name in sorted(names):
            dest, src = name[2:].split("_from_")
            t = _pair(raw, dest, src)
            if name in originals and not np.allclose(t, _matrix_m(originals[name]), rtol=0, atol=1e-8):
                raise ValueError(f"result.json disagrees with verified source: {name}")
            t.setflags(write=False)
            self.transforms_m[name] = t
            self.scope[name] = "reference_only" if "_ref" in name else "operational"
        t = self.transforms_m
        self.end_A_T_left_wrist = t["T_end_A_from_wrist_A"]
        self.end_B_T_right_wrist = t["T_end_B_from_wrist_B"]
        self.operator_T_main = t["T_base_A_from_D435i"]
        self.reference_main_T_left = t["T_D435i_ref_from_A_ref"]
        self.reference_main_T_right = t["T_D435i_ref_from_B_ref"]
        if not np.allclose(self.reference_main_T_right @ t["T_B_ref_from_A_ref"],
                           self.reference_main_T_left, rtol=0, atol=1e-8):
            raise ValueError("result.json reference loop does not close")
        self.base_A_T_base_B = self.operator_T_main @ t["T_D435i_from_base_B"]
        self.base_B_T_base_A = t["T_base_B_from_D435i"] @ t["T_D435i_from_base_A"]
        if not np.allclose(self.base_A_T_base_B @ self.base_B_T_base_A, np.eye(4), rtol=0, atol=1e-8):
            raise ValueError("Inconsistent dual-base chain")
        self._validation_b = doc.get("validation", {}).get("arm_B")

    @property
    def b_validated_for_motion(self):
        """Only the physical writer needs the batch's independent validation."""
        return self._validation_b == "accepted"

    def observer_mounts(self):
        return self.base_A_T_base_B.copy(), self.end_B_T_right_wrist.copy()

    def operator_T_camera(self, camera, *, can_A_mm_deg=None, can_B_mm_deg=None):
        """Camera to A base, metres. Supply the exposure-matched CAN end pose, never TCP."""
        if camera == "main":
            return self.operator_T_main.copy()
        if camera == "right_wrist":
            base, mount = self.observer_mounts()
            pose = np.asarray(can_B_mm_deg, dtype=float)
        elif camera == "left_wrist":
            base, mount = np.eye(4), self.end_A_T_left_wrist
            pose = np.asarray(can_A_mm_deg, dtype=float)
        else:
            raise KeyError(camera)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError("需要与曝光对应的本臂 CAN 末端位姿 [x,y,z,rx,ry,rz]，单位 mm、deg")
        base_T_end = transform(np.r_[pose[:3] / 1000, np.deg2rad(pose[3:])])
        return base @ base_T_end @ mount

    def frame(self, camera, serial, rgbd, stamp, *, can_A_mm_deg=None, can_B_mm_deg=None):
        """Create a project Frame from aligned, rectified RGB-D with its actual pixel K."""
        if SERIALS[camera] != serial:
            raise ValueError("Camera serial mismatch")
        rgbd.check(True)
        t = self.operator_T_camera(camera, can_A_mm_deg=can_A_mm_deg, can_B_mm_deg=can_B_mm_deg)
        return Frame(rgbd.rgb, rgbd.depth_m, rgbd.K, stamp, t)


def load_snapshot(folder):
    """Read ./piper-dual output as local RGBD, without assuming synchronized CAN poses."""
    from dual_agent.vision_tools import RGBD

    folder = Path(folder)
    meta = _read(folder / "status.json")
    views = {}
    for name, key in SNAPSHOT_NAMES.items():
        path = folder / key
        record = meta["cameras"][key]
        if record["serial"] != SERIALS[name]:
            raise ValueError(f"Unexpected serial for {name}")
        view = RGBD.load(path / "rgb.png", path / "depth_m.npy", path / "intrinsics.txt", units_per_m=1)
        view.check(True)
        if list(view.rgb.shape[1::-1]) != record["size"]:
            raise ValueError(f"Resolution mismatch for {name}")
        views[name] = view
    return views


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Local aligned RGB-D snapshot directory with status.json")
    args = parser.parse_args()
    cal = PiperCalibration()
    print("A 操作臂 · B 观察臂 · 标定数据离线检查，平移单位 m")
    print("A CAN 末端 ← A 腕机\n", cal.end_A_T_left_wrist)
    print("A 基座 ← D435i\n", cal.operator_T_main)
    print("result.json 正逆与三机参考闭环通过。双基座用途", cal.scope["T_base_B_from_D435i"])
    print(json.dumps(cal.scope, indent=2))
    if args.snapshot:
        for name, view in load_snapshot(args.snapshot).items():
            print(name, SERIALS[name], view.rgb.shape, f"有效深度 {np.mean(view.depth_m > 0):.1%}")
