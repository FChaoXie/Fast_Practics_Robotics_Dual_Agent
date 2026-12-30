"""Inspect PiPER DH settings offline, or request firmware IDs without enabling motion."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time

import numpy as np

from harness import Workcell, read_cell
from harness.adapters.hardware import Piper
from harness.cell import Inventory
from harness.geometry import solve_fk
from harness.kinematics import firmware_model, piper_mdh, robot_fk


def read_firmware(device, calibration):
    # ConnectPort requests the firmware ID during PiperInit. Never send motion or enable.
    with closing(Piper(device, calibration)) as driver:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            version = driver.bus.GetPiperFirmwareVersion()
            # The SDK can expose a prefix while CAN frames are still arriving.
            if isinstance(version, str) and version.startswith("S-V") and len(version) >= 8:
                return version
            time.sleep(.05)
    raise TimeoutError("No PiPER firmware ID received")


def compare_samples(cell, arms, samples):
    """Evaluate the same measured TCP points with and without the saved zero offsets."""
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a nonempty JSON array of static measurements")
    errors = {}
    for sample in samples:
        arm = sample["arm"]
        if arm not in arms:
            raise ValueError(f"Unexpected arm in measurement: {arm}")
        raw = np.asarray(sample["q_raw_rad"], dtype=float)
        xyz = np.asarray(sample["tcp_base_m"], dtype=float)
        if raw.shape != (6,) or xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Expected six raw joint angles and three finite measured TCP coordinates")
        offset = np.deg2rad(cell.calibration["joint_offset_deg"][arm])
        if offset.shape != (6,):
            raise ValueError(f"Expected six joint offsets for {arm}")
        row = errors.setdefault(arm, {"without_offsets": [], "with_offsets": []})
        for key, q in (("without_offsets", raw), ("with_offsets", raw + offset)):
            fit = robot_fk(cell, arm, q)
            if fit["gaps"]:
                raise ValueError(fit["gaps"])
            predicted = np.asarray(fit["T_base_tcp"])[:3, 3]
            row[key].append(float(1000 * np.linalg.norm(predicted - xyz)))
    return {arm: {key: dict(n=len(values), median_mm=float(np.median(values)),
                            p90_mm=float(np.percentile(values, 90)), max_mm=max(values))
                  for key, values in row.items()} for arm, row in errors.items()}


def inspect(platform, arm=None, read=False, samples=None):
    if read and samples is not None:
        raise ValueError("Evaluate saved measurements offline, separately from CAN queries")
    config, cal = read_cell(platform)
    inv = Inventory(config, cal)
    arms = inv.candidates("arm", driver="piper", dof=6)
    if arm is not None:
        key = inv.choose("arm", arm)
        if key not in arms:
            raise ValueError(f"Not a PiPER arm: {arm}")
        arms = [key]
    if not arms:
        raise ValueError("No PiPER arms configured")
    report = {}
    for key in arms:
        device = inv.devices[key]
        model = device["kinematics"]
        flag = model["dh_is_offset"]
        T = solve_fk(piper_mdh(flag), [0.] * 6, convention="modified")
        row = dict(model, configured_model_matches_firmware=firmware_model(model.get("firmware")) == flag,
                   zero_model_link6_mm=(np.asarray(T)[:3, 3] * 1000).round(6).tolist(),
                   joint_offset_deg=cal.get("joint_offset_deg", {}).get(key))
        report[key] = row
        if read:
            try:
                version = read_firmware(device, cal)
                inferred = firmware_model(version)
                row.update(reported_firmware=version, firmware_nominal_dh_is_offset=inferred,
                           same_nominal_model=None if inferred is None else inferred == flag)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
    if samples is not None:
        with Workcell(config, cal) as cell:
            for key, stats in compare_samples(cell, arms, samples).items():
                report[key]["tcp_position_error"] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", default="piper")
    parser.add_argument("--arm", help="Arm ID or alias, defaults to all configured PiPER arms")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--samples", type=Path, help="Offline JSON array of arm, q_raw_rad, tcp_base_m")
    mode.add_argument("--read-firmware", action="store_true",
                      help="Open CAN and query firmware. Never changes configuration.")
    args = parser.parse_args()
    samples = None
    if args.samples:
        samples = json.loads(args.samples.read_text(encoding="utf-8"))
        if not isinstance(samples, list):
            parser.error("--samples requires a JSON array")
    rows = inspect(args.platform, args.arm, args.read_firmware, samples)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(any(not row["configured_model_matches_firmware"] or
                   (args.read_firmware and row.get("same_nominal_model") is not True)
                   for row in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
