"""Dual PiPER session. Read-only by default. Never enables arms, homes or resets."""
import argparse
from contextlib import ExitStack
import json
import os
import multiprocessing
from pathlib import Path
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np

from assembly.piper_calibration import PiperCalibration, SERIALS
from assembly.piper_host import configuration, load_profile, open_station
from dual_agent.config import CONFIG
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError

MONITOR_RUNS = Path(__file__).resolve().parents[1] / "runs" / "piper_live"


def local_runtime():
    """Check the local RGB-D profiles and package metadata without loading native SDKs."""
    from assembly.piper_cameras import camera_models
    packages = {}
    for package in ("python-can", "piper_sdk", "pyrealsense2", "pyorbbecsdk2"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    cameras = {name: dict(size=list(model.shape[::-1]), depth_unit_m=model.unit)
               for name, model in camera_models().items()}
    return dict(python=sys.executable, packages=packages, registration=cameras)


def motion_blocked_message(blockers):
    """Distinguish incomplete station data from a malformed command line."""
    remaining = list(blockers)
    lines = [f"physical_motion_blocked · 真机任务未启动，{len(remaining)} 项配置未通过。"]
    if "arm_B_hand_eye_and_base_unvalidated" in remaining:
        remaining.remove("arm_B_hand_eye_and_base_unvalidated")
        lines.append("已从 result.json 接入 B 臂手眼和基座坐标。真机写入仍要求独立的标定验收记录。")
    if remaining:
        lines.append("请核对 assembly/rig_real.json 中的实测值和工位复核状态。")
    if "speed_profile_unverified" in remaining:
        remaining.remove("speed_profile_unverified")
        lines.append("  速度档位与两项速度上限仍为估计值（speed_basis），需实测对应关系。")
    if "grip_max_feedback_Nm" in remaining:
        remaining.remove("grip_max_feedback_Nm")
        lines.append("  grip_max_feedback_Nm 需要夹爪扭矩反馈阈值。SDK 夹爪示例给出的是指令值。")
    for role, label in (("operator", "A 臂"), ("observer", "B 臂")):
        fields = [key for key in remaining if key.startswith(role + ":")]
        if fields:
            lines.append(f"  {label}（{role}）  " + "、".join(k.split(":",1)[1] for k in fields))
            remaining = [key for key in remaining if key not in fields]
    for label, keys in (
        ("连杆间距与速度", ("min_link_distance_m", "joint_rate_percent",
                         "joint_speed_limit_rad_s", "tcp_speed_limit_m_s")),
        ("夹爪开度与扭矩", ("grip_min_width_m", "grip_effort_mNm")),
    ):
        fields = [key for key in keys if key in remaining]
        if fields:
            lines.append(f"  {label}  " + "、".join(fields))
            remaining = [key for key in remaining if key not in fields]
    if "rig_not_reviewed" in remaining:
        remaining.remove("rig_not_reviewed")
        lines.append("  工位尚未复核（reviewed）。")
    if remaining:
        lines.append("  其他配置问题  " + "、".join(remaining))
    lines.append("字段说明见 PIPER_BACKEND.md 第 2、3 节。本次启动未连接设备或调用在线模型。")
    return "\n".join(lines) + "\n"


def inspect(session, cameras):
    report = dict(workcell=session.call_tool("get_workcell"),
                  state=session.call_tool("get_robot_state"))
    if cameras:
        report["views"] = {}
        for name in report["workcell"]["cameras"]:
            frame = session.call_tool("capture", camera=name)
            meta = session.call_tool("get_camera", frame=frame)
            report["views"][name] = dict(
                shape=meta["shape"], stamp_source=meta["stamp_source"],
                synchronized=meta["synchronized"], world_pose=meta["operator_T_camera"] is not None,
                quality=session.call_tool("evaluate_view", frame=frame))
    return report


def _sample(motion):
    """Never journal a growing stream of robot states or issue a motion ticket."""
    states = motion.get_robot_state()
    checks = {}
    for role, state in states.items():
        try:
            checks[role] = motion.preview_motion("move_j", role, state["q"])
        except ToolError as exc:
            checks[role] = dict(status="blocked", error=str(exc))
    return dict(states=states, checks=checks)


def _capture_once(cal, path):
    """Run the native camera SDK only in a short-lived process."""
    from assembly.piper_cameras import open_cameras
    with open_cameras(calibration=cal) as source:
        frames = source.capture()
        np.savez(path, stamps=[frames[k].stamp for k in SERIALS],
                 **{k:frames[k].rgb for k in SERIALS})


def _startup_snapshot(trace, cal):
    # Some native UVC handles remain open even after pipeline.stop(). Wait for
    # the process to exit before publishing the snapshot and starting the loop.
    with TemporaryDirectory(prefix="piper-snapshot-") as folder:
        path = Path(folder)/"frames.npz"
        child = multiprocessing.get_context("spawn").Process(target=_capture_once, args=(cal,path))
        child.start()
        try:
            child.join(timeout=30)
            if child.exitcode is None:
                raise TimeoutError("camera_startup_timeout")
            if child.exitcode != 0:
                raise RuntimeError("camera_startup_failed")
        finally:
            if child.is_alive():
                child.kill()
                child.join()
            child.close()
        with np.load(path,allow_pickle=False) as data:
            views = {k:SimpleNamespace(rgb=data[k],stamp=t)
                     for k,t in zip(SERIALS,data["stamps"],strict=True)}
        trace.snapshot(views, label="启动时三机快照，未同步")


def watch(cal, profile, cameras):
    """Keep only the latest arm readings. Release the cameras after one snapshot."""
    agent = DualAgent(runs=MONITOR_RUNS, planner="local", monitor=True)
    with open_station(preview=True, calibration=cal, profile=profile) as cell, \
            agent.session(cell, allow_motion=False, on_pause=None, title="双 PiPER · 只读现场监控") as s:
        trace = s.trace
        if not trace or not trace.url:
            raise RuntimeError("local_monitor_not_available")
        if cameras:
            try:
                _startup_snapshot(trace, cal)
            except Exception as exc:
                trace.emit("warning", warning=f"启动快照不可用 · {type(exc).__name__}")
        latest = trace.path / "live.json"
        tmp = latest.with_suffix(".tmp")
        while True:
            try:
                data = _sample(s.motion)
            except (OSError, RuntimeError, ValueError, ToolError) as exc:
                data = dict(error=str(exc)[:200])
            data["at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
            tmp.replace(latest)
            time.sleep(1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", action="store_true", help="open the optional RGB-D adapter")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="offline configuration report only")
    modes.add_argument("--preview", action="store_true", help="allow non-writing preflight")
    modes.add_argument("--watch", action="store_true", help="watch passive feedback on localhost, optional startup snapshot")
    modes.add_argument("--allow-motion", action="store_true", help="authorize physical motion for this brief")
    parser.add_argument("--brief", help="explicitly request online reasoning")
    parser.add_argument("--allow-images", action="store_true", help="allow requested images with --brief")
    parser.add_argument("--monitor", action=argparse.BooleanOptionalAction, default=True,
                        help="record --brief tasks and local image previews in the read-only viewer")
    parser.add_argument("--max-requests", type=int, default=CONFIG.assembly_agent.max_requests,
                        help="planner rounds per task (assembly_agent default)")
    parser.add_argument("--max-calls", type=int, default=CONFIG.assembly_agent.max_calls,
                        help="tool calls per task (assembly_agent default)")
    args = parser.parse_args()
    if min(args.max_requests, args.max_calls) < 1:
        parser.error("planning and tool budgets must be positive")
    if args.watch and not args.monitor:
        parser.error("--watch requires the monitor")
    if args.allow_images and not (args.brief and args.cameras):
        parser.error("--allow-images requires --brief and --cameras")
    if args.check and (args.cameras or args.brief):
        parser.error("--check is offline")
    if args.watch and args.brief is not None:
        parser.error("--watch is local and read-only")
    if args.allow_motion and not (args.brief and args.brief.strip()):
        parser.error("--allow-motion requires --brief")
    cal, profile = PiperCalibration(), load_profile()
    config = configuration(cal, profile)
    if args.check:
        config["local_runtime"] = local_runtime()
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    if args.watch:
        return watch(cal, profile, args.cameras)
    if args.allow_motion and config["static_blockers"]:
        parser.exit(2, motion_blocked_message(config["static_blockers"]))
    with ExitStack() as stack:
        output = sys.stdout
        if args.cameras:
            # The native Orbbec SDK writes diagnostics directly to fd 1, even on import.
            output = stack.enter_context(os.fdopen(os.dup(1), "w", encoding="utf8"))
            os.dup2(2, 1)
            stack.callback(os.dup2, output.fileno(), 1)
        folder = stack.enter_context(TemporaryDirectory(prefix="dual-feedback-"))
        agent = DualAgent(runs=Path(folder), planner="auto" if args.brief else "local",
                          monitor=bool(args.brief and args.monitor))
        if args.brief and agent.reasoning.provider is None:
            parser.error("online planner not configured")
        cameras = None
        if args.cameras:
            from assembly.piper_cameras import open_cameras
            cameras = stack.enter_context(open_cameras(calibration=cal))
        cell = stack.enter_context(open_station(preview=args.preview, allow_motion=args.allow_motion,
                                                cameras=cameras, calibration=cal, profile=profile))
        access = "运动已授权" if args.allow_motion else "仅预检" if args.preview else "只读"
        s = stack.enter_context(agent.session(
            cell, allow_motion=args.allow_motion, allow_images=args.allow_images, on_pause=None,
            monitor_root=MONITOR_RUNS, title=f"双 PiPER · {access} · {args.brief or '现场检查'}",
            max_requests=args.max_requests, max_calls=args.max_calls))
        if args.brief:
            print(f"真机任务 · {access} · 最多 {s.max_requests} 轮规划 / {s.max_calls} 次工具调用",
                  file=sys.stderr, flush=True)
            if s.trace and s.trace.url:
                print(f"本次任务  {s.trace.url}?run={s.trace.path.name}", file=sys.stderr, flush=True)
        result = s.run(args.brief) if args.brief else inspect(s, args.cameras)
        if args.preview and not args.brief:
            result["preview_motion"] = {}
            for role, state in result["state"].items():
                try:
                    report = s.call_tool("preview_motion", action="move_j", arm=role, target=state["q"])
                except ToolError as exc:
                    report = dict(status="blocked", error=str(exc))
                result["preview_motion"][role] = report
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
