"""双 PiPER 默认会实际运动：恢复接口、退出已停止的示教、使能、CAN / MOVE_J、逐臂回零。

--check 仅监听。--enable-only 只退出已停止的示教、使能并设置 CAN / MOVE_J，不发送位置目标。
恢复接口时可能需要系统认证。

无路径规划及碰撞检测。请先停止其他控制程序，确认两臂空载、全程无障碍、人员撤离、硬件急停可用。
拖动示教后先按松灵手册结束记录，确认示教灯长灭、机械臂有支撑。
示教臂可以在非零姿态经待机切回 CAN；切换模式和使能都可能引起运动或失去支撑。
不重设编码器零点，不操作夹爪。退出不自动失能，Ctrl+C 不能停止已发出的运动。
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import can


SERIALS = {"left": "0023001F4648570B20303731", "rear": "003300285246571220393733"}
BITRATE = 1_000_000
IP = "/usr/sbin/ip"
SPEED_PERCENT = 5
ZERO_TOL_MDEG = 100  # 控制器原始关节角，单位 0.001°
STATUS = 0x2A1
DRIVES = range(0x261, 0x267)
JOINTS = range(0x2A5, 0x2A8)
SPEEDS = range(0x251, 0x257)
FEEDBACK = (STATUS, *DRIVES, *JOINTS, *SPEEDS)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def adapters(*, require_up=True):
    found = {}
    for dev in Path("/sys/class/net").iterdir():
        serial = dev / "device/../serial"
        if (dev / "type").read_text().strip() != "280" or not serial.is_file():
            continue
        value = serial.read_text().strip()
        for name, expected in SERIALS.items():
            if value == expected:
                require(name not in found, f"{name} 的 USB-CAN 序列号重复")
                require(re.fullmatch(r"[A-Za-z0-9_.-]+", dev.name), "CAN 接口名异常")
                if require_up:
                    require((dev / "operstate").read_text().strip() == "up",
                            f"{dev.name} 已掉线，请检查 USB 连接后重新运行")
                found[name] = dev.name
    require(found.keys() == SERIALS.keys() and len(set(found.values())) == 2,
            f"未唯一匹配两台 USB-CAN，已找到 {found}，请检查集线器、供电和连接线")
    return found


def link_info(ports):
    """按接口名读取系统状态，不对已经启用的接口执行 down 或改速率。"""
    data = subprocess.check_output([IP, "-j", "-d", "link", "show", "type", "can"], text=True)
    links = {row["ifname"]: row for row in json.loads(data)}
    require(all(p in links for p in ports.values()), "CAN 接口已断开")
    return {p: links[p] for p in ports.values()}


def bring_up(down):
    # 只提升 ip 的权限。批处理仅包含经过校验的本机接口名及固定参数。
    lines = [f"link set dev {p} type can bitrate {BITRATE}" for p in down]
    lines.extend(f"link set dev {p} up" for p in down)
    auth = []
    if os.geteuid() != 0:
        if (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")) and Path("/usr/bin/pkexec").is_file():
            auth = ["/usr/bin/pkexec", "--disable-internal-agent"]
        else:
            auth = ["/usr/bin/sudo"]
    print(f"恢复 {', '.join(down)} 到 1 Mbps。需要认证时请在本机完成。", flush=True)
    result = subprocess.run([*auth, IP, "-batch", "-"], input="\n".join(lines) + "\n", text=True)
    require(result.returncode == 0, "系统认证取消或接口配置失败，请用 --check 复核")


def prepare_ports(check_only):
    ports = adapters(require_up=False)
    initial = link_info(ports)
    down = [p for p, row in initial.items() if "UP" not in row["flags"]]
    for p, row in initial.items():
        if p not in down:
            rate = row["linkinfo"]["info_data"].get("bittiming", {}).get("bitrate")
            require(rate == BITRATE, f"{p} 已启用但速率为 {rate}，需 1000000，未更改该接口")
    if down:
        require(not check_only, f"{', '.join(down)} 未启用，--check 不修改接口")
        require(adapters(require_up=False) == ports, "USB-CAN 映射变化，请重新运行")
        bring_up(down)
    deadline = time.monotonic() + 3
    while True:
        require(adapters(require_up=False) == ports, "USB-CAN 映射变化，请重新运行")
        links = link_info(ports)
        for p, row in links.items():
            require(row["ifindex"] == initial[p]["ifindex"], f"{p} 在检查期间重新接入，请重新运行")
        if all("UP" in row["flags"] and row["operstate"] == "UP" for row in links.values()):
            for p, row in links.items():
                info = row["linkinfo"]["info_data"]
                require(info.get("bittiming", {}).get("bitrate") == BITRATE and
                        info.get("state") == "ERROR-ACTIVE", f"{p} 速率或 CAN 总线状态异常")
            print("USB-CAN 接口已就绪（1 Mbps）", ports)
            return ports
        require(time.monotonic() < deadline, "CAN 链路未就绪，请检查供电、USB 和总线状态")
        time.sleep(0.1)


@dataclass(frozen=True)
class State:
    enabled: int
    ctrl: int
    mode: int
    motion: int
    teach: int
    fault: int
    error: int
    motion_axes: tuple
    stable: bool
    joints_mdeg: tuple

    @property
    def at_zero(self):
        return len(self.joints_mdeg) == 6 and max(map(abs, self.joints_mdeg)) <= ZERO_TOL_MDEG

    @property
    def still(self):
        return not self.motion_axes

    @property
    def configured(self):
        return self.enabled == 6 and (self.ctrl, self.mode) == (1, 1) and self.teach in (0, 2)

    @property
    def ready(self):
        return (self.configured and self.stable and self.still and self.motion == 0
                and not self.fault and not self.error)

    @property
    def needs_handoff(self):
        return self.ctrl == 2 or (self.ctrl == 0 and self.teach == 2)

    def handoff_problem(self):
        if self.teach not in (0, 2):
            return f"示教仍在记录或回放（teach_status={self.teach}），请按手册结束并确认示教灯长灭"
        return ""


def decode(name, rows, now):
    for i in FEEDBACK:
        stamps = [f.timestamp for f in rows[i]]
        require(len(set(stamps)) >= 3 and 0 <= now - stamps[-1] <= 0.15,
                f"{name} 反馈缺失或过期 0x{i:X}")
    status = rows[STATUS][-1].data
    stable = all(f.data == status for f in rows[STATUS])
    enabled = 0
    for i in DRIVES:
        flags = [f.data[5] for f in rows[i]]
        require(all(v in (0, 64) for v in flags), f"{name} J{i-0x260} 驱动器报警 {flags}")
        stable &= len(set(flags)) == 1
        enabled += int(flags[-1] == 64)
    moving = set()
    joints = []
    for i in JOINTS:
        for j, axis in enumerate(zip(*(struct.unpack(">ii", f.data) for f in rows[i]))):
            joints.append(axis[-1])
            if max(axis) - min(axis) > 100:  # 0.1°
                moving.add(2 * (i - 0x2A5) + j + 1)
    for i in SPEEDS:
        if any(abs(struct.unpack_from(">h", f.data)[0]) > 20 for f in rows[i][-3:]):
            moving.add(i - 0x250)
    return State(enabled, status[0], status[2], status[4], status[3], status[1],
                 int.from_bytes(status[6:8], "big"), tuple(sorted(moving)), stable, tuple(joints))


def observe(ports):
    """每次使用新接收窗口，按接口区分两臂。避免使用 SDK 初始零值或上次缓存。"""
    require(adapters() == ports, "运行期间 USB-CAN 映射变化")
    rows = {port: defaultdict(list) for port in ports.values()}
    with can.Bus(interface="socketcan", channel="", ignore_config=True) as listener:
        end = time.monotonic() + 0.35
        while time.monotonic() < end:
            frame = listener.recv(timeout=0.03)
            if frame is None or frame.channel not in rows:
                continue
            i = frame.arbitration_id
            require(not frame.is_error_frame, f"{frame.channel} CAN 错误帧")
            require(not (0x150 <= i <= 0x17F or i == 0x471),
                    f"{frame.channel} 检测到其他控制指令 0x{i:X}")
            if i in FEEDBACK and not frame.is_extended_id:
                require(len(frame.data) == 8 and not frame.is_remote_frame, "CAN 反馈不完整")
                rows[frame.channel][i].append(frame)
    now = time.time()
    return {name: decode(name, rows[ports[name]], now) for name in SERIALS}


def report(ports, states):
    for name, s in states.items():
        print(f"{name} ({ports[name]})  使能={s.enabled}/6  ctrl_mode={s.ctrl}  "
              f"mode_feed={s.mode}  motion_status={s.motion}  arm_status={s.fault}  "
              f"err_code={s.error}  teach_status={s.teach}  稳定反馈={s.stable}  "
              f"静止检查={s.still}  初始化={'通过' if s.ready else '未通过'}")
        if not s.still:
            print(f"  {name} 未确认静止的关节：{', '.join(f'J{j}' for j in s.motion_axes)}")
        if problem := s.handoff_problem():
            print(f"  {name} {problem}")
        elif s.needs_handoff:
            print(f"  {name} 示教已停止，仍需经待机切换到 CAN 控制")
        if s.joints_mdeg[1] < 0 or s.joints_mdeg[2] > 0:
            print(f"  {name} J2 或 J3 在 SDK 名义范围外，请核对实际机械姿态和厂商回零条件。")
        print(f"  {name} 原始角度(°) {[v / 1000 for v in s.joints_mdeg]}  "
              f"六轴在 ±{ZERO_TOL_MDEG / 1000:g}° 容差内={s.at_zero}")
    reached = all(s.motion == 0 and s.stable for s in states.values())
    print("两臂均已退出示教、六轴使能且为 CAN / MOVE_J：" +
          ("是" if all(s.configured and s.stable for s in states.values()) else "否"))
    print("两臂 motion_status 均持续为 0：" + ("是" if reached else "否"))
    print("双臂回零核验：" + ("通过" if all(s.ready and s.at_zero for s in states.values()) else "未通过"))
    return all(s.ready for s in states.values())


def wait_for(ports, condition, phase, timeout=5, *, handoff=None):
    deadline = time.monotonic() + timeout
    while True:
        states = observe(ports)
        for name, s in states.items():
            # 仅在受控的示教交接期间允许指定臂暂时保持 ctrl_mode=2。
            allowed = handoff.get(name, (0, 1)) if handoff is not None else (0, 1)
            if s.fault or s.error or s.ctrl not in allowed or s.teach not in (0, 2):
                report(ports, states)
                if s.fault or s.error:
                    raise RuntimeError(f"{name} 控制器故障，arm_status={s.fault} err_code={s.error}")
                raise RuntimeError(f"{name} {phase}模式不符，ctrl_mode={s.ctrl} teach_status={s.teach}")
            if handoff is not None and name in handoff:
                require(s.motion == 0, f"{name} 示教交接期间 motion_status={s.motion}，未确认到位")
            elif s.needs_handoff:
                raise RuntimeError(f"{name} 示教状态变化，请核对当前姿态后重新运行")
        if all(s.stable and s.still for s in states.values()) and condition(states):
            return states
        if time.monotonic() >= deadline:
            report(ports, states)
            raise RuntimeError(f"{phase}超时，不重发指令")


def validate_start(states):
    problems = []
    for name, s in states.items():
        if s.fault or s.error:
            problems.append(f"{name} 控制器故障 arm_status={s.fault} err_code={s.error}")
        elif s.ctrl not in (0, 1, 2):
            problems.append(f"{name} 不允许从 ctrl_mode={s.ctrl} 接管")
        elif reason := s.handoff_problem():
            problems.append(f"{name} {reason}")
    require(not problems, "；".join(problems))


def exit_teaching(ports, driver, states):
    """示教记录结束后，逐臂确认 2 → 0 → 1，绝不在示教模式下下发目标。"""
    validate_start(states)
    expected = {k: (s.ctrl,) for k, s in states.items() if s.needs_handoff}
    if not expected:
        return

    def settled(rows):
        return all(s.enabled in (0, 6) and s.motion == 0 and
                   (s.ctrl != 1 or s.mode in (0, 1, 2)) for s in rows.values())

    def confirm(name, target, label):
        previous = expected[name][0]
        before = wait_for(ports, settled, f"{name} {label}前检查", handoff=expected)
        arm = driver(name)
        # 建立 SDK 连接后再取新帧，防止操作员在连接期间接管。
        fresh = wait_for(ports, settled, f"{name} {label}前复核", handoff=expected)
        for key in SERIALS:
            require(before[key].ctrl == fresh[key].ctrl and before[key].enabled == fresh[key].enabled,
                    f"{key} 在示教交接前发生状态变化")
        print(f"{name} {label}，ctrl_mode {previous} → {target}", flush=True)
        arm.ModeCtrl(target, 0x01, SPEED_PERCENT, 0x00)
        expected[name] = (previous, target)
        wait_for(ports, lambda rows: settled(rows) and rows[name].ctrl == target
                 and (target == 0 or rows[name].mode == 1),
                 f"{name} {label}确认", handoff=expected)
        expected[name] = (target,)

    for name in expected:
        if expected[name] == (2,):
            confirm(name, 0, "退出示教并进入待机")
        confirm(name, 1, "切换 CAN / MOVE_J")
        print(f"{name} 已确认退出示教控制，ctrl_mode=1 mode_feed=1")


def home_sequentially(ports, driver):
    """严格串行。只使用已确认的原始角反馈，未确认到位时绝不启动下一臂。"""
    finished = []

    def ready(states):
        return (all(s.ready for s in states.values())
                and all(states[key].at_zero for key in finished))

    for name in ("left", "rear"):
        states = wait_for(ports, ready, f"{name} 回零前复核")
        if not states[name].at_zero:
            arm = driver(name)
            # 即使模式早已是 MOVE_J，也需明确设置本次回零速度。
            before = wait_for(ports, ready, f"{name} 设速前复核")
            arm.ModeCtrl(0x01, 0x01, SPEED_PERCENT, 0x00)
            after = wait_for(ports, ready, f"{name} 设速后复核")
            for key in SERIALS:
                delta = max(abs(a - b) for a, b in zip(before[key].joints_mdeg, after[key].joints_mdeg))
                require(delta <= ZERO_TOL_MDEG, f"{key} 设速期间姿态变化，取消后续发令")
            print(f"{name} 发送一次六轴零位目标，MOVE_J 速度比例 {SPEED_PERCENT}%", flush=True)
            arm.JointCtrl(0, 0, 0, 0, 0, 0)
        else:
            print(f"{name} 已在零位容差内，不发送位置目标")
        finished.append(name)
        states = wait_for(ports, ready, f"{name} 六轴回零确认", timeout=30)
        print(f"{name} 回零已确认，原始角度(°) {[v / 1000 for v in states[name].joints_mdeg]}")
    return wait_for(ports, ready, "双臂零位复核")


def configure(ports, connect, *, home, initial):
    def safe(states):
        return all(s.enabled in (0, 6) and s.motion == 0 and
                   (s.ctrl == 0 or s.mode in (0, 1, 2)) for s in states.values())

    with ExitStack() as stack:
        drivers = {}

        def driver(name):
            if name not in drivers:
                require(adapters() == ports, "USB-CAN 映射变化")
                arm = connect(can_name=ports[name], start_sdk_joint_limit=True)
                arm.ConnectPort(piper_init=False)
                stack.callback(arm.DisconnectPort)
                drivers[name] = arm
            return drivers[name]

        states = observe(ports)
        for name, current in states.items():
            start = initial[name]
            require((start.ctrl, start.teach, start.enabled) ==
                    (current.ctrl, current.teach, current.enabled),
                    f"{name} 启动期间控制模式、示教或使能状态变化，请复核后重新运行")
        exit_teaching(ports, driver, states)
        states = wait_for(ports, safe, "两臂发令前状态检查")
        for name in SERIALS:
            if states[name].configured:
                print(f"{name} 已使能且处于 CAN / MOVE_J，跳过初始化")
                continue
            arm = driver(name)
            states = wait_for(ports, safe, "发令前复核")
            if not states[name].enabled:
                print(f"{name} 请求使能六轴", flush=True)
                arm.EnableArm(7)
                states = wait_for(ports, lambda st: safe(st) and st[name].enabled == 6,
                                  f"{name} 使能确认")
            if not states[name].configured:
                print(f"{name} 设置 CAN / MOVE_J，速度比例 {SPEED_PERCENT}%", flush=True)
                arm.ModeCtrl(0x01, 0x01, SPEED_PERCENT, 0x00)
                states = wait_for(ports, lambda st: safe(st) and st[name].configured, f"{name} 模式确认")
        if home:
            return home_sequentially(ports, driver)
        return wait_for(ports, lambda st: all(s.ready for s in st.values()), "双臂初始化核验")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="只读核验状态和零位，未全部通过时退出码为 1")
    modes.add_argument("--enable-only", action="store_true", help="退出已停止的示教、使能和设置 CAN / MOVE_J，不发送位置目标")
    args = parser.parse_args()
    with open(__file__, "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("已有双臂初始化脚本正在运行。请等待其退出再检查，本次未发送指令。")
        try:
            ports = prepare_ports(args.check)
        except (KeyboardInterrupt, Exception) as exc:
            sys.exit(f"CAN 准备未完成：{exc or type(exc).__name__}。本次未发送机械臂指令。")
        print("双臂当前状态")
        states = observe(ports)
        ok = report(ports, states)
        satisfied = ok and (args.enable_only or all(s.at_zero for s in states.values()))
        if args.check:
            return 0 if satisfied else 1
        if satisfied:
            print("已满足要求，未发送机械臂指令。")
            return 0
        validate_start(states)
        if any(s.needs_handoff for s in states.values()):
            print("即将由待机切回 CAN。请先确认示教记录已结束、示教灯长灭、支撑稳固、人员撤离；"
                  "非零姿态切换时可能失去支撑力或产生运动。",
                  flush=True)
            if args.enable_only:
                time.sleep(3)
        if not args.enable_only:
            print("注意：默认将按 left → rear 顺序自动回零，无碰撞检测。"
                  "请确保双臂空载、路径无障碍、人员撤离、硬件急停可用。"
                  "3 秒后开始，发令前可用 Ctrl+C 取消。", flush=True)
            time.sleep(3)
        from piper_sdk import C_PiperInterface_V2
        states = configure(ports, C_PiperInterface_V2, home=not args.enable_only, initial=states)
        print("双臂最终状态")
        ok = report(ports, states)
        return 0 if ok and (args.enable_only or all(s.at_zero for s in states.values())) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, Exception) as exc:
        sys.exit(f"未完成：{exc or type(exc).__name__}。退出不会停止已下发的运动或自动失能，"
                 "如有危险请使用硬件急停。请用 --check 复核。")
