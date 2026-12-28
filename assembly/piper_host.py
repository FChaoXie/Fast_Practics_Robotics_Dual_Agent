"""Composition root for the two physical PiPERs. No device access at import."""
from contextlib import ExitStack, closing, contextmanager
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .guarded import GuardedCell
from .piper_calibration import PiperCalibration, RESULT, SERIALS
from .piper_feedback import PiperFeedback, piper_cell
from .piper_firmware import query_firmware
from .piper_motion import MAX_COMMAND_M, PiperMotion, load_profile
from .piper_path import LOW, HIGH


def configuration(cal, cfg):
    """Offline report. The placeholder cannot read the bus or create an SDK object."""
    with closing(piper_cell(feedback=object(), calibration=cal, end_T_tcp=cfg["end_T_tcp_m"])) as cell:
        driver = PiperMotion(cell, cfg)
        issues = driver.blockers()
        station = cell.describe()
    # Both arms are available for transforms and geometry. Only the CAN
    # write path requires independent validation of the physical installation.
    if not cal.b_validated_for_motion:
        issues.append("arm_B_hand_eye_and_base_unvalidated")
    return dict(result=RESULT.name, translation_unit="m", transforms=cal.scope,
                transforms_m={k:t.tolist() for k,t in cal.transforms_m.items()},
                dual_base_scope=cal.scope["T_base_B_from_D435i"],
                reference_frame=station["reference_frame"], camera_serials=SERIALS.copy(),
                arms=station["arms"], mounts=station["mounts"], motion_limits=driver.limits(),
                static_status="blocked" if issues else "ready_for_live_checks",
                tools=dict(preview_motion="read_only", move_j="guarded", move_l="guarded_segmented_tcp",
                           grip="guarded_operator", stop_motion="guarded_dual_latch"),
                write_enabled=False, static_blockers=issues, live_checks="not_run")


def _exclusive(stack):
    legacy = Path.home() / "Documents/ChatGPT/piper/.venv/station.lock"
    paths = [Path.home() / ".cache/fast-rua-piper.lock"]
    if legacy.exists():
        paths.append(legacy)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        file = stack.enter_context(path.open("a"))
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _check_sends(stack, bus):
    """The pinned SDK logs CAN failures without propagating them to its caller."""
    original = bus.SendCanMessage
    success = bus.CAN_STATUS.SEND_MESSAGE_SUCCESS

    def checked(*args, **kwargs):
        result = original(*args, **kwargs)
        if result != success:
            raise OSError(f"piper_can_send_failed: {result}")
        return result

    # Scope the check to this instance under the station lock, never to the SDK class.
    bus.SendCanMessage = checked
    stack.callback(setattr, bus, "SendCanMessage", original)


def _writers(stack, ports, cfg):
    # This is the only entry point that can transmit a firmware query.
    if version("piper_sdk") != "0.7.0a1":
        raise RuntimeError("unverified_piper_sdk")
    from piper_sdk import C_PiperInterface_V3
    for role in ("operator", "observer"):
        if query_firmware(role, ports) != cfg["firmware"]:
            raise RuntimeError(f"{role}: adapter_or_firmware_mismatch")
    writers = {}
    for role, port in ports.items():
        sdk = C_PiperInterface_V3(can_name=port, dh_is_offset=1, start_sdk_joint_limit=True,
                                  start_sdk_gripper_limit=True)
        stack.callback(sdk.DisconnectPort)
        limits = np.array([sdk.GetSDKJointLimitParam(f"j{i}") for i in range(1,7)])
        if limits.shape != (6,2) or not np.all((limits[:,0] <= LOW) & (HIGH <= limits[:,1])):
            raise RuntimeError(f"{role}: incompatible_sdk_joint_limits")
        if role == "operator":
            lo, hi = sdk.GetSDKGripperRangeParam()
            cap = min(MAX_COMMAND_M, cfg["max_width_m"][role])
            if not lo <= cfg["grip_min_width_m"] < cap <= hi:
                raise RuntimeError("incompatible_sdk_gripper_limits")
        sdk.ConnectPort(piper_init=False)
        if sdk.GetCanName() != port:
            raise RuntimeError("sdk_port_mismatch")
        _check_sends(stack, sdk.GetCanBus())
        writers[role] = sdk
    return writers


@contextmanager
def open_station(*, preview=False, allow_motion=False, cameras=None, calibration=None, profile=None):
    if type(preview) is not bool or type(allow_motion) is not bool or (preview and allow_motion):
        raise ValueError("invalid_station_permissions")
    cal = calibration if calibration is not None else PiperCalibration()
    cfg = profile if profile is not None else load_profile()
    if allow_motion:
        issues = configuration(cal, cfg)["static_blockers"]
        if issues:
            raise ValueError("physical_motion_blocked: " + ", ".join(issues))
    with ExitStack() as stack:
        if allow_motion:
            _exclusive(stack)
        feedback = PiperFeedback()
        cell = stack.enter_context(closing(piper_cell(feedback=feedback, cameras=cameras,
                                                     end_T_tcp=cfg["end_T_tcp_m"], calibration=cal)))
        if not preview and not allow_motion:
            yield cell
            return
        driver = PiperMotion(cell, cfg)
        if allow_motion:
            driver.ready(cell.states())
            driver.sdk = _writers(stack, feedback.ports, cfg)
            driver.ready(cell.states())
        with closing(GuardedCell(cell, driver, writable=allow_motion)) as station:
            yield station
