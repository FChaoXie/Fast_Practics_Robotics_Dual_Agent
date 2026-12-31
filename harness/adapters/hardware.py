"""Per-device PiPER, Orbbec and RealSense ports. SDK imports and I/O are lazy."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from importlib import import_module
from numbers import Integral, Real
from pathlib import Path
import sys
from threading import Lock, RLock
from time import time
from uuid import uuid4

import numpy as np

from harness.motion.kinematics import joint_offset, link6_tcp


class NotSent(RuntimeError):
    """Command assembly failed before any part of the requested action was dispatched."""

    state = "NOT_SENT"


def _can_name(serial: str, root=Path("/sys/class/net")) -> str:
    """Resolve the USB adapter's serial to its current SocketCAN interface."""
    if not isinstance(serial, str) or not serial.strip():
        raise LookupError("Missing USB-CAN adapter serial")
    matches = []
    for interface in root.iterdir():
        link_type = interface / "type"
        if link_type.is_file() and link_type.read_text().strip() != "280":  # ARPHRD_CAN
            continue
        device = (interface / "device").resolve()
        for parent in (device, *device.parents):
            path = parent / "serial"
            if path.is_file() and path.read_text().strip() == serial:
                matches.append(interface.name)
                break
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise LookupError(f"Ambiguous CAN interfaces {matches} for {serial}, set can_name")
    raise LookupError(f"No SocketCAN interface for USB adapter {serial}")


def _sample(packet):
    # The SDK constructs empty all-zero packets before the first CAN callback.
    if not packet.time_stamp:
        raise LookupError("No PiPER feedback received for this stream")
    return {"sdk_timestamp": packet.time_stamp, "source": "piper_sdk"}


class _FeedbackFrames:
    """Keep per-CAN-ID receive times alongside the SDK's grouped latest values.

    The SDK mutates one object on each packet, even for a partial 6-axis sample.
    Start observing only when feedback monitoring is requested. Keep its parser
    and its abnormal-value filter in charge of decoding every frame.
    """
    streams = {
        "get_joints": (range(0x2A5, 0x2A8), "GetArmJointMsgs"),
        "get_end_pose": (range(0x2A2, 0x2A5), "GetArmEndPoseMsgs"),
        "get_joint_velocities": (range(0x251, 0x257), "GetArmHighSpdInfoMsgs"),
        "get_arm_drives": (range(0x261, 0x267), "GetArmLowSpdInfoMsgs"),
    }

    def __init__(self, bus):
        self.lock = RLock()
        self.stamps = {}
        self.port = bus.GetCanBus() if hasattr(bus, "GetCanBus") else None
        self.parser = getattr(self.port, "callback_function", None)
        self.getters = {i: getattr(bus, getter) for ids, getter in self.streams.values()
                        for i in ids if hasattr(bus, getter)}
        if callable(self.parser):
            self.port.callback_function = self

    def __call__(self, frame):
        with self.lock:
            self.parser(frame)
            key = frame.arbitration_id
            if key in self.getters:
                # Never let a failed observer stop the SDK reception thread.
                # Invalidate the axis until we can verify another packet.
                self.stamps.pop(key, None)
                try:
                    if self.getters[key]().time_stamp == frame.timestamp:
                        self.stamps[key] = frame.timestamp
                except Exception:
                    return

    def close(self):
        if getattr(self.port, "callback_function", None) is self:
            self.port.callback_function = self.parser

    def read(self, driver, operation):
        with self.lock:
            result = driver.call(operation)
            if operation in self.streams:
                ids, _ = self.streams[operation]
                result["packet_timestamps"] = [self.stamps.get(i) for i in ids]
            return result


def _driver_faults(flags):
    """Decode fault bits shared by the gripper and the six joint drives."""
    return [name for name in ("voltage_too_low", "motor_overheating", "driver_overcurrent",
                             "driver_overheating", "driver_error_status", "sensor_status",
                             "collision_status", "stall_status") if getattr(flags, name, False)]


def _sdk_gripper_range(bus):
    """Read the local SDK range in metres. This is not a measured mechanical stop."""
    try:
        lo, hi = bus.GetSDKGripperRangeParam()
        if np.isfinite([lo, hi]).all() and 0 <= lo < hi:
            return [float(lo), float(hi)]
    except Exception:
        # Optional in earlier SDKs. Preserve the normal gripper feedback channel.
        pass
    return None


def _load_sdk(module):
    """Prefer the same project installation as run.sh even from a Python caller."""
    from harness.runtime.cell import ROOT
    vendor = ROOT / ".vendor" / ("piper" if module == "piper_sdk" else "cameras")
    if module not in sys.modules and (vendor / module).is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    return import_module(module)


def _protocol_ints(values):
    """Reject non-finite or unencodable values before the first CAN write."""
    rounded = np.rint(values)
    if not np.isfinite(rounded).all() or (rounded < -2**31).any() or (rounded >= 2**31).any():
        raise ValueError("PiPER target must fit signed 32-bit protocol fields")
    return rounded.astype(int).tolist()


class Piper:
    """Convert SI joint/TCP commands to PiPER V2 protocol units."""

    # Public write parameters, including fields consumed by the motion planner
    # or feedback monitor before/after the SDK command.
    command_fields = {
        "move_j": {"q_rad", "speed_percent"},
        "move_l": {"T_base_tcp", "speed_percent", "nearby"},
        "set_gripper_width": {"width_m", "effort_nm", "grip_effort_mNm", "contact_effort_nm"},
        "enable_arm": set(),
        "stop_motion": set(),
    }

    @classmethod
    def validate_options(cls, operation, args):
        unexpected = args.keys() - cls.command_fields[operation]
        if unexpected:
            hint = " Use speed_percent for PiPER." if "speed" in unexpected else ""
            raise ValueError(f"Unsupported PiPER {operation} parameters: {sorted(unexpected)}.{hint}")
        if "speed_percent" in args:
            cls._validate_speed(args["speed_percent"])
        load = args.get("contact_effort_nm")
        if load is not None and (isinstance(load, bool) or not isinstance(load, Real)
                                 or not np.isfinite(load) or load <= 0):
            raise ValueError("contact_effort_nm must be a positive finite measured torque threshold")

    @staticmethod
    def _validate_speed(speed):
        if isinstance(speed, bool) or not isinstance(speed, Integral) or not 0 <= speed <= 100:
            raise ValueError("speed_percent must be an integer from 0 to 100")

    def __init__(self, device, calibration):
        piper_sdk = _load_sdk("piper_sdk")
        self.device = device
        name = device["id"]
        data = {**calibration.get("arms", {}).get(name, {}), **device}
        self.offset = joint_offset(device, calibration)
        self._calibration = calibration
        channel = device.get("can_name") or _can_name(data["usb_can_serial"])
        interface = getattr(piper_sdk, "C_PiperInterface_V2", None) or piper_sdk.C_PiperInterface
        model = device.get("kinematics", {})
        options = {"dh_is_offset": model["dh_is_offset"]} if "dh_is_offset" in model else {}
        self.bus = interface(can_name=channel, **options)
        self._frames = None
        self.bus.ConnectPort()

    def close(self):
        if self._frames is not None:
            self._frames.close()
        self.bus.DisconnectPort()

    def _link6_tcp(self):
        return link6_tcp(self.device, self._calibration)

    def _pose(self):
        from scipy.spatial.transform import Rotation

        packet = self.bus.GetArmEndPoseMsgs()
        meta = _sample(packet)
        pose = packet.end_pose
        T = np.eye(4)
        T[:3, 3] = np.array([pose.X_axis, pose.Y_axis, pose.Z_axis]) / 1e6
        rpy = np.array([pose.RX_axis, pose.RY_axis, pose.RZ_axis]) / 1000
        T[:3, :3] = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
        mount = self._link6_tcp()
        if self.device.get("pose_frame", "link6") == "tcp":
            tcp, flange = T, T @ np.linalg.inv(mount)
        else:
            tcp, flange = T @ mount, T
        return {**meta, "T_base_link6": flange.tolist(), "T_base_tcp": tcp.tolist()}

    def _target(self, T_base_tcp):
        from scipy.spatial.transform import Rotation

        T = np.asarray(T_base_tcp, dtype=float)
        if (T.shape != (4, 4) or not np.isfinite(T).all()
                or not np.allclose(T[3], [0, 0, 0, 1], rtol=0, atol=1e-6)
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), rtol=0, atol=1e-6)
                or np.linalg.det(T[:3, :3]) <= 0):
            raise ValueError("T_base_tcp must be a finite rigid 4x4 transform")
        if self.device.get("pose_frame", "link6") == "link6":
            T = T @ np.linalg.inv(self._link6_tcp())
        rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
        return _protocol_ints(np.r_[T[:3, 3] * 1e6, rpy * 1000])

    def call(self, operation, **args):
        bus = self.bus
        if operation == "get_feedback":
            # No recursive command dispatch through an arbitrary list of tools.
            names = args["streams"]
            if not set(names) <= (set(_FeedbackFrames.streams) | {"get_arm_status", "get_gripper_feedback"}):
                raise ValueError("Unknown feedback channel")
            if self._frames is None:
                self._frames = _FeedbackFrames(bus)
            return {name: self._frames.read(self, name) for name in names}
        if operation == "get_arm_status":
            packet = bus.GetArmStatus()
            meta = _sample(packet)
            state = packet.arm_status
            error = int(state.err_code)
            code = int(state.arm_status)
            faults = [f"arm_status_{code}"] if code else []
            if error:
                faults.append(f"error_code_{error}")
                for i in range(6):
                    if error & (1 << i):
                        faults.append(f"joint_{i+1}_communication")
                    if error & (1 << (8+i)):
                        faults.append(f"joint_{i+1}_limit")
            extra = {name: int(getattr(state, name)) for name in ("teach_status", "trajectory_num")
                     if getattr(state, name, None) is not None}
            return dict(meta, arm_status=code, err_code=error, ctrl_mode=int(state.ctrl_mode),
                        motion_status=int(state.motion_status), mode_feed=int(state.mode_feed),
                        faults=faults, **extra)
        if operation == "get_arm_drives":
            packet = bus.GetArmLowSpdInfoMsgs()
            meta = _sample(packet)
            flags = [getattr(packet, f"motor_{i}").foc_status for i in range(1, 7)]
            return dict(meta, enabled=[bool(f.driver_enable_status) for f in flags],
                        faults=[f"joint_{i}_{fault}" for i, f in enumerate(flags, 1)
                                for fault in _driver_faults(f)])
        if operation == "get_joints":
            packet = bus.GetArmJointMsgs()
            meta = _sample(packet)
            raw = [getattr(packet.joint_state, f"joint_{i}") for i in range(1, 7)]
            q = np.deg2rad(np.asarray(raw) / 1000) + self.offset
            return {**meta, "q_rad": q.tolist()}
        if operation == "get_joint_velocities":
            packet = bus.GetArmHighSpdInfoMsgs()
            meta = _sample(packet)
            qd = [getattr(packet, f"motor_{i}").motor_speed / 1000 for i in range(1, 7)]
            return {**meta, "qd_rad_s": qd}
        if operation == "get_end_pose":
            return self._pose()
        if operation == "get_gripper_feedback":
            packet = bus.GetArmGripperMsgs()
            meta = _sample(packet)
            jaw = packet.gripper_state
            flags = getattr(jaw, "foc_status", None)
            return {**meta, "width_m": jaw.grippers_angle / 1e6,
                    "effort_nm": jaw.grippers_effort / 1000,
                    "sdk_range_m": _sdk_gripper_range(bus),
                    "enabled": bool(flags.driver_enable_status) if flags is not None else None,
                    "faults": _driver_faults(flags) if flags is not None else None}

        try:
            messages = self._messages(operation, args)
        except Exception as exc:
            raise NotSent(str(exc)) from exc
        evidence = {}
        if operation == "set_gripper_width" and args.get("contact_effort_nm") is None:
            # Observe the SDK cache before writing, never block on a new packet.
            # The receipt preserves this reference across retries of the observer.
            try:
                if self._frames is None:
                    before = self.call("get_gripper_feedback")
                else:
                    before = self._frames.read(self, "get_gripper_feedback")
                if np.isfinite([before["width_m"], before["effort_nm"], before["sdk_timestamp"]]).all():
                    evidence["gripper_before"] = before
            except Exception:
                # Missing evidence cannot confirm a blocked closure. A settled
                # target can still be observed by the standard feedback policy.
                pass
        # A failure here may leave a partially transmitted command.
        for write, values in messages:
            write(*values)
        # The SDK may log a CAN transmission error without raising an exception.
        # A normal return proves neither delivery nor physical completion.
        return {"state": "IN_FLIGHT", "source": "piper_sdk", "delivery_confirmed": False,
                "sent_at_s": time(), **evidence}

    def _messages(self, operation, args):
        self.validate_options(operation, args)
        if "nearby" in args:
            raise ValueError("nearby must be resolved by the motion planner before dispatch")
        bus = self.bus
        params = {**self.device, **args}
        if operation == "stop_motion":
            return [(bus.EmergencyStop, (0x01,))]
        if operation == "enable_arm":
            # EnablePiper() returns the previous enable state, not a completion receipt.
            return [(bus.EnableArm, (7,))]
        if operation in ("move_j", "move_l"):
            speed = params["speed_percent"]
            self._validate_speed(speed)
        if operation == "move_j":
            q = np.asarray(args["q_rad"]).reshape(6)
            millidegrees = np.rad2deg(q - self.offset) * 1000
            joints = _protocol_ints(millidegrees)
            return [(bus.MotionCtrl_2, (0x01, 0x01, int(speed), 0x00)),
                    (bus.JointCtrl, joints)]
        if operation == "move_l":
            target = self._target(args["T_base_tcp"])
            return [(bus.MotionCtrl_2, (0x01, 0x02, int(speed), 0x00)),
                    (bus.EndPoseCtrl, target)]
        if operation == "set_gripper_width":
            if "grip_effort_mNm" in args:
                value = args["grip_effort_mNm"]
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError("grip_effort_mNm must be a number")
                if "effort_nm" in args and value / 1000 != args["effort_nm"]:
                    raise ValueError("Conflicting gripper effort units")
                params["effort_nm"] = value / 1000
            if (isinstance(args["width_m"], bool) or isinstance(params["effort_nm"], bool)
                    or args["width_m"] < 0 or not 0 <= params["effort_nm"] <= 5):
                raise ValueError("PiPER requires width_m >= 0 and effort_nm in [0, 5]")
            width, = _protocol_ints([args["width_m"] * 1e6])
            effort = round(params["effort_nm"] * 1000)
            return [(bus.GripperCtrl, (width, effort, 0x01, 0x00))]
        raise KeyError(operation)


class _Camera:
    def __init__(self, device, calibration):
        self.name = device["id"]
        # SDK frame indices are local to the lifetime of this pipeline.
        self.stream_id = uuid4().hex
        self.info = {**calibration.get("cameras", {}).get(self.name, {}), **device}

    def call(self, operation, **args):
        if operation != "capture":
            raise KeyError(operation)
        discard = args.get("discard_buffer", False)
        if discard:
            # Discard the first SDK result after the caller has observed standstill.
            # No exposure-to-robot clock synchronization is implied.
            self._wait()
        rgb, depth_m, stamps = self._capture()
        return {"rgb": rgb, "depth": depth_m, "K": self.info.get("K"),
                "D": self.info.get("D"), "camera": self.name, "frame_id": uuid4().hex,
                "camera_stream_id": self.stream_id, "discarded_frames": int(bool(discard)), **stamps,
                "time_s": time(), "clock": "host_receive", "sync": "unsynchronized"}

    @staticmethod
    def _stamps(color, depth, index, timestamp, scale):
        result = {}
        for role, frame in (("color", color), ("depth", depth)):
            for field, getter in (("device_frame_id", index), ("device_time_s", timestamp)):
                try:
                    value = getattr(frame, getter)()
                except (AttributeError, RuntimeError):
                    continue
                if isinstance(value, Real) and np.isfinite(value):
                    result[f"{role}_{field}"] = int(value) if getter == index else value * scale
        return result

    def close(self):
        self.pipe.stop()


class RealSense(_Camera):
    def __init__(self, device, calibration):
        rs = _load_sdk("pyrealsense2")

        super().__init__(device, calibration)
        w, h = self.info["size"]
        fps = self.info.get("fps", 30)
        config = rs.config()
        config.enable_device(self.info["serial"])
        config.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        self.align = rs.align(rs.stream.color)
        self.pipe = rs.pipeline()
        self.pipe.start(config)

    def _wait(self):
        return self.pipe.wait_for_frames()

    def monitor_rgb(self):
        # A preview never blocks for depth or enters the task's alignment path.
        frames = self.pipe.poll_for_frames()
        color = frames.get_color_frame() if frames else None
        return np.asanyarray(color.get_data()).copy() if color else None

    def _capture(self):
        frames = self.align.process(self._wait())
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        rgb = np.asanyarray(color.get_data()).copy()
        z = np.asanyarray(depth.get_data()).astype(np.float32) * depth.get_units()
        return rgb, z, self._stamps(color, depth, "get_frame_number", "get_timestamp", .001)


class Orbbec(_Camera):
    def __init__(self, device, calibration):
        ob = _load_sdk("pyorbbecsdk")

        super().__init__(device, calibration)
        self.context = ob.Context()
        camera = self.context.query_devices().get_device_by_serial_number(self.info["serial"])
        self.pipe = ob.Pipeline(camera)
        config = ob.Config()
        color = self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        depth = self.pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        self.encoding = self.info.get("color_format", "RGB")
        config.enable_stream(color.get_video_stream_profile(
            *self.info["size"], getattr(ob.OBFormat, self.encoding), self.info.get("fps", 30)))
        config.enable_stream(depth.get_default_video_stream_profile())
        config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        self.pipe.start(config)

    def _wait(self):
        frames = self.pipe.wait_for_frames(1000)
        if frames is None:
            raise LookupError("No Orbbec RGB-D frame")
        return frames

    def _rgb(self, color):
        pixels = np.frombuffer(color.get_data(), dtype=np.uint8)
        if self.encoding in ("MJPG", "YUYV"):
            import cv2

            if self.encoding == "MJPG":
                rgb = cv2.cvtColor(cv2.imdecode(pixels, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            else:
                yuyv = pixels.reshape(color.get_height(), color.get_width(), 2)
                rgb = cv2.cvtColor(yuyv, cv2.COLOR_YUV2RGB_YUYV)
        else:
            rgb = pixels.reshape(color.get_height(), color.get_width(), 3).copy()
            if self.encoding == "BGR":
                rgb = rgb[..., ::-1].copy()
        return rgb

    def monitor_rgb(self):
        frames = self.pipe.wait_for_frames(50)
        color = frames.get_color_frame() if frames is not None else None
        return self._rgb(color) if color is not None else None

    def _capture(self):
        aligned = self.align.process(self._wait())
        if hasattr(aligned, "as_frame_set"):
            aligned = aligned.as_frame_set()
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        rgb = self._rgb(color)
        z = np.frombuffer(depth.get_data(), dtype=np.uint16)
        z = z.reshape(depth.get_height(), depth.get_width()).astype(np.float32)
        stamps = self._stamps(color, depth, "get_index", "get_timestamp_us", 1e-6)
        return rgb, z * (depth.get_depth_scale() / 1000), stamps


class Hardware:
    """One independent lazy driver cache per workcell session."""

    def __init__(self, config: dict, calibration: dict, *, factories=None):
        self.devices = {device["id"]: device for device in config["devices"]}
        self.calibration = calibration
        self.factories = {"piper": Piper, "realsense": RealSense, "orbbec": Orbbec,
                          **(factories or {})}
        self._open = {}
        self._camera_locks = {k: Lock() for k, d in self.devices.items() if d["kind"] == "camera"}
        self._closed = False

    def _driver(self, device_id):
        if self._closed:
            raise NotSent("Hardware session closed")
        if device_id not in self._open:
            try:
                dev = self.devices[device_id]
                factory = self.factories[dev["driver"]]
                driver = factory(dev, self.calibration)
            except Exception as exc:
                raise NotSent(str(exc)) from exc
            self._open[device_id] = driver
        return self._open[device_id]

    @contextmanager
    def _camera(self, camera, *, preview):
        # One SDK pipeline per camera. A task owns the entire discard/capture
        # pair, and an independent preview may drop as many frames as needed.
        lock = self._camera_locks[camera]
        if not lock.acquire(timeout=0 if preview else 2):
            if preview:
                yield None
                return
            raise NotSent(f"{camera} camera stream busy")
        try:
            yield self._driver(camera)
        finally:
            lock.release()
            if self._closed:
                self._release(camera)

    def monitor_rgb(self, camera):
        """Display only. This method is not a device operation or a planner tool."""
        with self._camera(camera, preview=True) as driver:
            return driver.monitor_rgb() if driver is not None else None

    def monitor_feedback(self, arm):
        """Read an existing PiPER SDK cache without connecting or subscribing."""
        driver = self._open.get(arm)
        if self._closed or driver is None or self.devices[arm]["driver"] != "piper":
            return {}
        readings = {}
        for stream in ("get_end_pose", "get_joints", "get_gripper_feedback"):
            try:
                readings[stream] = driver.call(stream)
            except Exception:
                # The streams have independent lifetimes. Do not substitute zeros.
                continue
        return readings

    def call(self, device_id: str, operation: str, **args) -> dict:
        if device_id in self._camera_locks:
            with self._camera(device_id, preview=False) as driver:
                return driver.call(operation, **args)
        return self._driver(device_id).call(operation, **args)

    def _release(self, key):
        lock = self._camera_locks.get(key)
        if lock is not None and not lock.acquire(blocking=False):
            return  # An SDK call is still in flight. Its finally block will release it.
        try:
            driver = self._open.pop(key, None)
            if driver is not None:
                driver.close()
        finally:
            if lock is not None:
                lock.release()

    def close(self):
        self._closed = True
        with ExitStack() as cleanup:
            for key in tuple(self._open):
                cleanup.callback(self._release, key)
