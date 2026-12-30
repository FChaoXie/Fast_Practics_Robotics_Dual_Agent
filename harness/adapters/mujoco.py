"""MuJoCo workcell. Devices are addressed by names, never by joint array slices."""
from __future__ import annotations

import os
from copy import copy
from pathlib import Path
from xml.etree import ElementTree as ET
from uuid import uuid4

import numpy as np


def _vec(values):
    return " ".join(map(str, values))


def _scene(devices):
    """A small laboratory scene generated independently of any robot assets."""
    doc = ET.fromstring("""
    <mujoco model="bench">
      <option timestep="0.002" integrator="implicitfast"/>
      <visual>
        <global offwidth="640" offheight="480"/>
        <quality offsamples="0"/>
        <headlight ambient=".4 .4 .4" diffuse=".6 .6 .6" specular="0 0 0"/>
      </visual>
      <default>
        <joint armature=".02" damping="3"/>
        <position kp="100"/>
        <geom rgba=".45 .52 .59 1" density="600"/>
      </default>
      <worldbody>
        <geom type="box" size=".7 .55 .025" pos=".35 0 -.025" rgba=".7 .7 .7 1"/>
        <body name="part" pos=".38 -.17 .025">
          <freejoint/>
          <geom type="box" size=".04 .03 .025" rgba=".95 .025 .025 1"/>
        </body>
        <geom type="box" size=".07 .045 .018" pos=".34 .17 .018" rgba=".02 .04 .95 1"/>
      </worldbody>
      <actuator/>
    </mujoco>""")
    world = doc.find("worldbody")
    actuators = doc.find("actuator")
    # Offset to each next joint at q=0, followed by wrist axes.
    axes = ["0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1"]
    offsets = ["0 0 .09", ".16 0 .19", ".16 0 -.07", ".04 0 0", "0 0 -.04", "0 0 -.04"]
    mounts = {"world": world}
    for dev in devices:
        if dev["kind"] != "arm":
            continue
        name = dev["id"]
        parent = ET.SubElement(world, "body", name=f"{name}_base",
                               pos=_vec(dev.get("pos", [0, 0, 0])),
                               quat=_vec(dev.get("quat", [1, 0, 0, 0])))
        ET.SubElement(parent, "geom", type="cylinder", size=".045 .0315", pos="0 0 .0315")
        pos = "0 0 .08"
        for i in range(dev["dof"]):
            joint = f"{name}_j{i+1}"
            parent = ET.SubElement(parent, "body", pos=pos, gravcomp="1")
            axis = axes[i] if i < len(axes) else axes[3 + i % 3]
            ET.SubElement(parent, "joint", name=joint, axis=axis)
            ET.SubElement(actuators, "position", joint=joint, name=joint)
            pos = offsets[i] if i < len(offsets) else "0 0 -.04"
            ET.SubElement(parent, "geom", type="capsule", fromto="0 0 0 " + pos, size=".017")
        mount = ET.SubElement(parent, "body", pos=pos, quat="0 0 1 0", gravcomp="1")
        mounts[name] = mount
        ET.SubElement(mount, "site", name=f"{name}_link6", rgba="0 0 0 0")
        ET.SubElement(mount, "geom", type="box", size=".023 .052 .01")
        ET.SubElement(mount, "site", name=f"{name}_tcp", pos="0 0 .07", rgba="0 0 0 0")
        if dev.get("gripper"):
            for sign, side in ((-1, "a"), (1, "b")):
                finger = f"{name}_finger_{side}"
                body = ET.SubElement(mount, "body", pos=f"0 {sign*.005} .05", gravcomp="1")
                ET.SubElement(body, "joint", name=finger, type="slide", axis=f"0 {sign} 0")
                ET.SubElement(body, "geom", type="box", size=".012 .005 .04")
                ET.SubElement(actuators, "position", name=finger, joint=finger, kp="360")
    for dev in devices:
        if dev["kind"] == "camera":
            mount = mounts[dev.get("mounted_on", "world")]
            ET.SubElement(mount, "camera", name=dev["id"], fovy=str(dev.get("fovy", 50)),
                          pos=_vec(dev.get("pos", [.36, 0, .95] if mount is world else [.07, 0, 0])),
                          quat=_vec(dev.get("quat", [1, 0, 0, 0] if mount is world else [0, 1, 0, 0])))
    return ET.tostring(doc, encoding="unicode")


def _transform(obj):
    T = np.eye(4)
    T[:3, :3] = obj.xmat.reshape(3, 3)
    T[:3, 3] = obj.xpos
    return T


class Mujoco:
    def __init__(self, config: dict, calibration: dict):
        if "gl" in config:
            os.environ.setdefault("MUJOCO_GL", config["gl"])
        import mujoco

        self.mj = mujoco
        self.devices = {dev["id"]: dev for dev in config["devices"]}
        if "model_path" in config:
            path = Path(config.get("directory", ".")) / config["model_path"]
            self.model = mujoco.MjModel.from_xml_path(str(path))
        else:
            self.model = mujoco.MjModel.from_xml_string(_scene(config["devices"]))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.renderers = {}
        self.session_id = uuid4().hex

    def close(self):
        for renderer in self.renderers.values():
            if hasattr(renderer, "close"):  # The 2.x renderer frees its contexts on destruction.
                renderer.close()
        self.renderers.clear()

    def _state_fields(self):
        # Single-bit selectors keep JSON fields independent of MuJoCo's packed layout.
        flags = int(self.mj.mjtState.mjSTATE_INTEGRATION)
        for i in range(flags.bit_length()):
            if flags & (1 << i):
                flag = self.mj.mjtState(1 << i)
                yield flag.name.removeprefix("mjSTATE_").lower(), flag

    def snapshot(self) -> dict:
        """JSON-compatible integration state, including free bodies and solver history."""
        state = {}
        for key, flag in self._state_fields():
            values = np.empty(self.mj.mj_stateSize(self.model, flag))
            self.mj.mj_getState(self.model, self.data, values, flag)
            state[key] = float(values[0]) if key == "time" else values.tolist()
        return state

    def restore(self, state: dict):
        """Reconstruct derived poses without integrating a new step."""
        for key, flag in self._state_fields():
            values = np.asarray(state[key], dtype=float).reshape(-1)
            self.mj.mj_setState(self.model, self.data, values, flag)
        self.mj.mj_forward(self.model, self.data)
        # mj_forward updates the warm start. Keep the saved solver input for the next step.
        self.data.qacc_warmstart[:] = state["warmstart"]
        self.session_id = uuid4().hex

    def _optical_pose(self, name):
        # OpenGL looks down -Z. Our optical frames look down +Z with Y pointing down.
        return _transform(self.data.cam(name)) @ np.diag([1, -1, -1, 1])

    def camera_mount(self, camera):
        """T_camera_tcp from the current MuJoCo kinematic state, without rendering."""
        dev = self.devices[camera]
        arm = self.devices[dev["mounted_on"]]
        optical = self._optical_pose(dev.get("camera_name", camera))
        tcp = _transform(self.data.site(arm.get("tcp", f"{arm['id']}_tcp")))
        return np.linalg.solve(optical, tcp).tolist()

    def _capture(self, dev):
        w, h = dev.get("size", [320, 240])
        if (w, h) not in self.renderers:
            self.renderers[w, h] = self.mj.Renderer(self.model, h, w)
        renderer = self.renderers[w, h]
        name = dev.get("camera_name", dev["id"])
        renderer.update_scene(self.data, camera=name)
        renderer.disable_depth_rendering()
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        f = float(h / (2 * np.tan(np.deg2rad(self.model.cam(name).fovy[0]) / 2)))
        return dict(rgb=rgb, depth=depth, camera=dev["id"], frame_id=uuid4().hex,
                    time_s=float(self.data.time), clock="simulation", sync="simultaneous",
                    sync_id=f"{self.session_id}@{self.data.time}",
                    K=[[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]], D=[0.0]*5,
                    T_world_camera=self._optical_pose(name).tolist())

    def _pose(self, dev):
        name = dev["id"]
        base = _transform(self.data.body(dev.get("base", f"{name}_base")))
        flange = _transform(self.data.site(dev.get("flange", f"{name}_link6")))
        tcp = _transform(self.data.site(dev.get("tcp", f"{name}_tcp")))
        return dict(T_base_tcp=np.linalg.solve(base, tcp).tolist(),
                    T_base_link6=np.linalg.solve(base, flange).tolist(),
                    T_world_base=base.tolist())

    def _indices(self, dev, gripper):
        name = dev["id"]
        if gripper:
            joints = dev.get("finger_joints", [f"{name}_finger_a", f"{name}_finger_b"])
            drives = dev.get("finger_actuators", joints)
        else:
            joints = dev.get("joints", [f"{name}_j{i+1}" for i in range(dev["dof"])])
            drives = dev.get("actuators", joints)
        ids = [self.model.joint(j).id for j in joints]
        return self.model.jnt_qposadr[ids], self.model.jnt_dofadr[ids], drives

    def _line(self, dev, target, qpos, dofs, samples):
        """Resolved-rate tracking of a Cartesian reference in a separate IK state."""
        from scipy.spatial.transform import Rotation

        m, mj = self.model, self.mj
        ik = mj.MjData(m)
        ik.qpos[:] = self.data.qpos
        name = dev["id"]
        base = _transform(self.data.body(dev.get("base", f"{name}_base")))
        site = m.site(dev.get("tcp", f"{name}_tcp")).id
        start = _transform(self.data.site(site))
        goal = base @ target
        twist = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
        jac = np.empty((6, m.nv))
        for t in samples:
            mj.mj_forward(m, ik)
            current = _transform(ik.site(site))
            rotation = Rotation.from_rotvec(t * twist).as_matrix() @ start[:3, :3]
            delta = np.r_[start[:3, 3] + t * (goal[:3, 3] - start[:3, 3]) - current[:3, 3],
                          Rotation.from_matrix(rotation @ current[:3, :3].T).as_rotvec()]
            mj.mj_jacSite(m, ik, jac[:3], jac[3:], site)
            J = jac[:, dofs]
            ik.qpos[qpos] += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), delta)
            yield ik.qpos[qpos]

    def call(self, device_id, operation, **args):
        dev = self.devices[device_id]
        if operation == "enable_arm":
            # Position actuators in this simulation are active from the first step.
            return dict(state="COMPLETED", source="mujoco", already_enabled=True)
        if operation == "stop_motion":
            # No background clock here. Discard the residual controller setpoint
            # at the next call boundary without advancing the simulated scene.
            for fingers in ((False, True) if dev.get("gripper") else (False,)):
                qpos, dofs, drives = self._indices(dev, fingers)
                ctrl = [self.model.actuator(act).id for act in drives]
                self.data.ctrl[ctrl] = self.data.qpos[qpos]
                self.data.qvel[dofs] = 0
            self.mj.mj_forward(self.model, self.data)
            return dict(state="COMPLETED", source="mujoco", time_s=float(self.data.time))
        if operation == "capture":
            return self._capture(dev)
        if operation == "get_end_pose":
            return self._pose(dev)
        gripper = operation in ("get_gripper_feedback", "set_gripper_width")
        qpos, dofs, drives = self._indices(dev, gripper)
        q = self.data.qpos[qpos]
        if operation == "get_joints":
            return {"q_rad": q.tolist()}
        if operation == "get_joint_velocities":
            return {"qd_rad_s": self.data.qvel[dofs].tolist()}
        if operation == "get_gripper_feedback":
            return {"width_m": float(q.sum())}

        self._integrate(dev, operation, args)
        feedback = "get_gripper_feedback" if gripper else "get_end_pose"
        return dict(state="COMPLETED", time_s=float(self.data.time),
                    observed=self.call(device_id, feedback))

    def _integrate(self, dev, operation, args, sample=None):
        """Run the same reference generator and position actuators for preview and execution."""
        gripper = operation == "set_gripper_width"
        qpos, dofs, drives = self._indices(dev, gripper)
        q = self.data.qpos[qpos]
        samples = np.linspace(0, 1, args.get("trajectory_steps", 200) + 1)[1:]
        if operation == "move_l":
            trajectory = self._line(dev, np.asarray(args["T_base_tcp"]), qpos, dofs, samples)
        elif operation in ("move_j", "set_gripper_width"):
            target = args["width_m"] / len(q) if gripper else np.asarray(args["q_rad"])
            trajectory = (q + t * (target - q) for t in samples)
        else:
            raise KeyError(operation)
        ctrl = [self.model.actuator(act).id for act in drives]
        for reference in trajectory:
            self.data.ctrl[ctrl] = reference
            self.mj.mj_step(self.model, self.data)
            if sample:
                sample()
        settle = args.get("settle_steps", 180)
        if sample:
            for _ in range(settle):
                self.mj.mj_step(self.model, self.data)
                sample()
        elif settle:
            self.mj.mj_step(self.model, self.data, nstep=settle)
        self.mj.mj_forward(self.model, self.data)

    def preview_contacts(self, arm, action, target, trajectory_steps=200, settle_steps=180):
        """Collect discrete contact pairs involving this arm on a private physics rollout."""
        if (type(trajectory_steps) is not int or trajectory_steps < 1 or
                type(settle_steps) is not int or settle_steps < 0):
            raise ValueError("Expected positive trajectory_steps and nonnegative settle_steps")
        dev = self.devices[arm]
        operation = "set_gripper_width" if action == "grip" else action
        key = {"move_j": "q_rad", "move_l": "T_base_tcp", "set_gripper_width": "width_m"}[operation]
        expected = {"q_rad": (dev["dof"],), "T_base_tcp": (4, 4), "width_m": ()}[key]
        if np.shape(target) != expected or not np.isfinite(target).all():
            raise ValueError(f"Expected a finite {key} target of shape {expected}")
        model = self.model
        rollout = copy(self)
        rollout.data = copy(self.data)
        # mj_step may leave contacts from a previous integration stage. Recompute
        # them at the actual sampled qpos, without changing the rollout solver.
        probe = copy(self.data)
        roots = {model.body(d.get("base", f"{name}_base")).id: name
                 for name, d in self.devices.items() if d["kind"] == "arm"}
        fingers = set()
        if dev.get("gripper"):
            joints = dev.get("finger_joints", [f"{arm}_finger_a", f"{arm}_finger_b"])
            fingers = {model.jnt_bodyid[model.joint(j).id] for j in joints}
        owners = [None] * model.nbody
        for body in range(1, model.nbody):
            parent = model.body_parentid[body]
            owners[body] = roots.get(body, owners[parent])
            if parent in fingers:
                fingers.add(body)
        pairs = {}
        step = 0

        def sample():
            nonlocal step
            probe.qpos[:] = rollout.data.qpos
            self.mj.mj_fwdPosition(model, probe)
            for contact in probe.contact:
                pair = tuple(sorted((int(contact.geom1), int(contact.geom2))))
                if pair[0] < 0:  # deformable flex contacts have no second rigid geom
                    continue
                if pair not in pairs:
                    bodies = [int(model.geom_bodyid[i]) for i in pair]
                    arms = [owners[b] for b in bodies]
                    if arm not in arms:
                        continue
                    kind = ("environment" if None in arms else
                            "self" if arms[0] == arms[1] else "other_arm")
                    pairs[pair] = dict(geom_ids=list(pair), body_ids=bodies, arms=arms, kind=kind,
                                       finger_contact=bool(fingers.intersection(bodies)),
                                       initial=step == 0, first_step=step, last_step=-1,
                                       samples=0, min_distance_m=float(contact.dist))
                record = pairs[pair]
                record["min_distance_m"] = min(record["min_distance_m"], float(contact.dist))
                if record["last_step"] != step:
                    record["samples"] += 1
                    record["last_step"] = step
            step += 1

        sample()
        rollout._integrate(dev, operation, {key: target, "trajectory_steps": trajectory_steps,
                                            "settle_steps": settle_steps}, sample)
        feedback = {"move_j": "get_joints", "move_l": "get_end_pose",
                    "set_gripper_width": "get_gripper_feedback"}[operation]
        return dict(arm=arm, samples=step, trajectory_steps=trajectory_steps,
                    settle_steps=settle_steps, interval_s=float(model.opt.timestep),
                    duration_s=float(rollout.data.time - self.data.time),
                    contacts=list(pairs.values()), new_pairs=sum(not p["initial"] for p in pairs.values()),
                    predicted=rollout.call(arm, feedback))
