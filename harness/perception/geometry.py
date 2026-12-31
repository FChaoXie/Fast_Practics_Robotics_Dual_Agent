"""Geometry on column vectors. Pure functions use metres and radians throughout."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _unit(vector):
    return vector * (1.0 / float(np.linalg.norm(vector)))


def look_at(eye_m, target_m, up=(0, 0, 1)):
    """Optical frame in a reference frame. The +Z axis points at the target."""
    eye = np.asarray(eye_m, dtype=float)
    forward = _unit(np.asarray(target_m) - eye)
    right = np.cross(forward, up)
    # Looking along 'up' leaves roll undefined. Choose a reproducible image axis.
    if not right.any():
        right = np.cross(forward, np.eye(3)[np.argmin(np.abs(forward))])
    right = _unit(right)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    result[:3, 3] = eye
    return result.tolist()


def relative_pose(T_base_tcp, delta_m=None, rotvec_rad=None, center_m=None,
                  reference="base", T_base_reference=None):
    """Rotate about a point, then translate. Inputs share the initial reference frame."""
    start = np.asarray(T_base_tcp, dtype=float)
    if T_base_reference is not None:
        frame = np.asarray(T_base_reference, dtype=float)
    else:
        frame = {"base": np.eye(4), "tcp": start}[reference]

    axes = frame[:3, :3]
    origin = start[:3, 3]
    center = origin if center_m is None else frame[:3, 3] + axes @ center_m
    delta = np.zeros(3) if delta_m is None else axes @ delta_m
    rotvec = np.zeros(3) if rotvec_rad is None else axes @ rotvec_rad
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    result = np.eye(4)
    result[:3, :3] = rotation @ start[:3, :3]
    result[:3, 3] = center + rotation @ (origin - center) + delta
    return result.tolist()


def _fk(dh, q_rad, tool, convention):
    if convention not in ("standard", "modified"):
        raise ValueError("DH convention must be standard or modified")
    pose = np.eye(4)
    for a, alpha, d, offset, q in np.column_stack((dh, q_rad)):
        c, s = np.cos(q + offset), np.sin(q + offset)
        ca, sa = np.cos(alpha), np.sin(alpha)
        if convention == "modified":
            # Craig MDH: Tx(a_{i-1}) Rx(alpha_{i-1}) Rz(theta_i) Tz(d_i).
            link = [[c, -s, 0, a],
                    [ca*s, ca*c, -sa, -sa*d],
                    [sa*s, sa*c, ca, ca*d],
                    [0, 0, 0, 1]]
        else:
            link = [[c, -s*ca,  s*sa, a*c],
                    [s,  c*ca, -c*sa, a*s],
                    [0,    sa,    ca,   d],
                    [0,     0,     0,   1]]
        pose = pose @ link
    return pose if tool is None else pose @ tool


def solve_fk(dh, q_rad, T_end_tcp=None, *, convention="standard"):
    """Explicit DH rows [a_m, alpha_rad, d_m, theta_offset_rad]. For configured PiPER use robot_fk."""
    return _fk(dh, q_rad, T_end_tcp, convention).tolist()


def solve_ik(dh, T_base_tcp, seed_rad, T_end_tcp=None, *, convention="standard", bounds_rad=None):
    """Local DH fit, optional [lower, upper] bounds. For configured PiPER use robot_ik."""
    target = np.asarray(T_base_tcp, dtype=float)

    def residual(q_rad):
        current = _fk(dh, q_rad, T_end_tcp, convention)
        delta = current[:3, 3] - target[:3, 3]
        rot = Rotation.from_matrix(current[:3, :3] @ target[:3, :3].T)
        return np.r_[delta, rot.as_rotvec()]

    options = {} if bounds_rad is None else dict(bounds=bounds_rad, gtol=1e-12, xtol=1e-12, ftol=1e-12)
    fit = least_squares(residual, seed_rad, **options)
    return {
        "q_rad": fit.x.tolist(),
        "T_base_tcp": solve_fk(dh, fit.x, T_end_tcp, convention=convention),
        "position_error_m": float(np.linalg.norm(fit.fun[:3])),
        "rotation_error_rad": float(np.linalg.norm(fit.fun[3:])),
        "evaluations": int(fit.nfev),
    }


def preview_motion(start, end, samples):
    """Sample a Cartesian segment with shortest-arc rotation. Geometry only."""
    from scipy.spatial.transform import Slerp

    a, b = np.asarray(start), np.asarray(end)
    t = np.linspace(0, 1, samples)
    poses = np.tile(np.eye(4), (samples, 1, 1))
    poses[:, :3, 3] = a[:3, 3] + t[:, None] * (b[:3, 3] - a[:3, 3])
    rotations = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]]))
    poses[:, :3, :3] = Slerp([0., 1.], rotations)(t).as_matrix()
    return poses.tolist()
