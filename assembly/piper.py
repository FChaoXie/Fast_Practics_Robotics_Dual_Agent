"""PiPER geometry from the manufacturer URDF, independent of any simulator."""
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets" / "piper"
URDF = ET.parse(ASSETS / "piper_description.urdf")


def pose(xyz, rot=None):
    t = np.eye(4)
    t[:3, 3] = xyz
    if rot is not None:
        t[:3, :3] = rot
    return t


def transform(xyz_rpy):
    x, y, z, r, p, a = xyz_rpy
    rot = np.eye(3)
    for axis, angle in zip(np.eye(3), (r, p, a)):
        rot = cv2.Rodrigues(axis * angle)[0] @ rot
    return pose([x, y, z], rot)


def origin(j):
    e = j.find('origin')
    return transform(np.fromstring(e.get('xyz')+' '+e.get('rpy'), sep=' '))


JOINTS = [URDF.find(f"joint[@name='joint{i}']") for i in range(1, 7)]
OFFSETS = list(map(origin, JOINTS))
LIMITS = np.array([[float(j.find('limit').get(k)) for k in ('lower', 'upper')] for j in JOINTS])


def fk(q, tcp):
    t = np.eye(4)
    for j, a in zip(OFFSETS, q, strict=True):
        t = t @ j @ pose([0]*3, cv2.Rodrigues(np.array([0., 0., a]))[0])
    return t @ tcp


def difference(goal, actual):
    rv = cv2.Rodrigues(goal[:3, :3] @ actual[:3, :3].T)[0].ravel()
    return np.r_[goal[:3, 3] - actual[:3, 3], rv]


def ik(goal, start, tcp):
    q = np.array(start, dtype=float)
    for _ in range(80):
        t = fk(q, tcp)
        err = difference(goal, t)
        if np.linalg.norm(err) < 2e-6:
            return q
        J = np.column_stack([difference(fk(q + d, tcp), t) for d in np.eye(6)*1e-4]) / 1e-4
        dq = np.linalg.solve(J.T @ J + 1e-5*np.eye(6), J.T @ err)
        q = np.clip(q + dq/max(1, np.linalg.norm(dq)/.15), *LIMITS.T)
    raise ValueError("no continuous PiPER IK solution within limits")
