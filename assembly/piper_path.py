"""Offline planning in PiPER's CAN joint reference. All public lengths are metres."""
from math import ceil
import cv2
import numpy as np

from .piper import difference, pose

# Modified DH for the 2-degree offset model. Cross-check against CAN before use.
ALPHA = np.deg2rad([0, -90, 0, 90, -90, 90])
A = [0., 0., .28503, -.02198, 0., 0.]
D = [.123, 0., 0., .25075, 0., .091]
OFFSET = np.deg2rad([0., -172.22, -102.78, 0., 0., 0.])
# Conservative intersection with the installed SDK's standard joint preset.
LOW = np.array([-2.6179, 0., -2.967, -1.745, -1.22, -2.09439])
HIGH = np.array([2.6179, 3.14, 0., 1.745, 1.22, 2.09439])
J_STEP = np.deg2rad(.5)
# Keep the previous minimum sampled centre-line separation without requiring
# a per-station manual value. This is not a measured clearance to obstacles.
DEFAULT_LINK_DISTANCE_M = .10


def link_distance(profile):
    value = profile.get("min_link_distance_m")
    return DEFAULT_LINK_DISTANCE_M if value is None else value


def check_q(q):
    if np.shape(q) != (6,) or not np.all((LOW <= q) & (q <= HIGH)):
        raise ValueError("joint_limit")


def links(q):
    t = np.eye(4)
    chain = [t]
    for theta, alpha, a, d in zip(q + OFFSET, ALPHA, A, D, strict=True):
        c, s, u, v = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        t = t @ np.array([[c, -s, 0, a], [s*u, c*u, -v, -d*v],
                          [s*v, c*v, u, d*u], [0, 0, 0, 1]])
        chain.append(t)
    return chain


def near(x, y, distance=.0008, angle=np.deg2rad(.3)):
    delta = difference(x, y)
    return np.linalg.norm(delta[:3]) < distance and np.linalg.norm(delta[3:]) < angle


def inverse(end, seed):
    q = seed.copy()
    for _ in range(40):
        actual = links(q)[-1]
        err = difference(end, actual)
        if np.linalg.norm(err) < 3e-6:
            check_q(q)
            return q
        jac = np.column_stack([difference(links(q + d)[-1], actual)
                               for d in np.eye(6)*1e-4]) / 1e-4
        dq = np.linalg.solve(jac.T @ jac + np.eye(6)*1e-6, jac.T @ err)
        q = np.clip(q + dq / max(1., np.linalg.norm(dq)/.05), LOW, HIGH)
    raise ValueError("no_continuous_ik")


def waypoints(q, tool, action, target):
    """Yield quantized joint commands. Validate actual segment midpoints for MOVE_L."""
    if action == "move_j":
        check_q(target)
        goals = [(target, 1.)]
    else:
        start = links(q)[-1] @ tool
        delta = difference(target, start)
        length, turn = np.linalg.norm(delta[:3]), np.linalg.norm(delta[3:])
        if length > .45 or turn > np.pi/2:
            raise ValueError("linear_span_exceeded")
        count = max(1, ceil(length/.001), ceil(turn/J_STEP))

        def linear(f):
            return pose(start[:3, 3] + f*delta[:3],
                        cv2.Rodrigues(f*delta[3:])[0] @ start[:3, :3])

        goals = ((linear(i/count) @ np.linalg.inv(tool), i/count) for i in range(1, count+1))

    last, prev_f = q, 0.
    for goal, f in goals:
        dest = goal if action == "move_j" else inverse(goal, last)
        span = np.max(abs(dest - last))
        if action == "move_l" and span > np.deg2rad(3):
            raise ValueError("ik_branch_jump")
        steps = max(1, ceil(span/J_STEP))
        for k in range(1, steps+1):
            mid = last + (dest-last)*((k-.5)/steps)
            point = last + (dest-last)*(k/steps)
            point = np.deg2rad(np.rint(np.rad2deg(point)*1000)/1000)
            check_q(point)
            if action == "move_l":
                for sample, idx in ((mid,k-.5), (point,k)):
                    ideal = linear(prev_f + (f-prev_f)*idx/steps)
                    if not near(links(sample)[-1] @ tool, ideal, .00015, np.deg2rad(.1)):
                        raise ValueError("linear_deviation")
            yield point
        prev_f, last = f, point


def _segment(x, y):
    return np.linspace(x, y, 2 + ceil(np.linalg.norm(y-x)/.008))


def _separate(a, b, clearance):
    # Account for the unsampled interval between neighbouring points.
    diff = a[:, None, :] - b
    if np.min(np.einsum("ijk,ijk->ij", diff, diff)) <= (clearance+.008)**2:
        raise ValueError("link_clearance")


class Geometry:
    """Sampled link centre lines including tool and wrist-camera mount, in A base."""
    def __init__(self, info, profile):
        self.bases = {r: np.array(a["operator_T_base"]) for r,a in info["arms"].items()}
        self.tools = {r: np.array(a["end_T_tcp"]) for r,a in info["arms"].items()}
        self.cameras = {r: np.array(info["mounts"][name]) for name,r in info["cameras"].items() if r}
        self.boxes = profile.get("workspace_in_operator_m") or {}
        self.margin = link_distance(profile)

    def cloud(self, arm, q):
        check_q(q)
        chain = [self.bases[arm] @ t for t in links(q)]
        end = chain[-1]
        tcp = (end @ self.tools[arm])[:3, 3]
        camera = (end @ self.cameras[arm])[:3, 3]
        box = self.boxes.get(arm)
        if box is not None:
            lo, hi = box
            if not np.all((lo <= tcp) & (tcp <= hi)):
                raise ValueError(f"{arm}: tcp_outside_workspace")
        p = [t[:3, 3] for t in chain]
        base, upper = _segment(p[0], p[1]), _segment(p[2], p[3])
        forearm = _segment(p[3], p[4])
        wrist = np.vstack([_segment(p[4], p[6]), _segment(p[6], tcp), _segment(p[6], camera)])
        _separate(base, forearm, self.margin)
        _separate(np.vstack([base, upper]), wrist, self.margin)
        return np.vstack([base, upper, forearm, wrist])

    def check(self, arm, q, fixed):
        _separate(self.cloud(arm, q), fixed, self.margin)
