"""Rigid grasp transforms and bounded visual alignment in the working arm's base."""
import numpy as np
from scipy.spatial.transform import Rotation

from harness.perception.active_view import pose, xyz
from harness.perception.geometry import relative_pose


def placement_pose(T_base_destination, T_tcp_object=None, *, T_base_tcp=None, T_base_object=None,
                   T_destination_object=None, approach_offset_m=None):
    """Compute a TCP goal without motion. Supply T_tcp_object or simultaneous T_base_tcp and
    T_base_object during a rigid grasp. T_destination_object defaults to identity. Optional
    approach_offset_m is in destination axes. Check reachability separately before moving.
    """
    fixture = pose(T_base_destination)
    if T_tcp_object is None:
        if T_base_tcp is None or T_base_object is None:
            raise ValueError("Need T_tcp_object or a matching T_base_tcp and T_base_object")
        grasp = np.linalg.solve(pose(T_base_tcp), pose(T_base_object))
    else:
        if T_base_tcp is not None or T_base_object is not None:
            raise ValueError("Supply exactly one grasp description")
        grasp = pose(T_tcp_object)
    obj = fixture if T_destination_object is None else fixture @ pose(T_destination_object)
    goal = obj @ np.linalg.inv(grasp)
    above = None
    if approach_offset_m is not None:
        above = goal.copy()
        above[:3, 3] += fixture[:3, :3] @ xyz(approach_offset_m)
    return dict(T_tcp_object=grasp.tolist(), T_base_object_goal=obj.tolist(),
                T_base_tcp=goal.tolist(), T_base_approach=None if above is None else above.tolist())


def _basis(origin, markers, minimum):
    """A directed XY heading, or a right-handed frame from two ordered landmarks."""
    x = xyz(markers[0]) - xyz(origin)
    if len(markers) == 1:
        x[2] = 0.
    if np.linalg.norm(x) <= minimum:
        return None
    x /= np.linalg.norm(x)
    if len(markers) == 1:
        z = np.array([0., 0., 1.])
    else:
        z = np.cross(x, xyz(markers[1]) - xyz(origin))
        if np.linalg.norm(z) <= minimum:
            return None
        z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def orientation_error(origin, markers, destination, references, R_base_goal, minimum):
    """Shortest rotation in base axes. Never infer roll and pitch from a line."""
    current = _basis(origin, markers, minimum)
    if R_base_goal is None:
        goal = _basis(destination, references, minimum)
    else:
        goal = R_base_goal
        if len(markers) == 1:
            goal = _basis(np.zeros(3), [goal[:, 0]], 1e-8)
    if current is None or goal is None:
        return dict(gaps=["unobservable_target_orientation" if current is None
                          else "unobservable_destination_orientation"])
    rotvec = Rotation.from_matrix(goal @ current.T).as_rotvec()
    return dict(rotation_mode="yaw" if len(markers) == 1 else "xyz",
                target_points_m=markers, destination_points_m=references,
                R_base_observed=current.tolist(), R_base_goal=goal.tolist(),
                rotvec_rad=rotvec.tolist(), rotation_error_rad=float(np.linalg.norm(rotvec)))


def alignment_step(observation, max_translation_m, max_rotation_rad, rotation_tolerance_rad):
    """Rotate about the observed object origin, bounding TCP displacement including its lever arm."""
    tcp = pose(observation["T_base_tcp"])
    center = xyz(observation["point_base_m"])
    delta = xyz(observation["delta_m"])
    rot = np.zeros(3)
    angle = observation.get("rotation_error_rad")
    if angle is not None and angle > rotation_tolerance_rad:
        rot = xyz(observation["rotvec_rad"]) * min(1., max_rotation_rad / angle)
    # Arc length bounds the chord travelled by an offset TCP. Scale both
    # corrections together so a limited step still pivots about the object.
    bound = np.linalg.norm(delta) + np.linalg.norm(np.cross(rot, tcp[:3, 3] - center))
    scale = max_translation_m / bound if max_translation_m is not None and bound > max_translation_m else 1.
    if not rot.any():
        # Preserve the exact translation of older journalled alignments on resume.
        tcp[:3, 3] += delta * scale
        return tcp.tolist()
    return relative_pose(tcp, delta_m=delta * scale, rotvec_rad=rot * scale, center_m=center)
