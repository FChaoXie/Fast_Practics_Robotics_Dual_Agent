"""Registered RGB-D and point-cloud operations. Coordinates use metres and XYZ order."""
from __future__ import annotations

import numpy as np

from harness.perception import vision
from harness.runtime.observations import ImagePixels, frame_metadata


def _xyz(points):
    xyz = np.asarray(points, dtype=float)
    if xyz.shape == (0,):
        return xyz.reshape(0, 3)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite N×3 XYZ points")
    return xyz


def _rigid(matrix):
    pose = np.asarray(matrix, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError("Expected a right-handed rigid 4×4 transform")
    return pose


def _world(frame, T_world_camera):
    pose = frame.get("T_world_camera") if T_world_camera is None else T_world_camera
    if pose is None:
        raise LookupError("missing T_world_camera for this exposure")
    return _rigid(pose)


def to_world(frame, uv, z=None, T_world_camera=None):
    """Back-project an original pixel [u,v] to world coordinates using optical depth z in metres. If omitted, read z at that pixel."""
    if z is None:
        u, v = uv
        image = frame.get("depth")
        if image is None:
            raise LookupError("missing_depth")
        if u != int(u) or v != int(v) or min(u, v) < 0:
            raise IndexError("depth lookup requires an image pixel, or provide z")
        z = np.asarray(image)[int(v), int(u)]
    if not np.isfinite(z) or z <= 0:
        raise LookupError("missing_depth")
    point = vision.deproject(uv, z, frame["K"], frame.get("D"))
    return transform_points([point], _world(frame, T_world_camera))[0].tolist()


def to_pixel(frame, xyz, T_world_camera=None):
    """Project a 3D world point to floating-point pixel coordinates [u,v] in the original image, including lens distortion."""
    pose = _world(frame, T_world_camera)
    point = pose[:3, :3].T @ (np.asarray(xyz) - pose[:3, 3])
    if point[2] <= 0:
        raise LookupError("point outside forward half-space")
    pixels = vision.project(point, frame["K"], frame.get("D"))
    source = frame_metadata(frame)
    return ImagePixels(pixels, [source]) if source else pixels


def cloud(frame, mask=None, depth=None, T_world_camera=None):
    """Build an N×3 world point cloud from a frame. Optionally supply a mask from the same frame, completed depth and the camera pose at exposure."""
    data = frame if depth is None else {**frame, "depth": depth}
    shape = np.shape(data.get("depth"))
    if len(shape) != 2 or (mask is not None and np.shape(mask) != shape):
        raise ValueError("Expected matching 2D depth and mask")
    if frame.get("rgb") is not None and np.shape(frame["rgb"])[:2] != shape:
        raise ValueError("Depth must be aligned with the original image")
    if data.get("K") is None:
        raise LookupError("missing_intrinsics")
    return vision.point_cloud(data, mask, _world(frame, T_world_camera))


def transform_points(points, matrix):
    """Transform an N×3 point cloud from the source to the target frame with the 4×4 pose T_target_source."""
    matrix = _rigid(matrix)
    return _xyz(points) @ matrix[:3, :3].T + matrix[:3, 3]


def crop_cloud(cloud, lower, upper):
    """Crop points to the inclusive XYZ bounds [lower, upper], preserving their original order."""
    points = _xyz(cloud)
    lower, upper = _xyz([lower, upper])
    if np.any(lower > upper):
        raise ValueError("Invalid crop bounds")
    return points[np.all((lower <= points) & (points <= upper), axis=1)]


def merge_clouds(clouds):
    """Concatenate point clouds from multiple views in input order after registration to a common frame."""
    if not 2 <= len(clouds) <= 16:
        raise ValueError("Expected two to sixteen clouds")
    return np.concatenate([_xyz(points) for points in clouds], axis=0)


def filter_cloud(cloud, sigma=3.5):
    """Filter a compact target cloud with a one-sided MAD test on distance from the median point."""
    points = _xyz(cloud)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Invalid sigma")
    if not len(points):
        return points
    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    median = np.median(distances)
    mad = np.median(np.abs(distances - median))
    return points[distances <= median + sigma * (mad / 0.6744897501960817)]


def cloud_stats(cloud):
    """Return the point cloud centre, bounds, span and 5th, 50th and 95th percentiles along each XYZ axis."""
    points = _xyz(cloud)
    if not len(points):
        return {"count": 0, "gaps": ["empty_cloud"]}
    low, high = points.min(axis=0), points.max(axis=0)
    p05, p50, p95 = np.percentile(points, [5, 50, 95], axis=0)
    return dict(count=len(points), center=points.mean(axis=0).tolist(),
                lower=low.tolist(), upper=high.tolist(), span=(high - low).tolist(),
                p05=p05.tolist(), p50=p50.tolist(), p95=p95.tolist())


def cross_section(cloud, axis, center, thickness):
    """Extract a point cloud cross-section of the specified total thickness about the given coordinate. Use axis 0 for X, 1 for Y or 2 for Z."""
    points = _xyz(cloud)
    if type(axis) is not int or axis not in range(3) or not np.isfinite([center, thickness]).all() or thickness <= 0:
        raise ValueError("Invalid section axis, center or thickness")
    half = thickness / 2
    position = points[:, axis]
    return points[(center - half <= position) & (position <= center + half)]


def height_profile(cloud, axis=0, bins=12):
    """Bin points at equal intervals along X (0) or Y (1). Return each bin centre, count and height percentiles, with null heights for empty bins."""
    if type(axis) is not int or axis not in (0, 1) or type(bins) is not int or not 2 <= bins <= 128:
        raise ValueError("Expected axis 0 or 1, with 2 to 128 bins")
    points = _xyz(cloud)
    if not len(points):
        return {"bins": [], "range_m": None, "gaps": ["empty_cloud"]}
    position = points[:, axis]
    edges = np.linspace(position.min(), position.max(), bins + 1)
    # Interior edges go into the next bin. The last bin includes the end point.
    indices = np.searchsorted(edges[1:-1], position, side="right")
    order = np.argsort(indices)
    cuts = np.cumsum(np.bincount(indices, minlength=bins))[:-1]
    results = []
    for i, z in enumerate(np.split(points[order, 2], cuts)):
        median, high = np.percentile(z, [50, 95]).tolist() if len(z) else (None, None)
        results.append(dict(at_m=float((edges[i] + edges[i + 1]) / 2), count=len(z),
                            p50_m=median, p95_m=high))
    return {"range_m": [float(edges[0]), float(edges[-1])], "bins": results}


def _principal(cloud, dimension):
    """Use a thin SVD to avoid an N×N matrix for high-resolution depth maps."""
    points = _xyz(cloud)
    if len(points) <= dimension:
        raise ValueError("insufficient points for this geometry")
    # Subtract a local origin first. Repeated coordinates stay exactly constant
    # even when fitting a millimetre-sized feature far from the world origin.
    centered = points - points[0]
    shift = centered.mean(axis=0)
    center = points[0] + shift
    centered -= shift
    _, scales, basis = np.linalg.svd(centered, full_matrices=False)
    if np.linalg.matrix_rank(np.diag(scales)) < dimension:
        raise ValueError("degenerate point distribution")
    # Orient the two leading axes deterministically, then complete a right-handed basis.
    for row in basis[:2]:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    if len(basis) == 3:
        basis[2] = np.cross(basis[0], basis[1])
    return center, centered @ basis.T, basis


def fit_line(cloud):
    """Fit a line by orthogonal least squares. Return the centre, unit direction and RMS distance to the line."""
    center, local, axes = _principal(cloud, 1)
    rms = np.sqrt(np.mean(np.sum(local[:, 1:]**2, axis=1)))
    return dict(center=center.tolist(), axis=axes[0].tolist(), rms_m=float(rms))


def fit_plane(cloud):
    """Fit the plane normal·xyz + offset = 0. Return its unit normal, centre and orthogonal residual."""
    center, local, axes = _principal(cloud, 2)
    normal = axes[2]
    return dict(center=center.tolist(), normal=normal.tolist(),
                offset=float(-normal @ center), rms_m=float(np.sqrt(np.mean(local[:, 2]**2))))


def estimate_obb(cloud):
    """Compute an oriented bounding box with PCA. Rows of axes are the principal axes, and size_m gives the corresponding side lengths."""
    origin, local, axes = _principal(cloud, 2)
    low, high = local.min(axis=0), local.max(axis=0)
    center = origin + ((low + high) / 2) @ axes
    return dict(center=center.tolist(), axes=axes.tolist(), size_m=(high - low).tolist())


def fit_circle(cloud):
    """Fit a plane and circle to a 3D ring or arc. Report out-of-plane and radial residuals."""
    origin, local, axes = _principal(cloud, 2)
    xy = local[:, :2]
    # The centered plane coordinates have zero mean. Eliminate the constant
    # from the squared radius equation, then recover the radius in metres.
    squared = np.sum(xy**2, axis=1)
    offset = np.linalg.lstsq(2 * xy, squared - squared.mean(), rcond=None)[0]
    radius = np.sqrt(squared.mean() + offset @ offset)
    center = origin + offset @ axes[:2]
    radial = np.linalg.norm(xy - offset, axis=1) - radius
    rms = np.sqrt(np.mean(radial**2 + local[:, 2]**2))
    return dict(center=center.tolist(), normal=axes[2].tolist(),
                radius_m=float(radius), rms_m=float(rms))


def estimate_alignment(source, target):
    """Compute the offset delta_m from source to target, the 3D distance distance_m and the horizontal distance xy_m."""
    start, end = _xyz([source, target])
    delta = end - start
    return dict(delta_m=delta.tolist(), distance_m=float(np.linalg.norm(delta)),
                xy_m=float(np.linalg.norm(delta[:2])))


def estimate_clearance(outer_m, inner_m):
    """Compute diametral and radial clearance from the bore and pin diameters. Negative values indicate interference."""
    if not np.isfinite([outer_m, inner_m]).all() or min(outer_m, inner_m) <= 0:
        raise ValueError("Expected two positive diameters")
    difference = outer_m - inner_m
    return {"diametral_m": difference, "radial_m": difference / 2}


def _error_bound(uncertainty_m):
    if (isinstance(uncertainty_m, bool) or not isinstance(uncertainty_m, (int, float))
            or not np.isfinite(uncertainty_m) or uncertainty_m < 0):
        raise ValueError("Specify a finite nonnegative combined error bound in metres")
    return float(uncertainty_m)


def projected_clearance(moving_points, fixed_points, normal, uncertainty_m):
    """Project two measured N×3 envelopes in one frame onto the fixed-to-moving normal.
    Supply swept samples for a path. Returns the signed lower bound for the supplied samples
    only. This calculation cannot check unseen surfaces or certify a trajectory.
    """
    moving, fixed = _xyz(moving_points), _xyz(fixed_points)
    direction = np.asarray(normal, dtype=float)
    length = np.linalg.norm(direction)
    bound = _error_bound(uncertainty_m)
    if direction.shape != (3,) or not np.isfinite(length) or length <= 0:
        raise ValueError("Expected a finite directed normal")
    if not len(moving) or not len(fixed):
        return dict(gaps=["missing_clearance_samples"])
    axis = direction / length
    separation = float(np.min(moving @ axis) - np.max(fixed @ axis))
    if not np.isfinite(separation):
        raise ValueError("Nonfinite separation")
    return dict(separation_m=separation, clearance_m=separation - bound, uncertainty_m=bound,
                scope="supplied_samples", normal=axis.tolist())


def compare_axial_offsets(source_ends, source_mark, reference_ends, reference_mark, uncertainty_m, tolerance_m):
    """Compare end correspondences after hypothetical centering. Order both measured endpoint
    pairs in the same intended direction. Use metres and a combined offset error bound.
    An ambiguous outcome never selects an orientation or authorizes motion.
    """
    def offset(ends, mark):
        a, b = _xyz(ends)
        point = _xyz([mark])[0]
        length = np.linalg.norm(b - a)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Two distinct endpoints are required")
        return float((point - (a + b) / 2) @ ((b - a) / length))

    bound, tolerance = _error_bound(uncertainty_m), _error_bound(tolerance_m)
    source, reference = offset(source_ends, source_mark), offset(reference_ends, reference_mark)
    errors = dict(direct=abs(source - reference), reversed=abs(-source - reference))
    if not all(np.isfinite(v) for v in errors.values()):
        raise ValueError("Nonfinite offsets")
    remaining = [k for k, v in errors.items() if v - bound <= tolerance]
    orientation = remaining[0] if len(remaining) == 1 and errors[remaining[0]] + bound <= tolerance else None
    return dict(orientation=orientation, remaining_hypotheses=remaining, centered_mismatch_m=errors,
                source_offset_m=source, reference_offset_m=reference, uncertainty_m=bound,
                tolerance_m=tolerance, scope="centered_hypotheses")


def register(catalog):
    for fn in (to_world, to_pixel, cloud, transform_points, crop_cloud, merge_clouds,
               filter_cloud, cloud_stats, cross_section, height_profile, fit_line,
               fit_plane, estimate_obb, fit_circle, estimate_alignment, estimate_clearance,
               projected_clearance, compare_axial_offsets):
        catalog.register(fn.__name__)(fn)
