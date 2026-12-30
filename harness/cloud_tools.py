"""Registered RGB-D and point-cloud operations. Coordinates use metres and XYZ order."""
from __future__ import annotations

import numpy as np

from . import vision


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
    """用原图 [u,v] 像素和光轴深度 z（米）反投影到世界系。省略 z 时读取对应像素。"""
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
    """将世界系三维点投影到原图，返回包含镜头畸变的 [u,v] 浮点像素。"""
    pose = _world(frame, T_world_camera)
    point = pose[:3, :3].T @ (np.asarray(xyz) - pose[:3, 3])
    if point[2] <= 0:
        raise LookupError("point outside forward half-space")
    return vision.project(point, frame["K"], frame.get("D"))


def cloud(frame, mask=None, depth=None, T_world_camera=None):
    """由帧生成世界系 N×3 点云。可指定同帧掩码、补全深度、曝光时相机位姿。"""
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
    """利用 4×4 位姿 T_target_source 把源系 N×3 点云变换到目标系。"""
    matrix = _rigid(matrix)
    return _xyz(points) @ matrix[:3, :3].T + matrix[:3, 3]


def crop_cloud(cloud, lower, upper):
    """按 XYZ 闭区间 [lower, upper] 裁剪点云，保留原始顺序。"""
    points = _xyz(cloud)
    lower, upper = _xyz([lower, upper])
    if np.any(lower > upper):
        raise ValueError("Invalid crop bounds")
    return points[np.all((lower <= points) & (points <= upper), axis=1)]


def merge_clouds(clouds):
    """按输入顺序拼接已配准到同一坐标系的多视角点云。"""
    if not 2 <= len(clouds) <= 16:
        raise ValueError("Expected two to sixteen clouds")
    return np.concatenate([_xyz(points) for points in clouds], axis=0)


def filter_cloud(cloud, sigma=3.5):
    """对紧凑目标点云按到中位点的距离做单侧 MAD 离群点过滤。"""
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
    """点云高度和范围统计。按 XYZ 返回中心、上下界、跨度和 5、50、95 分位。"""
    points = _xyz(cloud)
    if not len(points):
        return {"count": 0, "gaps": ["empty_cloud"]}
    low, high = points.min(axis=0), points.max(axis=0)
    p05, p50, p95 = np.percentile(points, [5, 50, 95], axis=0)
    return dict(count=len(points), center=points.mean(axis=0).tolist(),
                lower=low.tolist(), upper=high.tolist(), span=(high - low).tolist(),
                p05=p05.tolist(), p50=p50.tolist(), p95=p95.tolist())


def cross_section(cloud, axis, center, thickness):
    """以给定坐标为中心提取指定总厚度的点云截面。axis 为 X=0、Y=1、Z=2。"""
    points = _xyz(cloud)
    if type(axis) is not int or axis not in range(3) or not np.isfinite([center, thickness]).all() or thickness <= 0:
        raise ValueError("Invalid section axis, center or thickness")
    half = thickness / 2
    position = points[:, axis]
    return points[(center - half <= position) & (position <= center + half)]


def height_profile(cloud, axis=0, bins=12):
    """沿 X=0 或 Y=1 等宽分箱，返回每箱中心、点数和高度分位数。空箱高度为 null。"""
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
    """正交最小二乘拟合直线，返回中心、单位长轴及点到轴线的均方根距离。"""
    center, local, axes = _principal(cloud, 1)
    rms = np.sqrt(np.mean(np.sum(local[:, 1:]**2, axis=1)))
    return dict(center=center.tolist(), axis=axes[0].tolist(), rms_m=float(rms))


def fit_plane(cloud):
    """拟合平面 normal·xyz + offset = 0，返回单位法向、中心和正交残差。"""
    center, local, axes = _principal(cloud, 2)
    normal = axes[2]
    return dict(center=center.tolist(), normal=normal.tolist(),
                offset=float(-normal @ center), rms_m=float(np.sqrt(np.mean(local[:, 2]**2))))


def estimate_obb(cloud):
    """PCA 有向包围盒。axes 的行是主轴，size_m 是各轴对应的边长。"""
    origin, local, axes = _principal(cloud, 2)
    low, high = local.min(axis=0), local.max(axis=0)
    center = origin + ((low + high) / 2) @ axes
    return dict(center=center.tolist(), axes=axes.tolist(), size_m=(high - low).tolist())


def fit_circle(cloud):
    """三维圆周或圆弧的平面拟合与圆拟合。残差含离面误差和径向误差。"""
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
    """计算目标相对源点的偏移 delta_m、三维距离 distance_m 和水平距离 xy_m。"""
    start, end = _xyz([source, target])
    delta = end - start
    return dict(delta_m=delta.tolist(), distance_m=float(np.linalg.norm(delta)),
                xy_m=float(np.linalg.norm(delta[:2])))


def estimate_clearance(outer_m, inner_m):
    """输入孔内径和销外径，求直径差和径向间隙，负值表示几何干涉。"""
    if not np.isfinite([outer_m, inner_m]).all() or min(outer_m, inner_m) <= 0:
        raise ValueError("Expected two positive diameters")
    difference = outer_m - inner_m
    return {"diametral_m": difference, "radial_m": difference / 2}


def register(catalog):
    for fn in (to_world, to_pixel, cloud, transform_points, crop_cloud, merge_clouds,
               filter_cloud, cloud_stats, cross_section, height_profile, fit_line,
               fit_plane, estimate_obb, fit_circle, estimate_alignment, estimate_clearance):
        catalog.register(fn.__name__)(fn)
