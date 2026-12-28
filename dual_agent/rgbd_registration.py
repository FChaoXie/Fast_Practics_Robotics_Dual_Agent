"""CPU depth-to-color registration. Input depth is rectified, output Z is in metres.

Adapted from the Fast-RUA camera reprojection algorithm (RobotEra Team, 2026,
Apache-2.0). Camera-independent maps, validation and input contracts are local.
"""
import cv2
import numpy as np


class RGBDRegistration:
    """Precompute one fixed stream profile. All transforms use column vectors."""

    def __init__(self, size, color_k, distortion, depth_k, color_T_depth_m, depth_unit_m):
        width, height = size
        self.shape = (height, width)
        self.K = np.array(color_k, dtype=float)
        dist = np.asarray(distortion, dtype=float)
        kd = np.asarray(depth_k, dtype=float)
        t = np.asarray(color_T_depth_m, dtype=float)
        for k in self.K, kd:
            if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                    or not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0)
                    or not (0 <= k[0, 2] < width and 0 <= k[1, 2] < height)):
                raise ValueError("invalid_camera_intrinsics")
        if dist.shape not in ((5,), (8,)) or not np.isfinite(dist).all():
            raise ValueError("invalid_camera_distortion")
        if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(t[:3, :3]) <= 0):
            raise ValueError("invalid_depth_to_color")
        self.unit = float(depth_unit_m)
        if not np.isfinite(self.unit) or self.unit <= 0:
            raise ValueError("invalid_depth_unit")
        self.warp = cv2.initUndistortRectifyMap(self.K, dist, None, self.K, size, cv2.CV_32FC1)
        y, x = np.indices(self.shape, dtype=np.float32)
        rays = np.stack([(x-float(kd[0, 2]))/float(kd[0, 0]),
                         (y-float(kd[1, 2]))/float(kd[1, 1]), np.ones_like(x)], axis=-1)
        self.rays = rays @ t[:3, :3].astype(np.float32).T
        self.offset = t[:3, 3].astype(np.float32)

    def rectify(self, bgr, raw, unit):
        if (not isinstance(bgr, np.ndarray) or bgr.shape != (*self.shape, 3) or bgr.dtype != np.uint8
                or not isinstance(raw, np.ndarray) or raw.shape != self.shape or raw.dtype != np.uint16
                or not np.isclose(unit, self.unit, atol=1e-10)):
            raise ValueError("invalid_rgbd_profile_or_unit")
        rgb = cv2.cvtColor(cv2.remap(bgr, *self.warp, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        xyz = self.rays * (raw.astype(np.float32) * unit)[..., None] + self.offset
        x, y, z = xyz.transpose(2, 0, 1)
        denom = np.maximum(z, .001)
        u = np.rint(self.K[0, 0] * x / denom + self.K[0, 2]).astype(np.int32)
        v = np.rint(self.K[1, 1] * y / denom + self.K[1, 2]).astype(np.int32)
        h, w = self.shape
        valid = (raw > 0) & (z > .02) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if not valid.any():
            raise ValueError("no_valid_registered_depth")
        # Z-buffer: the nearest surface wins when depth pixels share a color pixel.
        aligned = np.full(self.shape, np.inf, np.float32)
        np.minimum.at(aligned, (v[valid], u[valid]), z[valid])
        aligned[~np.isfinite(aligned)] = 0
        return rgb, aligned
