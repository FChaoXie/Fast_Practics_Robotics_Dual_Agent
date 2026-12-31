"""Independent readouts for rigid motion and short-term RGB-D repeatability."""
from __future__ import annotations

import numpy as np

from harness.perception.active_view import pose, xyz


def _axes(residual):
    return dict(residual_m=residual.tolist(), error_m=float(np.linalg.norm(residual)),
                lateral_error_m=float(np.linalg.norm(residual[:2])),
                vertical_residual_m=float(residual[2]), vertical_error_m=abs(float(residual[2])))


def displacement(before, after, tolerance_m):
    """Estimate the displacement without choosing the estimator by its error."""
    local = np.linalg.solve(pose(before["T_base_tcp"]), np.r_[xyz(before["point_base_m"]), 1.])
    expected = (pose(after["T_base_tcp"]) @ local)[:3]
    raw = xyz(after["point_base_m"]) - expected
    raw_rise = float(after["point_base_m"][2] - before["point_base_m"][2])
    stats = dict(tolerance_m=tolerance_m, expected_point_m=expected.tolist(),
                 centroid_error_m=float(np.linalg.norm(raw)), centroid_residual_m=raw.tolist(),
                 centroid_rise_m=raw_rise)
    matched = None
    if not before.get("tracking_features"):
        reason = "no_reference_features"
    elif not after.get("tracking_features"):
        reason = "no_current_features"
    else:
        from harness.grasp.grasp_features import feature_motion
        matched = feature_motion(before, after)
        reason = "no_reliable_matches"
    if matched is None:
        return dict(stats, **_axes(raw), method="mask_median", fallback=reason, rise_m=raw_rise)
    # Preserve the full raw result for audit even when the mask center moves.
    residual = xyz(matched["residual_m"])
    result = dict(stats, **_axes(residual), method="features", feature_check=matched,
                  rise_m=matched["rise_m"], tracked_point_m=(expected + residual).tolist())
    # Opposing displacements from a rotating object can cancel in a signed
    # median. Retain the typical individual landmark error in that case.
    result["error_m"] = max(result["error_m"], matched["median_error_m"])
    return result


def _scatter(points):
    # Sample standard deviation, in metres. No estimate from a single point.
    std = np.std(points, axis=0, ddof=1)
    return dict(std_xyz_m=std.tolist(), lateral_std_m=float(np.linalg.norm(std[:2])),
                vertical_std_m=float(std[2]), std_3d_m=float(np.linalg.norm(std)))


def repeatability(samples):
    """Report short-term scatter, never substitute a mean for any acceptance test.

    Each displacement is measured against the first stationary observation.
    Express the residuals in the base axes, compensating measured TCP motion.
    A set with mixed feature support uses mask medians throughout.
    """
    if len(samples) < 2:
        return None
    checks = [m["stationary_check"] for m in samples[1:]]
    tracked = all(c["method"] == "features" for c in checks)
    key = "residual_m" if tracked else "centroid_residual_m"
    scatter = _scatter([[0., 0., 0.], *(c[key] for c in checks)])
    return dict(scatter, samples=len(samples), method="features" if tracked else "mask_median",
                frame_ids=[m["frame_id"] for m in samples],
                raw_center=_scatter([m["point_base_m"] for m in samples]),
                max_stationary_error_m=max(c["error_m"] for c in checks))
