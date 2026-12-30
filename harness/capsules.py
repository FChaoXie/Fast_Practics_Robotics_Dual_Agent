"""Batched Euclidean distances between finite segments and capsules in metres."""

import numpy as np


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _fraction(numerator, denominator):
    """Clamp a projection to [0, 1]. A zero-length direction starts at 0."""
    bounded = np.clip(numerator, 0., denominator)
    return np.divide(bounded, denominator, out=np.zeros_like(bounded), where=denominator > 0.)


def _distances(a, b, c, d):
    # Minimize |w + s*u - t*v|. First constrain only s. A cross product
    # avoids subtracting nearly equal squared lengths for shallow angles.
    u, v, w = b - a, d - c, a - c
    normal = np.cross(u, v)
    s = _fraction(_dot(np.cross(v, w), normal), _dot(normal, normal))
    # After minimizing over bounded s, the cost is still convex in t.
    # Clip its minimizer, then reproject onto AB for that fixed t. This
    # also handles parallel segments (s starts at 0) and degenerate points.
    uv = _dot(u, v)
    t = _fraction(_dot(w, v) + s * uv, _dot(v, v))
    s = _fraction(t * uv - _dot(w, u), _dot(u, u))
    delta = w + s[..., None] * u - t[..., None] * v
    distances = np.sqrt(_dot(delta, delta))
    # einsum may overflow without raising, even inside np.errstate.
    if not np.isfinite(distances).all():
        raise FloatingPointError("Segment distance is outside the finite range")
    return distances


def segment_distances(a, b, c, d):
    """Distances AB to CD. Endpoint shapes (..., 3) broadcast over leading axes."""
    points = tuple(np.asarray(p, dtype=float) for p in (a, b, c, d))
    if any(p.shape[-1:] != (3,) or not np.isfinite(p).all() for p in points):
        raise ValueError("Expected finite 3D endpoints")
    with np.errstate(over="raise", invalid="raise"):
        return _distances(*points)


def capsule_clearances(moving, stationary):
    """Return (samples, moving links, stationary links) gaps, negative on overlap.

    Both inputs use [ax, ay, az, bx, by, bz, radius] in the same frame. The
    first has shape (S, N, 7), the second (M, 7). Equal endpoints give a sphere.
    """
    moving = np.asarray(moving, dtype=float)
    stationary = np.asarray(stationary, dtype=float)
    for cells, ndim in ((moving, 3), (stationary, 2)):
        if (cells.ndim != ndim or cells.shape[-1] != 7 or not cells.size
                or not np.isfinite(cells).all() or np.any(cells[..., 6] <= 0.)):
            raise ValueError("Expected nonempty, finite (S, N, 7) and (M, 7) capsules with positive radii")
    p = moving[:, :, None, :]
    q = stationary
    with np.errstate(over="raise", invalid="raise"):
        distances = _distances(p[..., :3], p[..., 3:6], q[..., :3], q[..., 3:6])
        return distances - (p[..., 6] + q[..., 6])
