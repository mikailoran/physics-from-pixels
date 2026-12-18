"""Triangulate 3D ball positions from pixel measurements in calibrated cameras.

Each point is first estimated by the linear DLT, with every view's pixels mapped to [-1, 1]
and every equation scaled to unit norm so the system is well conditioned. It is then
optionally refined by minimising the reprojection error in pixels with
`scipy.optimize.least_squares`. Views where the ball was not measured (NaN pixels) are left out.
A point that lands behind one of its cameras (inconsistent measurements) is returned as NaN.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from pfp.cameras import Camera

FloatArray = npt.NDArray[np.float64]

MIN_VIEWS = 2  #: views needed to triangulate a point


@dataclass(frozen=True)
class Triangulation:
    """3D points estimated from several views, with their reprojection errors."""

    points: FloatArray  #: (N, 3) world positions (m); NaN where not triangulable
    reprojection_errors: FloatArray  #: (N, V) pixel distance per view; NaN where not measured

    def __post_init__(self) -> None:
        """Store read-only float64 copies of the arrays."""
        for field in ("points", "reprojection_errors"):
            value = np.array(getattr(self, field), dtype=np.float64)
            value.flags.writeable = False
            object.__setattr__(self, field, value)


def _normalising_transform(cam: Camera) -> FloatArray:
    """Return the 3x3 map taking this camera's pixel range onto [-1, 1] x [-1, 1]."""
    return np.array(
        [[2.0 / cam.W, 0.0, -1.0], [0.0, 2.0 / cam.H, -1.0], [0.0, 0.0, 1.0]],
    )


def triangulate_dlt(cameras: Sequence[Camera], pixels: npt.ArrayLike) -> FloatArray:
    """Return the linear (DLT) estimate of one world point (m) seen at ``pixels``.

    ``pixels`` is (V, 2), one (u, v) per camera, all finite. The result may be non-finite or
    behind a camera when the measurements are inconsistent.

    Raises
    ------
    ValueError
        If fewer than `MIN_VIEWS` views are given.
    """
    uv = np.asarray(pixels, dtype=np.float64)
    if len(uv) < MIN_VIEWS:
        raise ValueError(f"need at least {MIN_VIEWS} views, got {len(uv)}")
    rows = []
    for cam, (u, v) in zip(cameras, uv, strict=True):
        norm = _normalising_transform(cam)
        P = norm @ cam.P
        un, vn, _ = norm @ np.array([u, v, 1.0])
        rows.extend([un * P[2] - P[0], vn * P[2] - P[1]])
    system = np.array(rows)
    system /= np.linalg.norm(system, axis=1, keepdims=True)
    homogeneous = np.linalg.svd(system)[2][-1]
    result: FloatArray = homogeneous[:3] / homogeneous[3]
    return result


def refine_point(cameras: Sequence[Camera], pixels: npt.ArrayLike, start: FloatArray) -> FloatArray:
    """Return the world point (m) minimising the summed squared reprojection error (px).

    Starts from ``start`` (e.g. the DLT estimate) and uses Levenberg-Marquardt.
    """
    uv = np.asarray(pixels, dtype=np.float64)

    def residuals(x: FloatArray) -> FloatArray:
        """Pixel residuals of ``x`` in every view, flattened."""
        return np.concatenate([cam.project(x)[0] - p for cam, p in zip(cameras, uv, strict=True)])

    result: FloatArray = least_squares(residuals, start, method="lm").x
    return result


def _in_front(cameras: Sequence[Camera], point: FloatArray) -> bool:
    """Return whether ``point`` is finite and in front of every camera."""
    return bool(np.isfinite(point).all()) and all(cam.to_camera(point)[0, 2] > 0 for cam in cameras)


def triangulate(
    cameras: Sequence[Camera], pixels: npt.ArrayLike, *, refine: bool = True
) -> Triangulation:
    """Triangulate N points from their pixels in V cameras.

    ``pixels`` is (V, N, 2) in our pixel convention; NaN marks a view that did not measure the
    point. Points measured in fewer than 2 views, or landing behind a camera that measured them,
    come back as NaN. ``refine`` adds the reprojection-error refinement after the DLT.

    Raises
    ------
    ValueError
        If ``pixels`` is not (V, N, 2) with one entry per camera.
    """
    uv = np.asarray(pixels, dtype=np.float64)
    if uv.ndim != 3 or uv.shape[0] != len(cameras) or uv.shape[2] != 2:
        raise ValueError(f"pixels must be ({len(cameras)}, N, 2), got {uv.shape}")
    n_points = uv.shape[1]
    points = np.full((n_points, 3), np.nan)
    for i in range(n_points):
        seen = np.isfinite(uv[:, i]).all(axis=1)
        if seen.sum() < MIN_VIEWS:
            continue
        views = [cam for cam, ok in zip(cameras, seen, strict=True) if ok]
        point = triangulate_dlt(views, uv[seen, i])
        if refine and _in_front(views, point):
            point = refine_point(views, uv[seen, i], point)
        if _in_front(views, point):
            points[i] = point
    errors = np.stack(
        [np.linalg.norm(cam.project(points) - uv[c], axis=1) for c, cam in enumerate(cameras)],
        axis=1,
    )
    return Triangulation(points=points, reprojection_errors=errors)
