"""Identify the ball's free-flight dynamics from its triangulated 3D trajectory.

The model is constant acceleration, p(t) = p0 + v0 t + a t^2 / 2, fitted to all three world
axes jointly by linear least squares on the design matrix [1, t, t^2 / 2]. Gravity is then
estimated as g_est = |a|, and its direction is checked against -z.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

MIN_POINTS = 3  #: distinct frame times needed to fit p0, v0 and a
_DOWN = np.array([0.0, 0.0, -1.0])


@dataclass(frozen=True)
class BallisticFit:
    """Constant-acceleration trajectory fitted to 3D ball positions (world frame, z up)."""

    p0: FloatArray  #: (3,) position at t = 0 (m)
    v0: FloatArray  #: (3,) velocity at t = 0 (m/s)
    a: FloatArray  #: (3,) acceleration (m/s^2)
    g_est: float  #: |a| (m/s^2)
    angle_to_down_deg: float  #: angle between a and -z (deg); NaN if a = 0
    residual_rms: float  #: RMS 3D distance from the points to the fitted curve (m)
    n_points: int  #: points used in the fit (those with finite coordinates)

    def __post_init__(self) -> None:
        """Store read-only float64 copies of the vectors."""
        for field in ("p0", "v0", "a"):
            value = np.array(getattr(self, field), dtype=np.float64)
            value.flags.writeable = False
            object.__setattr__(self, field, value)

    def position(self, times: npt.ArrayLike) -> FloatArray:
        """Return the fitted positions (m) at ``times`` (s), shape (N, 3); a scalar gives (1, 3)."""
        t = np.atleast_1d(np.asarray(times, dtype=np.float64))[:, None]
        result: FloatArray = self.p0 + self.v0 * t + 0.5 * self.a * t**2
        return result


def fit_ballistic(times: npt.ArrayLike, points: npt.ArrayLike) -> BallisticFit:
    """Fit p(t) = p0 + v0 t + a t^2 / 2 to (N, 3) world points (m) at ``times`` (s).

    Rows with any NaN coordinate (frames not triangulated) are skipped.

    Raises
    ------
    ValueError
        If shapes disagree, or fewer than `MIN_POINTS` distinct times remain.
    """
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    if t.ndim != 1 or p.shape != (len(t), 3):
        raise ValueError(f"expected times (N,) and points (N, 3), got {t.shape} and {p.shape}")
    keep = np.isfinite(p).all(axis=1) & np.isfinite(t)
    t, p = t[keep], p[keep]
    if len(np.unique(t)) < MIN_POINTS:
        raise ValueError(f"need points at {MIN_POINTS} distinct times, got {len(np.unique(t))}")
    design = np.column_stack([np.ones_like(t), t, 0.5 * t**2])
    coef = np.linalg.lstsq(design, p, rcond=None)[0]
    p0, v0, a = coef
    residuals = p - design @ coef
    g_est = float(np.linalg.norm(a))
    angle = (
        math.degrees(math.acos(float(np.clip(a @ _DOWN / g_est, -1.0, 1.0))))
        if g_est > 0
        else math.nan
    )
    return BallisticFit(
        p0=p0,
        v0=v0,
        a=a,
        g_est=g_est,
        angle_to_down_deg=angle,
        residual_rms=float(np.sqrt((residuals**2).sum(axis=1).mean())),
        n_points=len(t),
    )
