"""Score a run's measurements and identified dynamics against the exact ground truth.

Computes the metrics of SPEC §6.9 and the acceptance checks of SPEC §7.6, plus the check that
the ball stays fully inside both images (SPEC §7.5). `summary_to_json` gives the content of
``summary.json``; non-finite values are written as null.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from pfp.cameras import Camera
from pfp.config import Config
from pfp.detect import Detection
from pfp.identify import BallisticFit
from pfp.sim import GroundTruth
from pfp.triangulate import Triangulation

FloatArray = npt.NDArray[np.float64]

MAX_CAMERA_RAY_ERROR_RAD = 1e-5  #: SPEC §7.1: our rays vs Mitsuba's
MIN_DETECTION_RATE = 1.0  #: SPEC §7.6: every frame detected in every camera
MAX_POSITION_RMS_MM = 5.0  #: SPEC §7.6: 3D RMS error
MAX_G_REL_ERROR_PCT = 2.0  #: SPEC §7.6: relative error of g
MAX_ANGLE_TO_DOWN_DEG = 1.0  #: SPEC §7.6: angle between a and -z
M_TO_MM = 1000.0  #: millimetres per metre
_PIXEL_EDGE = 0.5  # pixel centres are integers, so the image spans -0.5 .. W - 0.5


@dataclass(frozen=True)
class CameraMetrics:
    """Measurement quality in one camera over all frames."""

    name: str
    detection_rate: float  #: fraction of frames where the ball was found, in [0, 1]
    detection_error_rms_px: float  #: detected centroid vs projected GT centre
    detection_error_max_px: float
    detection_bias_px: tuple[float, float]  #: mean (du, dv) of detected minus projected GT
    reprojection_rms_px: float  #: triangulated point reprojected vs detection


@dataclass(frozen=True)
class Check:
    """One acceptance criterion and whether this run meets it."""

    name: str
    value: float
    comparison: str  #: how value must relate to limit: "<", ">=" or "=="
    limit: float
    passed: bool


@dataclass(frozen=True)
class Summary:
    """All metrics of one run; written to ``summary.json``."""

    n_frames: int
    position_error_rms_mm: float  #: triangulated vs GT ball centre, 3D
    position_error_max_mm: float
    p0: tuple[float, float, float]  #: identified position at t = 0 (m, world)
    v0: tuple[float, float, float]  #: identified velocity at t = 0 (m/s)
    a: tuple[float, float, float]  #: identified acceleration (m/s^2)
    g_est: float  #: |a| (m/s^2)
    g_true: float  #: |gravity| used by the simulation (m/s^2)
    g_rel_error_pct: float
    angle_to_down_deg: float  #: angle between a and -z
    p0_error_mm: float  #: |p0 - launch position|
    v0_error_mm_s: float  #: |v0 - launch velocity|
    frames_ball_outside: int  #: (camera, frame) pairs where the ball is not fully in the image
    camera_ray_error_rad: float  #: largest ray angle between our cameras and Mitsuba's
    cameras: tuple[CameraMetrics, ...]
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        """Whether every acceptance check passed."""
        return all(check.passed for check in self.checks)


def sphere_inside_image(cam: Camera, center: npt.ArrayLike, radius: float) -> bool:
    """Return whether a sphere's whole image lies inside the picture of ``cam``.

    ``center`` is in world coordinates (m). Exact: the sphere must lie in front of the camera
    and on the inner side of the four planes through the camera centre and the image edges
    (pixel edges at -0.5 and W - 0.5, H - 0.5), at a distance of at least ``radius``.
    """
    c = cam.to_camera(center)[0]
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    left, right = -_PIXEL_EDGE, cam.W - _PIXEL_EDGE
    top, bottom = -_PIXEL_EDGE, cam.H - _PIXEL_EDGE
    normals = np.array(
        [
            [fx, 0.0, cx - left],  # u > left
            [-fx, 0.0, right - cx],  # u < right
            [0.0, fy, cy - top],  # v > top
            [0.0, -fy, bottom - cy],  # v < bottom
        ]
    )
    distances = normals @ c / np.linalg.norm(normals, axis=1)
    return bool(c[2] > radius and (distances >= radius).all())


def _rms(values: FloatArray) -> float:
    """Return the root mean square of the finite entries; NaN if there are none."""
    finite = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(finite**2))) if finite.size else math.nan


def _max(values: FloatArray) -> float:
    """Return the largest finite entry; NaN if there are none."""
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else math.nan


def _vector(values: FloatArray) -> tuple[float, float, float]:
    """Return a 3-vector as a tuple of Python floats."""
    return (float(values[0]), float(values[1]), float(values[2]))


def _camera_metrics(
    cam: Camera, detections: Sequence[Detection], gt: GroundTruth, reprojection: FloatArray
) -> CameraMetrics:
    """Measure detection and reprojection quality in one camera."""
    measured = np.array([[d.u, d.v] for d in detections], dtype=np.float64).reshape(-1, 2)
    offsets = measured - cam.project(gt.positions)
    found = np.isfinite(offsets).all(axis=1)
    bias = offsets[found].mean(axis=0) if found.any() else np.full(2, math.nan)
    distances = np.linalg.norm(offsets, axis=1)
    return CameraMetrics(
        name=cam.name,
        detection_rate=float(np.mean([d.found for d in detections])),
        detection_error_rms_px=_rms(distances),
        detection_error_max_px=_max(distances),
        detection_bias_px=(float(bias[0]), float(bias[1])),
        reprojection_rms_px=_rms(reprojection),
    )


def evaluate(
    config: Config,
    gt: GroundTruth,
    cameras: Sequence[Camera],
    detections: Sequence[Sequence[Detection]],
    triangulation: Triangulation,
    fit: BallisticFit,
    camera_ray_error_rad: float,
) -> Summary:
    """Compare the run's measurements and fit with the ground truth and apply SPEC §7.6.

    ``detections`` is [camera][frame], cameras in the order of ``cameras``, one entry per GT
    frame. ``camera_ray_error_rad`` is the largest `pfp.cameras.camera_consistency_error`.

    Raises
    ------
    ValueError
        If the detections or triangulated points do not cover every camera and frame.
    """
    n_frames = len(gt.frame_times)
    if len(detections) != len(cameras) or any(len(d) != n_frames for d in detections):
        raise ValueError(f"expected detections for {len(cameras)} cameras x {n_frames} frames")
    if triangulation.points.shape != (n_frames, 3):
        raise ValueError(f"expected {n_frames} triangulated points")
    errors_mm = np.linalg.norm(triangulation.points - gt.positions, axis=1) * M_TO_MM
    g_true = float(np.linalg.norm(gt.gravity))
    per_camera = tuple(
        _camera_metrics(cam, dets, gt, triangulation.reprojection_errors[:, c])
        for c, (cam, dets) in enumerate(zip(cameras, detections, strict=True))
    )
    outside = sum(
        not sphere_inside_image(cam, p, config.ball.radius) for cam in cameras for p in gt.positions
    )
    position_rms = _rms(errors_mm)
    g_rel = abs(fit.g_est - g_true) / g_true * 100.0
    min_rate = min(m.detection_rate for m in per_camera)
    checks = (
        Check(
            "camera rays match Mitsuba (rad)",
            camera_ray_error_rad,
            "<",
            MAX_CAMERA_RAY_ERROR_RAD,
            camera_ray_error_rad < MAX_CAMERA_RAY_ERROR_RAD,
        ),
        Check("ball outside an image (frames)", float(outside), "==", 0.0, outside == 0),
        Check(
            "detection rate (min over cameras)",
            min_rate,
            ">=",
            MIN_DETECTION_RATE,
            min_rate >= MIN_DETECTION_RATE,
        ),
        Check(
            "3D RMS error (mm)",
            position_rms,
            "<",
            MAX_POSITION_RMS_MM,
            position_rms < MAX_POSITION_RMS_MM,
        ),
        Check("g relative error (%)", g_rel, "<", MAX_G_REL_ERROR_PCT, g_rel < MAX_G_REL_ERROR_PCT),
        Check(
            "angle of a to -z (deg)",
            fit.angle_to_down_deg,
            "<",
            MAX_ANGLE_TO_DOWN_DEG,
            fit.angle_to_down_deg < MAX_ANGLE_TO_DOWN_DEG,
        ),
    )
    return Summary(
        n_frames=n_frames,
        position_error_rms_mm=position_rms,
        position_error_max_mm=_max(errors_mm),
        p0=_vector(fit.p0),
        v0=_vector(fit.v0),
        a=_vector(fit.a),
        g_est=fit.g_est,
        g_true=g_true,
        g_rel_error_pct=g_rel,
        angle_to_down_deg=fit.angle_to_down_deg,
        p0_error_mm=float(np.linalg.norm(fit.p0 - gt.launch_position)) * M_TO_MM,
        v0_error_mm_s=float(np.linalg.norm(fit.v0 - gt.launch_velocity)) * M_TO_MM,
        frames_ball_outside=outside,
        camera_ray_error_rad=camera_ray_error_rad,
        cameras=per_camera,
        checks=checks,
    )


def _finite_or_none(value: Any) -> Any:
    """Return ``value`` with every non-finite float replaced by None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite_or_none(v) for v in value]
    return value


def summary_to_json(summary: Summary) -> str:
    """Return the ``summary.json`` text: every metric, every check and the overall verdict."""
    data = dataclasses.asdict(summary)
    data["passed"] = summary.passed
    return json.dumps(_finite_or_none(data), indent=2, allow_nan=False) + "\n"
