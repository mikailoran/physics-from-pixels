import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import Camera
from pfp.config import Config, load_config
from pfp.detect import MISSING, Detection
from pfp.evaluate import Summary, evaluate, sphere_inside_image, summary_to_json
from pfp.identify import fit_ballistic
from pfp.sim import GroundTruth, simulate
from pfp.triangulate import triangulate

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
GOOD_RAY_ERROR = 1e-7


@pytest.fixture(scope="module")
def cfg() -> Config:
    """The default experiment config."""
    return load_config(DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def gt(cfg: Config) -> GroundTruth:
    """Ground truth of the default toss."""
    return simulate(cfg)


@pytest.fixture(scope="module")
def cameras(cfg: Config) -> list[Camera]:
    """The default config's cameras."""
    return [Camera.from_config(c, cfg.cameras.resolution) for c in cfg.cameras.cameras]


def run(
    cfg: Config,
    gt: GroundTruth,
    cameras: list[Camera],
    offsets: list[tuple[float, float]] | None = None,
    missing: dict[int, list[int]] | None = None,
    ray_error: float = GOOD_RAY_ERROR,
) -> Summary:
    """Evaluate exact detections, shifted per camera by ``offsets`` and with ``missing`` frames."""
    detections = []
    for c, cam in enumerate(cameras):
        du, dv = offsets[c] if offsets else (0.0, 0.0)
        uv = cam.project(gt.positions)
        lost = set((missing or {}).get(c, []))
        detections.append(
            [
                MISSING if k in lost else Detection(True, u + du, v + dv, 50)
                for k, (u, v) in enumerate(uv)
            ]
        )
    pixels = np.array([[[d.u, d.v] for d in dets] for dets in detections])
    tri = triangulate(cameras, pixels)
    fit = fit_ballistic(gt.frame_times, tri.points)
    return evaluate(cfg, gt, cameras, detections, tri, fit, ray_error)


def test_exact_measurements_pass_every_check(
    cfg: Config, gt: GroundTruth, cameras: list[Camera]
) -> None:
    summary = run(cfg, gt, cameras)
    assert summary.passed and summary.n_frames == 52
    assert summary.position_error_rms_mm < 1e-6 and summary.position_error_max_mm < 1e-6
    assert summary.g_true == pytest.approx(9.81) and summary.g_rel_error_pct < 1e-6
    assert summary.angle_to_down_deg < 1e-6
    assert summary.p0_error_mm < 1e-6 and summary.v0_error_mm_s < 1e-6
    assert summary.frames_ball_outside == 0
    for metrics, cam in zip(summary.cameras, cameras, strict=True):
        assert metrics.name == cam.name and metrics.detection_rate == 1.0
        assert metrics.detection_error_rms_px < 1e-9 and metrics.reprojection_rms_px < 1e-6


def test_detection_offset_shows_as_bias_and_error(
    cfg: Config, gt: GroundTruth, cameras: list[Camera]
) -> None:
    summary = run(cfg, gt, cameras, offsets=[(0.3, 0.0), (0.0, -0.2)])
    first, second = summary.cameras
    assert first.detection_bias_px == pytest.approx((0.3, 0.0), abs=1e-9)
    assert first.detection_error_rms_px == pytest.approx(0.3)
    assert first.detection_error_max_px == pytest.approx(0.3)
    assert second.detection_bias_px == pytest.approx((0.0, -0.2), abs=1e-9)
    assert summary.position_error_rms_mm > 0.5


def test_missing_frames_lower_the_rate_and_fail(
    cfg: Config, gt: GroundTruth, cameras: list[Camera]
) -> None:
    summary = run(cfg, gt, cameras, missing={1: [4, 30]})
    assert summary.cameras[0].detection_rate == 1.0
    assert summary.cameras[1].detection_rate == pytest.approx(50 / 52)
    assert math.isfinite(summary.position_error_rms_mm)
    failed = [c.name for c in summary.checks if not c.passed]
    assert failed == ["detection rate (min over cameras)"] and not summary.passed


def test_camera_ray_error_is_checked(cfg: Config, gt: GroundTruth, cameras: list[Camera]) -> None:
    summary = run(cfg, gt, cameras, ray_error=2e-5)
    assert [c.name for c in summary.checks if not c.passed] == ["camera rays match Mitsuba (rad)"]


def test_ball_outside_an_image_fails(cfg: Config, gt: GroundTruth, cameras: list[Camera]) -> None:
    big = dataclasses.replace(cfg, ball=dataclasses.replace(cfg.ball, radius=3.0))
    summary = run(big, gt, cameras)
    assert summary.frames_ball_outside == 2 * 52
    assert not summary.passed


def test_rejects_detections_of_wrong_length(
    cfg: Config, gt: GroundTruth, cameras: list[Camera]
) -> None:
    summary_inputs = [[MISSING] * 51, [MISSING] * 52]
    pixels = np.full((2, 52, 2), np.nan)
    tri = triangulate(cameras, pixels)
    fit = fit_ballistic(gt.frame_times, gt.positions)
    with pytest.raises(ValueError, match="2 cameras x 52 frames"):
        evaluate(cfg, gt, cameras, summary_inputs, tri, fit, GOOD_RAY_ERROR)


def surface_inside(cam: Camera, center: np.ndarray, radius: float) -> tuple[bool, float]:
    """Brute force: is every sampled surface point inside the picture, and by what margin (px)?"""
    n = 20000
    k = np.arange(n) + 0.5
    polar = np.arccos(1 - 2 * k / n)
    azimuth = np.pi * (1 + 5**0.5) * k
    dirs = np.column_stack(
        [np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)]
    )
    uv = cam.project(center + radius * dirs)
    if np.isnan(uv).any():
        return False, 0.0
    margins = np.concatenate(
        [uv[:, 0] + 0.5, cam.W - 0.5 - uv[:, 0], uv[:, 1] + 0.5, cam.H - 0.5 - uv[:, 1]]
    )
    return bool(margins.min() >= 0), float(abs(margins.min()))


def test_sphere_inside_image_matches_brute_force(cameras: list[Camera]) -> None:
    cam = cameras[0]
    rng = np.random.default_rng(5)
    border_pixels = np.concatenate(
        [
            np.column_stack([rng.uniform(-30, 30, 50), rng.uniform(0, cam.H, 50)]),
            np.column_stack([rng.uniform(cam.W - 30, cam.W + 30, 50), rng.uniform(0, cam.H, 50)]),
            np.column_stack([rng.uniform(0, cam.W, 50), rng.uniform(-30, 30, 50)]),
            np.column_stack([rng.uniform(0, cam.W, 50), rng.uniform(cam.H - 30, cam.H + 30, 50)]),
        ]
    )
    depths = rng.uniform(2.0, 8.0, len(border_pixels))
    centers = cam.center + cam.ray_directions(border_pixels) * depths[:, None]
    checked = 0
    for center in centers:
        inside, margin = surface_inside(cam, center, 0.05)
        if margin < 0.05:  # too close to call with 20000 samples
            continue
        assert sphere_inside_image(cam, center, 0.05) is inside
        checked += 1
    assert checked > 150


def test_sphere_behind_or_around_the_camera_is_outside(cameras: list[Camera]) -> None:
    cam = cameras[0]
    assert not sphere_inside_image(cam, cam.center - 2.0 * cam.R[2], 0.05)
    assert not sphere_inside_image(cam, cam.center + 0.02 * cam.R[2], 0.05)


def test_summary_json_is_strict_and_complete(
    cfg: Config, gt: GroundTruth, cameras: list[Camera]
) -> None:
    summary = dataclasses.replace(run(cfg, gt, cameras), g_rel_error_pct=math.nan)
    data = json.loads(summary_to_json(summary))
    assert data["g_rel_error_pct"] is None
    assert data["passed"] is True
    assert [c["name"] for c in data["cameras"]] == [cam.name for cam in cameras]
    assert {c["name"] for c in data["checks"]} >= {"3D RMS error (mm)", "g relative error (%)"}
    assert data["a"] == pytest.approx([0.0, 0.0, -9.81], abs=1e-9)
    assert data["v0"] == pytest.approx(list(gt.launch_velocity), abs=1e-9)
    assert {c["comparison"] for c in data["checks"]} == {"<", ">=", "=="}


def test_rejects_triangulation_of_wrong_length(
    cfg: Config, gt: GroundTruth, cameras: list[Camera]
) -> None:
    detections = [[MISSING] * 52, [MISSING] * 52]
    tri = triangulate(cameras, np.full((2, 51, 2), np.nan))
    fit = fit_ballistic(gt.frame_times, gt.positions)
    with pytest.raises(ValueError, match="expected 52 triangulated points"):
        evaluate(cfg, gt, cameras, detections, tri, fit, GOOD_RAY_ERROR)
