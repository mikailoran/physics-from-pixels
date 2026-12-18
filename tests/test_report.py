"""Tests for the report: summary file, trajectory figure and detection overlays."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import Camera
from pfp.config import Config, load_config
from pfp.detect import MISSING, Detection
from pfp.evaluate import evaluate
from pfp.identify import BallisticFit, fit_ballistic
from pfp.report import (
    OVERLAY_SIZE_PX,
    crop_start,
    overlay_name,
    plot_overlay,
    plot_overlays,
    plot_trajectory,
    sample_frames,
    write_summary,
)
from pfp.sim import GroundTruth, simulate
from pfp.storage import write_png
from pfp.triangulate import Triangulation, triangulate

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GREY = 128
IMAGE_SHAPE = (48, 64, 3)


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


@pytest.fixture(scope="module")
def detections(gt: GroundTruth, cameras: list[Camera]) -> list[list[Detection]]:
    """Exact detections: the projected GT centre in every frame and camera."""
    return [[Detection(True, u, v, 50) for u, v in cam.project(gt.positions)] for cam in cameras]


@pytest.fixture(scope="module")
def tri(cameras: list[Camera], detections: list[list[Detection]]) -> Triangulation:
    """Triangulation of the exact detections."""
    pixels = np.array([[[d.u, d.v] for d in dets] for dets in detections])
    return triangulate(cameras, pixels)


@pytest.fixture(scope="module")
def fit(gt: GroundTruth, tri: Triangulation) -> BallisticFit:
    """Ballistic fit of the exact triangulation."""
    return fit_ballistic(gt.frame_times, tri.points)


def assert_png(path: Path) -> tuple[int, int]:
    """Assert ``path`` is a non-empty PNG and return its (width, height) in pixels."""
    data = path.read_bytes()
    assert data[:8] == PNG_SIGNATURE
    width, height = struct.unpack(">II", data[16:24])
    assert width > 0 and height > 0
    return width, height


def grey_image() -> np.ndarray:
    """A small uniform grey 8-bit RGB image."""
    return np.full(IMAGE_SHAPE, GREY, dtype=np.uint8)


@pytest.mark.parametrize(
    ("n_frames", "count", "expected"),
    [
        (52, 3, [0, 26, 51]),
        (3, 3, [0, 1, 2]),
        (2, 3, [0, 1]),
        (1, 3, [0]),
        (0, 3, []),
        (10, 1, [0]),
        (11, 5, [0, 2, 5, 8, 10]),
    ],
)
def test_sample_frames_spread_from_first_to_last(
    n_frames: int, count: int, expected: list[int]
) -> None:
    assert sample_frames(n_frames, count) == expected


def test_trajectory_figure_is_written_alone(
    tmp_path: Path, gt: GroundTruth, tri: Triangulation, fit: BallisticFit
) -> None:
    path = tmp_path / "trajectory.png"
    plot_trajectory(gt, tri, fit, path)
    width, height = assert_png(path)
    assert width > height
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("lost", [slice(3, 10), slice(None)])
def test_trajectory_tolerates_untriangulated_frames(
    tmp_path: Path, gt: GroundTruth, tri: Triangulation, fit: BallisticFit, lost: slice
) -> None:
    points = tri.points.copy()
    points[lost] = np.nan
    gaps = Triangulation(points, tri.reprojection_errors)
    path = tmp_path / "trajectory.png"
    plot_trajectory(gt, gaps, fit, path)
    assert_png(path)


@pytest.mark.parametrize(
    "detection", [Detection(True, 30.2, 20.7, 40), MISSING], ids=["found", "missing"]
)
def test_overlay_is_written_with_or_without_detection(tmp_path: Path, detection: Detection) -> None:
    path = tmp_path / "overlay.png"
    plot_overlay(grey_image(), (30.0, 20.5), detection, "cam_a, frame 0", path)
    assert_png(path)


@pytest.mark.parametrize(
    ("centre", "extent", "expected"),
    [
        (32.0, 64, 32 - OVERLAY_SIZE_PX // 2),
        (32.4, 64, 32 - OVERLAY_SIZE_PX // 2),
        (0.0, 64, 0),
        (-50.0, 64, 0),
        (63.0, 64, 64 - OVERLAY_SIZE_PX),
        (1e12, 64, 64 - OVERLAY_SIZE_PX),
        (10.0, OVERLAY_SIZE_PX - 5, 0),
    ],
)
def test_crop_is_centred_and_kept_inside_the_image(
    centre: float, extent: int, expected: int
) -> None:
    assert crop_start(centre, extent) == expected


@pytest.mark.parametrize("centre", [np.nan, np.inf, -np.inf])
def test_crop_without_a_finite_centre_is_centred_on_the_image(centre: float) -> None:
    assert crop_start(centre, 101) + OVERLAY_SIZE_PX // 2 == 50


@pytest.mark.parametrize(
    ("gt_uv", "detection"),
    [
        ((0.0, 0.0), MISSING),
        ((-50.0, 1000.0), Detection(True, 30.0, 20.0, 40)),
        ((np.nan, np.nan), Detection(True, 30.0, 20.0, 40)),
        ((np.nan, np.nan), MISSING),
    ],
    ids=["corner", "outside", "behind-camera", "behind-camera-missing"],
)
def test_overlay_is_written_at_and_beyond_the_border(
    tmp_path: Path, gt_uv: tuple[float, float], detection: Detection
) -> None:
    path = tmp_path / "overlay.png"
    plot_overlay(grey_image(), gt_uv, detection, "edge", path)
    assert_png(path)


def test_overlays_read_only_the_sampled_frames(tmp_path: Path) -> None:
    n_frames = 5
    frames = [tmp_path / f"{k:05d}.png" for k in range(n_frames)]
    sampled = [0, 4]
    for k in sampled:
        write_png(frames[k], grey_image())
    gt_uv = np.full((n_frames, 2), 20.0)
    dets = [Detection(True, 20.0, 20.0, 40)] * n_frames
    out = tmp_path / "out"
    out.mkdir()
    paths = plot_overlays(frames, gt_uv, dets, "cam_a", sampled, out)
    assert paths == [out / overlay_name("cam_a", k) for k in sampled]
    for path in paths:
        assert_png(path)


def test_overlay_name_is_zero_padded() -> None:
    assert overlay_name("cam_b", 7) == "overlay_cam_b_00007.png"


def test_summary_file_holds_the_verdict(
    tmp_path: Path,
    cfg: Config,
    gt: GroundTruth,
    cameras: list[Camera],
    detections: list[list[Detection]],
    tri: Triangulation,
    fit: BallisticFit,
) -> None:
    summary = evaluate(cfg, gt, cameras, detections, tri, fit, 1e-7)
    path = tmp_path / "summary.json"
    write_summary(summary, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["passed"] is True and data["n_frames"] == len(gt.frame_times)
