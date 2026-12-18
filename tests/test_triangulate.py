from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import Camera
from pfp.config import CameraConfig, load_config
from pfp.triangulate import triangulate, triangulate_dlt

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"


@pytest.fixture(scope="module")
def cameras() -> list[Camera]:
    """The default config's two cameras."""
    cfg = load_config(DEFAULT_CONFIG)
    return [Camera.from_config(c, cfg.cameras.resolution) for c in cfg.cameras.cameras]


def random_points(n: int, seed: int = 0) -> np.ndarray:
    """``n`` world points (m) spread over the volume the default toss flies through."""
    rng = np.random.default_rng(seed)
    return rng.uniform([0.0, -0.5, 0.5], [2.0, 0.5, 2.5], (n, 3))


def project_all(cameras: list[Camera], points: np.ndarray) -> np.ndarray:
    """Exact (V, N, 2) pixels of ``points`` in every camera."""
    return np.stack([cam.project(points) for cam in cameras])


@pytest.mark.parametrize("refine", [False, True])
def test_exact_projections_triangulate_back(cameras: list[Camera], refine: bool) -> None:
    # SPEC 7.2: exact synthetic projections give the points back within 1e-6 m.
    points = random_points(200)
    result = triangulate(cameras, project_all(cameras, points), refine=refine)
    assert np.abs(result.points - points).max() < 1e-6
    assert result.reprojection_errors.shape == (200, 2)
    assert result.reprojection_errors.max() < 1e-6


def test_refinement_lowers_reprojection_error_under_noise(cameras: list[Camera]) -> None:
    points = random_points(100, seed=1)
    rng = np.random.default_rng(2)
    pixels = project_all(cameras, points) + rng.normal(0.0, 0.3, (2, 100, 2))
    linear = triangulate(cameras, pixels, refine=False)
    refined = triangulate(cameras, pixels, refine=True)
    assert (refined.reprojection_errors**2).sum() <= (linear.reprojection_errors**2).sum()
    assert np.sqrt(((refined.points - points) ** 2).sum(axis=1).mean()) < 0.005


def test_point_seen_in_one_view_is_nan(cameras: list[Camera]) -> None:
    points = random_points(3)
    pixels = project_all(cameras, points)
    pixels[1, 1] = np.nan
    result = triangulate(cameras, pixels)
    assert np.isnan(result.points[1]).all()
    assert np.isnan(result.reprojection_errors[1]).all()
    assert np.isfinite(result.points[[0, 2]]).all()


def test_three_views_and_missing_third(cameras: list[Camera]) -> None:
    top = CameraConfig(
        name="top", position=(1.0, 0.0, 8.0), look_at=(1.0, 0.0, 1.5), up=(0, 1, 0), fov_deg=50
    )
    views = [*cameras, Camera.from_config(top, (640, 480))]
    points = random_points(20, seed=3)
    pixels = project_all(views, points)
    pixels[2, :5] = np.nan
    result = triangulate(views, pixels)
    assert np.abs(result.points - points).max() < 1e-6
    assert np.isnan(result.reprojection_errors[:5, 2]).all()
    assert np.isfinite(result.reprojection_errors[5:]).all()


def test_dlt_is_well_conditioned_far_from_the_origin(cameras: list[Camera]) -> None:
    point = np.array([1.2, 0.1, 1.4])
    pixels = project_all(cameras, point[None])[:, 0]
    np.testing.assert_allclose(triangulate_dlt(cameras, pixels), point, atol=1e-9)


def test_rejects_wrong_pixel_shape(cameras: list[Camera]) -> None:
    with pytest.raises(ValueError, match=r"pixels must be \(2, N, 2\)"):
        triangulate(cameras, np.zeros((3, 4, 2)))
