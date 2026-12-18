import math
from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import Camera
from pfp.config import CameraConfig, load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
RESOLUTION = (640, 480)


def make_camera(
    position: tuple[float, float, float] = (1.0, -5.0, 1.6),
    look_at: tuple[float, float, float] = (1.0, 0.0, 1.5),
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    fov_deg: float = 50.0,
    resolution: tuple[int, int] = RESOLUTION,
) -> Camera:
    """Camera built from explicit pose values (defaults: cam_a of the default config)."""
    cfg = CameraConfig(name="cam", position=position, look_at=look_at, up=up, fov_deg=fov_deg)
    return Camera.from_config(cfg, resolution)


def pixel_grid(cam: Camera, n: int = 7) -> np.ndarray:
    """An n x n grid of pixels covering the full image, edges included."""
    us = np.linspace(-0.5, cam.W - 0.5, n)
    vs = np.linspace(-0.5, cam.H - 0.5, n)
    return np.array([(u, v) for u in us for v in vs])


CAMERAS = [
    make_camera(),
    make_camera(position=(6.0, 0.3, 1.6)),
    make_camera(position=(0.0, 0.0, 5.0), look_at=(1.0, 2.0, 0.0), fov_deg=70.0),
    make_camera(position=(-2.0, 1.0, 0.5), look_at=(3.0, -1.0, 2.0), up=(0.2, 0.1, 1.0)),
]
CAMERA_FOVS = [50.0, 50.0, 70.0, 50.0]


@pytest.mark.parametrize("cam", CAMERAS)
def test_rotation_is_proper(cam: Camera) -> None:
    np.testing.assert_allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(cam.R) == pytest.approx(1.0)


def test_axes_follow_opencv_convention() -> None:
    cam = make_camera(position=(0.0, 0.0, 1.0), look_at=(0.0, 1.0, 1.0))  # looking along +y
    right, down, forward = cam.R
    np.testing.assert_allclose(right, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(down, [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(forward, [0.0, 1.0, 0.0], atol=1e-12)


def test_intrinsics_from_horizontal_fov() -> None:
    cam = make_camera(fov_deg=50.0, resolution=(640, 480))
    f = 320.0 / math.tan(math.radians(25.0))
    np.testing.assert_allclose(cam.K, [[f, 0, 319.5], [0, f, 239.5], [0, 0, 1]])


@pytest.mark.parametrize(("cam", "fov_deg"), list(zip(CAMERAS, CAMERA_FOVS, strict=True)))
def test_image_edges_span_the_fov(cam: Camera, fov_deg: float) -> None:
    cy = (cam.H - 1) / 2
    left, right = cam.ray_directions([(-0.5, cy), (cam.W - 0.5, cy)])
    fov = math.degrees(math.atan2(np.linalg.norm(np.cross(left, right)), left @ right))
    assert fov == pytest.approx(fov_deg, abs=1e-9)


@pytest.mark.parametrize("cam", CAMERAS)
def test_look_at_projects_to_principal_point(cam: Camera) -> None:
    look_at = cam.center + cam.R[2] * 3.0
    np.testing.assert_allclose(cam.project(look_at), [[(cam.W - 1) / 2, (cam.H - 1) / 2]])


def test_center_is_configured_position() -> None:
    np.testing.assert_allclose(make_camera().center, [1.0, -5.0, 1.6], atol=1e-12)


@pytest.mark.parametrize("cam", CAMERAS)
def test_points_along_rays_project_to_origin_pixel(cam: Camera) -> None:
    """SPEC §7.1: project of points along a ray returns the originating pixel within 1e-6 px."""
    pixels = pixel_grid(cam)
    rays = cam.ray_directions(pixels)
    for depth in (0.1, 1.0, 5.0, 50.0):
        reprojected = cam.project(cam.center + depth * rays)
        np.testing.assert_allclose(reprojected, pixels, atol=1e-6, rtol=0)


@pytest.mark.parametrize("cam", CAMERAS)
def test_projection_matrix_matches_project(cam: Camera) -> None:
    rng = np.random.default_rng(0)
    points = cam.center + cam.ray_directions(pixel_grid(cam)) * rng.uniform(1, 10, (49, 1))
    homog = np.column_stack([points, np.ones(len(points))]) @ cam.P.T
    np.testing.assert_allclose(homog[:, :2] / homog[:, 2:], cam.project(points), atol=1e-9)


def test_points_behind_camera_give_nan() -> None:
    cam = make_camera()
    behind = cam.center - cam.R[2]
    on_plane = cam.center + cam.R[0]
    uv = cam.project([behind, on_plane, cam.center + cam.R[2]])
    assert np.isnan(uv[:2]).all()
    assert np.isfinite(uv[2]).all()


def test_arrays_are_read_only() -> None:
    cam = make_camera()
    with pytest.raises(ValueError, match="read-only"):
        cam.K[0, 0] = 1.0


def test_direct_construction_freezes_and_checks_shapes() -> None:
    K = np.eye(3)
    cam = Camera(name="c", K=K, R=np.eye(3), t=np.zeros(3), W=4, H=3)
    K[0, 0] = 5.0
    assert cam.K[0, 0] == 1.0
    assert not cam.R.flags.writeable
    with pytest.raises(ValueError, match=r"Camera\.t must have shape \(3,\)"):
        Camera(name="c", K=np.eye(3), R=np.eye(3), t=np.zeros((3, 1)), W=4, H=3)


def test_default_config_cameras_see_the_look_at_point() -> None:
    cfg = load_config(DEFAULT_CONFIG)
    for cam_cfg in cfg.cameras.cameras:
        cam = Camera.from_config(cam_cfg, cfg.cameras.resolution)
        u, v = cam.project(cam_cfg.look_at)[0]
        assert (u, v) == pytest.approx(((cam.W - 1) / 2, (cam.H - 1) / 2))
