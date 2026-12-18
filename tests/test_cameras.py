import math
from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import (
    Camera,
    camera_consistency_error,
    mitsuba_ray_directions,
    pixel_to_film,
    to_mitsuba_sensor_dict,
)
from pfp.config import CameraConfig, load_config

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
RESOLUTION = (640, 480)


def make_config(
    position: tuple[float, float, float] = (1.0, -5.0, 1.6),
    look_at: tuple[float, float, float] = (1.0, 0.0, 1.5),
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    fov_deg: float = 50.0,
) -> CameraConfig:
    """Camera config from explicit pose values (defaults: cam_a of the default config)."""
    return CameraConfig(name="cam", position=position, look_at=look_at, up=up, fov_deg=fov_deg)


def make_camera(resolution: tuple[int, int] = RESOLUTION, **pose: object) -> Camera:
    """Camera built from `make_config` pose values."""
    return Camera.from_config(make_config(**pose), resolution)  # type: ignore[arg-type]


def pixel_grid(cam: Camera, n: int = 7) -> np.ndarray:
    """An n x n grid of pixels covering the full image, edges included."""
    us = np.linspace(-0.5, cam.W - 0.5, n)
    vs = np.linspace(-0.5, cam.H - 0.5, n)
    return np.array([(u, v) for u in us for v in vs])


CAMERA_CONFIGS = [
    make_config(),
    make_config(position=(6.0, 0.3, 1.6)),
    make_config(position=(0.0, 0.0, 5.0), look_at=(1.0, 2.0, 0.0), fov_deg=70.0),
    make_config(position=(-2.0, 1.0, 0.5), look_at=(3.0, -1.0, 2.0), up=(0.2, 0.1, 1.0)),
    make_config(position=(1.0, 1.0, 4.0), look_at=(1.0, 1.0, 0.0), up=(0.0, 1.0, 0.0)),
]
CAMERAS = [Camera.from_config(c, RESOLUTION) for c in CAMERA_CONFIGS]
CAMERA_FOVS = [c.fov_deg for c in CAMERA_CONFIGS]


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


def test_pixel_to_film_maps_centres_and_edges() -> None:
    film = pixel_to_film([(0, 0), (-0.5, -0.5), (639.5, 479.5), (319.5, 239.5)], (640, 480))
    np.testing.assert_allclose(film, [(0.5 / 640, 0.5 / 480), (0, 0), (1, 1), (0.5, 0.5)])


def use_variant(variant: str) -> None:
    """Switch Mitsuba to ``variant``; only LLVM variants may be skipped when unavailable."""
    import mitsuba as mi

    if not variant.startswith("llvm"):
        mi.set_variant(variant)
        return
    try:
        mi.set_variant(variant)
    except Exception as exc:  # the LLVM shared library may be missing on this machine
        pytest.skip(f"Mitsuba variant {variant} unavailable: {exc}")


VARIANTS = ["scalar_rgb", "llvm_ad_rgb"]
RESOLUTIONS = [(640, 480), (321, 179)]


@pytest.mark.render
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("resolution", RESOLUTIONS)
@pytest.mark.parametrize("cfg", CAMERA_CONFIGS + list(load_config(DEFAULT_CONFIG).cameras.cameras))
def test_mitsuba_rays_match_camera_model(
    variant: str, resolution: tuple[int, int], cfg: CameraConfig
) -> None:
    """SPEC §7.1: Mitsuba's ray through each pixel matches ours within 1e-5 rad."""
    use_variant(variant)
    assert camera_consistency_error(cfg, resolution) < 1e-5


@pytest.mark.render
@pytest.mark.parametrize("variant", VARIANTS)
def test_consistency_check_detects_half_pixel_and_flip_errors(variant: str) -> None:
    use_variant(variant)
    cfg, resolution = CAMERA_CONFIGS[0], (640, 480)
    cam = Camera.from_config(cfg, resolution)
    pixels = np.array([(100.0, 50.0), (500.0, 400.0)])
    ours = cam.ray_directions(pixels)
    shifted = mitsuba_ray_directions(cfg, resolution, pixels + 0.5)
    flipped = mitsuba_ray_directions(cfg, resolution, [(100.0, 429.0), (500.0, 79.0)])
    for theirs in (shifted, flipped):
        angles = np.arccos(np.clip(np.sum(ours * theirs, axis=1), -1, 1))
        assert angles.min() > 1e-4


@pytest.mark.render
@pytest.mark.parametrize("seed", [-1, 2**32])
def test_sensor_dict_rejects_out_of_range_seed(seed: int) -> None:
    use_variant("scalar_rgb")
    with pytest.raises(ValueError, match="seed must be in"):
        to_mitsuba_sensor_dict(CAMERA_CONFIGS[0], (8, 6), seed=seed)


@pytest.mark.render
def test_sensor_dict_uses_config_values() -> None:
    use_variant("scalar_rgb")
    d = to_mitsuba_sensor_dict(CAMERA_CONFIGS[2], (320, 200), spp=8, seed=7)
    assert (d["type"], d["fov"], d["fov_axis"]) == ("perspective", 70.0, "x")
    assert (d["film"]["width"], d["film"]["height"]) == (320, 200)
    assert (d["sampler"]["sample_count"], d["sampler"]["seed"]) == (8, 7)
