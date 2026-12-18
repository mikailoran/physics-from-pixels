import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import Camera
from pfp.config import Config, apply_quick, load_config
from pfp.detect import MISSING, ball_chromaticity, detect_ball, membership
from pfp.render import linear_to_srgb8, render_frame, select_variant
from pfp.sensor import add_noise, noise_rng
from pfp.sim import simulate

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"
SHAPE = (48, 64)
SUPERSAMPLING = 8


@pytest.fixture(scope="module")
def cfg() -> Config:
    """The default experiment config."""
    return load_config(DEFAULT_CONFIG)


def disc_image(
    cfg: Config,
    discs: list[tuple[float, float, float]],
    *,
    shading: float = 0.0,
    sigma: float = 0.0,
) -> np.ndarray:
    """8-bit frame of ball-coloured discs (u, v, radius px) on the grey background.

    Coverage is supersampled; ``shading`` darkens the ball linearly from right to left across
    each disc (0: flat, 0.8: the left edge gets 20% of the light), as a side light would.
    """
    h, w = SHAPE
    offsets = (np.arange(SUPERSAMPLING) + 0.5) / SUPERSAMPLING - 0.5
    rows = np.arange(h)[:, None, None, None] + offsets[None, None, :, None]
    cols = np.arange(w)[None, :, None, None] + offsets[None, None, None, :]
    rgba = np.zeros((h, w, 4))
    for u, v, r in discs:
        inside = (cols - u) ** 2 + (rows - v) ** 2 <= r**2
        light = 1.0 - shading * (u + r - cols) / (2 * r)
        cover = inside.mean(axis=(2, 3))
        lit = (inside * light).mean(axis=(2, 3))
        rgba[..., :3] += lit[..., None] * np.array(cfg.ball.color_rgb)
        rgba[..., 3] += cover
    image = linear_to_srgb8(rgba, cfg.render.background_rgb)
    return add_noise(image, sigma, noise_rng(1, 0, 0))


def test_membership_separates_ball_from_grey_and_ignores_shading(cfg: Config) -> None:
    chroma = ball_chromaticity(cfg.ball.color_rgb)
    ball = [
        linear_to_srgb8(np.array([[[*(s * np.array(cfg.ball.color_rgb)), 1.0]]]), (0, 0, 0))
        for s in (1.0, 0.5, 0.2)
    ]
    scores = [membership(b, chroma)[0, 0] for b in ball]
    assert scores == pytest.approx([1.0, 1.0, 1.0], abs=0.05)
    greys = np.array([[[188, 188, 188], [90, 90, 90], [255, 255, 255]]], np.uint8)
    np.testing.assert_array_equal(membership(greys, chroma), 0.0)
    dark = np.array([[[30, 15, 2]]], np.uint8)  # orange, but too dark to trust
    assert membership(dark, chroma)[0, 0] == 0.0


def test_membership_grows_with_coverage(cfg: Config) -> None:
    chroma = ball_chromaticity(cfg.ball.color_rgb)
    cover = np.linspace(0.0, 1.0, 11)
    rgba = np.zeros((1, 11, 4))
    rgba[0, :, :3] = cover[:, None] * np.array(cfg.ball.color_rgb) * 0.6
    rgba[0, :, 3] = cover
    scores = membership(linear_to_srgb8(rgba, cfg.render.background_rgb), chroma)[0]
    assert scores[0] == 0.0 and scores[-1] == pytest.approx(1.0, abs=0.05)
    assert np.all(np.diff(scores) > 0)


@pytest.mark.parametrize("color", [(0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (0.52, 0.5, 0.49)])
def test_grey_black_or_near_grey_ball_colour_rejected(color: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="too close to grey"):
        ball_chromaticity(color)


def test_background_like_the_ball_rejected(cfg: Config) -> None:
    warm = dataclasses.replace(cfg.render, background_rgb=(0.6, 0.35, 0.1))
    with pytest.raises(ValueError, match=r"background colour .* too close to the ball"):
        detect_ball(disc_image(cfg, []), dataclasses.replace(cfg, render=warm))


# Edge pixels on the lit side look more ball-like than their coverage, so strong side
# lighting shifts the centroid toward the light: about 0.12 px at shading 0.8.
@pytest.mark.parametrize(("shading", "tolerance"), [(0.0, 0.05), (0.8, 0.15)])
@pytest.mark.parametrize("center", [(30.0, 20.0), (31.37, 22.81), (12.5, 33.25)])
def test_centroid_is_sub_pixel_accurate(
    cfg: Config, center: tuple[float, float], shading: float, tolerance: float
) -> None:
    det = detect_ball(disc_image(cfg, [(*center, 6.5)], shading=shading), cfg)
    assert det.found and det.area_px > 100
    assert math.hypot(det.u - center[0], det.v - center[1]) < tolerance


def test_centroid_robust_to_sensor_noise(cfg: Config) -> None:
    det = detect_ball(disc_image(cfg, [(31.37, 22.81, 3.5)], sigma=2.0), cfg)
    assert math.hypot(det.u - 31.37, det.v - 22.81) < 0.05


def test_largest_component_wins(cfg: Config) -> None:
    det = detect_ball(disc_image(cfg, [(15.0, 15.0, 3.0), (45.0, 30.0, 6.0)]), cfg)
    assert math.hypot(det.u - 45.0, det.v - 30.0) < 0.05


def test_missing_when_no_ball_or_too_small(cfg: Config) -> None:
    assert not detect_ball(disc_image(cfg, []), cfg).found
    tiny = disc_image(cfg, [(20.0, 20.0, 1.0)])
    assert not detect_ball(tiny, cfg).found
    assert detect_ball(
        tiny, dataclasses.replace(cfg, detect=dataclasses.replace(cfg.detect, min_area_px=1))
    ).found
    assert not MISSING.found and math.isnan(MISSING.u) and math.isnan(MISSING.v)


@pytest.mark.render
def test_detection_on_rendered_frames_within_half_pixel(cfg: Config) -> None:
    # SPEC 7.4: low resolution and spp (quick mode), with the configured sensor noise.
    quick = apply_quick(cfg)
    select_variant(quick.render.variants)
    gt = simulate(quick)
    for cam_index, cam_cfg in enumerate(quick.cameras.cameras):
        cam = Camera.from_config(cam_cfg, quick.cameras.resolution)
        for frame in range(0, len(gt.positions), 5):
            image = render_frame(quick, cam_index, frame, gt.positions[frame])
            image = add_noise(
                image, quick.sensor.noise_sigma, noise_rng(quick.seed, cam_index, frame)
            )
            det = detect_ball(image, quick)
            expected = cam.project(gt.positions[frame])[0]
            assert det.found
            assert math.hypot(det.u - expected[0], det.v - expected[1]) < 0.5


@pytest.mark.parametrize(
    ("center", "found"),
    [((3.0, 24.0), False), ((60.5, 24.0), False), ((32.0, 44.0), False), ((32.0, 39.0), True)],
)
def test_ball_at_the_border_is_missing(
    cfg: Config, center: tuple[float, float], found: bool
) -> None:
    det = detect_ball(disc_image(cfg, [(*center, 4.0)]), cfg)
    assert det.found is found
