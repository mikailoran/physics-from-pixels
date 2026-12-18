import dataclasses
from pathlib import Path

import numpy as np
import pytest

from pfp.cameras import Camera
from pfp.config import Config, load_config
from pfp.render import (
    frame_seed,
    linear_to_srgb8,
    render_frame,
    select_variant,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"


@pytest.fixture(scope="module")
def small_cfg() -> Config:
    """Default config at low resolution (ball radius ~1.7 px) and low spp, for fast renders."""
    cfg = load_config(DEFAULT_CONFIG)
    cameras = dataclasses.replace(cfg.cameras, resolution=(160, 120))
    return dataclasses.replace(cfg, cameras=cameras, render=dataclasses.replace(cfg.render, spp=4))


def test_frame_seed_is_deterministic_distinct_and_32_bit() -> None:
    seeds = {frame_seed(42, c, k) for c in range(2) for k in range(100)}
    assert len(seeds) == 200
    assert all(0 <= s < 2**32 for s in seeds)
    assert frame_seed(42, 1, 7) == frame_seed(42, 1, 7)
    assert frame_seed(42, 1, 7) != frame_seed(43, 1, 7)


def test_srgb_encoding_known_values() -> None:
    rgba = np.array([[[0.0, 0.5, 1.0, 1.0], [0.002, 2.0, -0.1, 1.0]]])
    out = linear_to_srgb8(rgba, (0.0, 0.0, 0.0))
    np.testing.assert_array_equal(out, [[[0, 188, 255], [7, 255, 0]]])
    assert out.dtype == np.uint8


def test_compositing_uses_alpha_as_coverage() -> None:
    background = (0.5, 0.25, 1.0)
    rgba = np.array([[[0.0, 0.0, 0.0, 0.0], [0.2, 0.2, 0.2, 1.0], [0.1, 0.0, 0.0, 0.5]]])
    expected_linear = np.array([[background, [0.2, 0.2, 0.2], [0.35, 0.125, 0.5]]])
    np.testing.assert_array_equal(
        linear_to_srgb8(rgba, background),
        linear_to_srgb8(np.concatenate([expected_linear, np.ones((1, 3, 1))], axis=2), (0, 0, 0)),
    )


@pytest.mark.render
def test_select_variant_skips_unusable_names() -> None:
    assert select_variant(["no_such_variant", "scalar_rgb"]) == "scalar_rgb"
    with pytest.raises(RuntimeError, match="no_such_variant: not built"):
        select_variant(["no_such_variant"])


@pytest.mark.render
def test_render_frame_shows_ball_on_background(small_cfg: Config) -> None:
    select_variant(small_cfg.render.variants)
    center = np.array([1.0, 0.0, 1.5])
    image = render_frame(small_cfg, 0, 0, center)
    assert image.shape == (120, 160, 3) and image.dtype == np.uint8
    sky = linear_to_srgb8(np.zeros((1, 1, 4)), small_cfg.render.background_rgb)[0, 0]
    np.testing.assert_array_equal(image[0, 0], sky)  # top-left corner sees no geometry
    cam = Camera.from_config(small_cfg.cameras.cameras[0], small_cfg.cameras.resolution)
    u, v = np.round(cam.project(center)[0]).astype(int)
    r, g, b = image[v, u].astype(int)
    assert r > g > b  # orange ball at the projected centre


@pytest.mark.render
def test_render_frame_is_reproducible_and_seeded_per_frame(small_cfg: Config) -> None:
    select_variant(small_cfg.render.variants)
    center = np.array([1.0, 0.0, 1.5])
    a = render_frame(small_cfg, 1, 3, center)
    np.testing.assert_array_equal(render_frame(small_cfg, 1, 3, center), a)
    assert not np.array_equal(render_frame(small_cfg, 1, 4, center), a)


@pytest.mark.render
def test_select_variant_falls_back_when_setting_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import mitsuba as mi

    real_set_variant = mi.set_variant

    def fake_set_variant(name: str) -> None:
        """Fail for LLVM variants, as on a machine without libLLVM."""
        if name.startswith("llvm"):
            raise ImportError("libLLVM not found")
        real_set_variant(name)

    monkeypatch.setattr(mi, "set_variant", fake_set_variant)
    assert select_variant(["llvm_ad_rgb", "scalar_rgb"]) == "scalar_rgb"
    with pytest.raises(RuntimeError, match="llvm_ad_rgb: libLLVM not found"):
        select_variant(["llvm_ad_rgb"])
