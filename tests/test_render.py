import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from pfp import render
from pfp.cameras import Camera
from pfp.config import Config, load_config
from pfp.render import (
    FRAME_KEYS_FILE,
    RENDER_CACHE_VERSION,
    frame_cache_key,
    frame_seed,
    linear_to_srgb8,
    render_all,
    render_frame,
    render_linear,
    scene_dict,
    select_variant,
)
from pfp.sim import simulate
from pfp.storage import content_key, read_png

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


POSITIONS = np.array([[1.0, 0.0, 1.5], [1.1, 0.0, 1.6], [1.2, 0.0, 1.6]])


@pytest.fixture(scope="module")
def tiny_cfg(small_cfg: Config) -> Config:
    """Default config at 32x24 px and 1 spp: enough to exercise the frame cache."""
    cameras = dataclasses.replace(small_cfg.cameras, resolution=(32, 24))
    render_cfg = dataclasses.replace(small_cfg.render, spp=1)
    return dataclasses.replace(small_cfg, cameras=cameras, render=render_cfg)


def with_camera(cfg: Config, index: int, **changes: object) -> Config:
    """Copy of ``cfg`` with some fields of camera ``index`` replaced."""
    cams = list(cfg.cameras.cameras)
    cams[index] = dataclasses.replace(cams[index], **changes)
    return dataclasses.replace(cfg, cameras=dataclasses.replace(cfg.cameras, cameras=tuple(cams)))


def mtimes(paths: tuple[tuple[Path, ...], ...]) -> list[int]:
    """Modification times (ns) of every frame file."""
    return [p.stat().st_mtime_ns for cam in paths for p in cam]


def key_for(cfg: Config, cam_index: int = 0, frame_index: int = 0) -> str:
    """Cache key of one frame of ``cfg`` at the first test position."""
    seed = frame_seed(cfg.seed, cam_index, frame_index)
    scene = scene_dict(cfg, cam_index, POSITIONS[frame_index], seed)
    return frame_cache_key(scene, cfg.render.background_rgb)


def test_frame_key_treats_int_and_float_alike(tiny_cfg: Config) -> None:
    select_variant(["scalar_rgb"])
    whole = with_camera(tiny_cfg, 0, fov_deg=50)
    assert key_for(whole) == key_for(with_camera(tiny_cfg, 0, fov_deg=50.0))
    assert key_for(whole) != key_for(with_camera(tiny_cfg, 0, fov_deg=50.5))


def test_frame_key_covers_constants_and_background(
    tiny_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_variant(["scalar_rgb"])
    base = key_for(tiny_cfg)
    assert key_for(tiny_cfg, frame_index=1) != base
    assert key_for(tiny_cfg, cam_index=1) != base
    grey = dataclasses.replace(tiny_cfg.render, background_rgb=(0.4, 0.4, 0.4))
    assert key_for(dataclasses.replace(tiny_cfg, render=grey)) != base
    monkeypatch.setattr(render, "RENDER_CACHE_VERSION", render.RENDER_CACHE_VERSION + 1)
    assert key_for(tiny_cfg) != base
    monkeypatch.undo()
    monkeypatch.setattr(render, "GROUND_ALBEDO", 0.25)
    assert key_for(tiny_cfg) != base


def test_frame_key_rejects_unknown_scene_values() -> None:
    with pytest.raises(TypeError, match="object"):
        frame_cache_key({"thing": object()}, (0.5, 0.5, 0.5))


def test_frame_key_depends_on_variant(tiny_cfg: Config) -> None:
    import mitsuba as mi

    if "llvm_ad_rgb" not in mi.variants():
        pytest.skip("llvm_ad_rgb not built")
    select_variant(["scalar_rgb"])
    scalar = key_for(tiny_cfg)
    try:
        select_variant(["llvm_ad_rgb"])
    except RuntimeError:
        pytest.skip("llvm_ad_rgb unusable here")
    assert key_for(tiny_cfg) != scalar


@pytest.mark.render
def test_render_all_writes_frames_then_reuses_them(tiny_cfg: Config, tmp_path: Path) -> None:
    select_variant(tiny_cfg.render.variants)
    first = render_all(tiny_cfg, POSITIONS, tmp_path)
    assert (first.rendered, first.reused) == (6, 0)
    names = [c.name for c in tiny_cfg.cameras.cameras]
    assert first.frame_paths == tuple(
        tuple(tmp_path / n / f"{k:05d}.png" for k in range(3)) for n in names
    )
    assert read_png(first.frame_paths[1][2]).shape == (24, 32, 3)
    keys = json.loads((tmp_path / names[0] / FRAME_KEYS_FILE).read_text())
    assert sorted(keys) == ["00000.png", "00001.png", "00002.png"]

    before = mtimes(first.frame_paths)
    again = render_all(tiny_cfg, POSITIONS, tmp_path)
    assert (again.rendered, again.reused) == (0, 6)
    assert again.frame_paths == first.frame_paths
    assert mtimes(first.frame_paths) == before


@pytest.mark.render
def test_render_all_rerenders_only_what_changed(tiny_cfg: Config, tmp_path: Path) -> None:
    select_variant(tiny_cfg.render.variants)
    render_all(tiny_cfg, POSITIONS, tmp_path)
    moved_cam = with_camera(tiny_cfg, 1, fov_deg=tiny_cfg.cameras.cameras[1].fov_deg + 1.0)
    assert render_all(moved_cam, POSITIONS, tmp_path).rendered == 3
    assert render_all(tiny_cfg, POSITIONS, tmp_path).rendered == 3

    moved_ball = POSITIONS.copy()
    moved_ball[1, 2] += 0.01
    assert render_all(tiny_cfg, moved_ball, tmp_path).rendered == 2
    assert render_all(tiny_cfg, moved_ball, tmp_path, force=True).rendered == 6


@pytest.mark.render
def test_render_all_recovers_missing_frames_and_bad_keys(tiny_cfg: Config, tmp_path: Path) -> None:
    select_variant(tiny_cfg.render.variants)
    first = render_all(tiny_cfg, POSITIONS, tmp_path)
    first.frame_paths[0][1].unlink()
    assert render_all(tiny_cfg, POSITIONS, tmp_path).rendered == 1
    keys_file = first.frame_paths[1][0].parent / FRAME_KEYS_FILE
    for garbage in ["{not json", "[1, 2]", '{"00000.png": 5}']:
        keys_file.write_text(garbage)
        assert render_all(tiny_cfg, POSITIONS, tmp_path).rendered == 3


@pytest.mark.render
def test_render_all_removes_frames_beyond_the_run(tiny_cfg: Config, tmp_path: Path) -> None:
    select_variant(tiny_cfg.render.variants)
    first = render_all(tiny_cfg, POSITIONS, tmp_path)
    cam_dir = first.frame_paths[0][0].parent
    (cam_dir / "notes.png").write_bytes(b"kept: not a frame name")
    shorter = render_all(tiny_cfg, POSITIONS[:2], tmp_path)
    assert (shorter.rendered, shorter.reused) == (0, 4)
    for cam in first.frame_paths:
        assert not cam[2].exists() and cam[1].exists()
        assert "00002.png" not in json.loads((cam[0].parent / FRAME_KEYS_FILE).read_text())
    assert (cam_dir / "notes.png").exists()


def test_render_all_rejects_bad_positions(tiny_cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
        render_all(tiny_cfg, np.zeros((3, 2)), tmp_path)


def test_render_all_rejects_non_finite_positions(tiny_cfg: Config, tmp_path: Path) -> None:
    bad = POSITIONS.copy()
    bad[2, 0] = np.nan
    with pytest.raises(ValueError, match=r"frames \[2\] are not"):
        render_all(tiny_cfg, bad, tmp_path)


def test_render_cache_version_tracks_the_encoder() -> None:
    # Changing linear_to_srgb8 changes this digest: bump RENDER_CACHE_VERSION, then update both.
    rgb = np.linspace(-0.1, 1.2, 64 * 3).reshape(1, 64, 3)
    alpha = np.linspace(0.0, 1.0, 64).reshape(1, 64, 1)
    image = linear_to_srgb8(np.concatenate([rgb * alpha, alpha], axis=2), (0.5, 0.25, 0.75))
    assert (RENDER_CACHE_VERSION, content_key(image.tolist())) == (
        1,
        "1aed15e74c40d9002c5bf82972cb578fd6826702b8d56316874a915dd40cf616",
    )


@pytest.mark.render
def test_interrupted_rerender_never_keeps_an_old_key(
    tiny_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    select_variant(tiny_cfg.render.variants)
    first = render_all(tiny_cfg, POSITIONS, tmp_path)
    original = first.frame_paths[0][0].read_bytes()
    real_write_png = render.write_png

    def write_then_interrupt(path: Path, image: np.ndarray) -> None:
        """Write the frame, then stop as if the user pressed Ctrl-C."""
        real_write_png(path, image)
        raise KeyboardInterrupt

    monkeypatch.setattr(render, "write_png", write_then_interrupt)
    other = dataclasses.replace(tiny_cfg.render, background_rgb=(0.2, 0.6, 0.2))
    with pytest.raises(KeyboardInterrupt):
        render_all(dataclasses.replace(tiny_cfg, render=other), POSITIONS, tmp_path)
    monkeypatch.undo()
    assert first.frame_paths[0][0].read_bytes() != original
    assert render_all(tiny_cfg, POSITIONS, tmp_path).rendered == 1
    assert first.frame_paths[0][0].read_bytes() == original


@pytest.mark.render
def test_render_all_removes_folders_of_dropped_cameras(tiny_cfg: Config, tmp_path: Path) -> None:
    select_variant(tiny_cfg.render.variants)
    first = render_all(tiny_cfg, POSITIONS, tmp_path)
    (tmp_path / "notes").mkdir()
    renamed = with_camera(tiny_cfg, 1, name="side")
    assert render_all(renamed, POSITIONS, tmp_path).rendered == 3
    assert not first.frame_paths[1][0].parent.exists()
    assert (tmp_path / "side" / "00002.png").is_file()
    assert (tmp_path / "notes").is_dir() and first.frame_paths[0][0].is_file()


@pytest.mark.render
@pytest.mark.parametrize("cam_index", [0, 1])
@pytest.mark.parametrize("where", ["apex", "last"])
def test_default_lighting_neither_clips_nor_blackens_the_ball(cam_index: int, where: str) -> None:
    cfg = load_config(DEFAULT_CONFIG)
    select_variant(cfg.render.variants)
    positions = simulate(cfg).positions
    frame = int(np.argmax(positions[:, 2])) if where == "apex" else len(positions) - 1
    center = positions[frame]
    seed = frame_seed(cfg.seed, cam_index, frame)
    rgba = render_linear(scene_dict(cfg, cam_index, center, seed), seed)
    cam = Camera.from_config(cfg.cameras.cameras[cam_index], cfg.cameras.resolution)
    v, u = np.indices(rgba.shape[:2])
    radius_px = cam.K[0, 0] * cfg.ball.radius / np.linalg.norm(center - cam.center)
    inside = np.hypot(u - cam.project(center)[0, 0], v - cam.project(center)[0, 1]) < radius_px - 1
    ball = rgba[inside, :3]
    assert inside.sum() > 50
    # Percentiles, so single Monte Carlo outliers do not count.
    assert np.percentile(ball.max(axis=1), 95) < 1.0  # lit side does not saturate
    assert np.percentile(ball[:, 0], 5) > 0.1  # unlit side still clearly orange
