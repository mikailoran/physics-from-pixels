import dataclasses
from pathlib import Path

import numpy as np
import pytest

from pfp.config import Config, load_config
from pfp.render import frame_seed
from pfp.sensor import add_noise, degrade_all, noise_rng
from pfp.storage import read_png, write_png

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"


@pytest.fixture(scope="module")
def cfg() -> Config:
    """The default experiment config."""
    return load_config(DEFAULT_CONFIG)


def with_sigma(cfg: Config, sigma: float) -> Config:
    """Copy of ``cfg`` with another sensor noise level."""
    return dataclasses.replace(cfg, sensor=dataclasses.replace(cfg.sensor, noise_sigma=sigma))


def make_frames(cfg: Config, root: Path, n_frames: int = 3) -> list[list[Path]]:
    """Write small random frames as [camera][frame] PNGs under ``root``."""
    rng = np.random.default_rng(7)
    paths = []
    for cam in cfg.cameras.cameras:
        cam_paths = []
        for k in range(n_frames):
            path = root / cam.name / f"{k:05d}.png"
            write_png(path, rng.integers(0, 256, (12, 16, 3), dtype=np.uint8))
            cam_paths.append(path)
        paths.append(cam_paths)
    return paths


def test_zero_sigma_returns_an_unchanged_copy() -> None:
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    out = add_noise(image, 0.0, noise_rng(1, 0, 0))
    np.testing.assert_array_equal(out, image)
    assert out is not image


def test_noise_has_requested_spread_and_no_bias() -> None:
    image = np.full((300, 300, 3), 128, np.uint8)
    diff = add_noise(image, 2.0, noise_rng(1, 0, 0)).astype(float) - 128
    assert abs(diff.mean()) < 0.02
    assert diff.std() == pytest.approx(2.0, rel=0.02)


def test_noise_clips_instead_of_wrapping() -> None:
    image = np.zeros((50, 50, 3), np.uint8)
    image[:25] = 255
    out = add_noise(image, 10.0, noise_rng(1, 0, 0))
    assert out[:25].min() > 200 and out[25:].max() < 55
    assert (out[:25] == 255).mean() > 0.4 and (out[25:] == 0).mean() > 0.4


def test_noise_is_seeded_per_frame_and_camera() -> None:
    image = np.full((8, 8, 3), 100, np.uint8)

    def noisy(seed: int, cam: int, frame: int) -> np.ndarray:
        """Noisy copy of ``image`` for one frame."""
        return add_noise(image, 3.0, noise_rng(seed, cam, frame))

    np.testing.assert_array_equal(noisy(42, 1, 5), noisy(42, 1, 5))
    for other in [(43, 1, 5), (42, 0, 5), (42, 1, 6)]:
        assert not np.array_equal(noisy(*other), noisy(42, 1, 5))


def test_noise_stream_differs_from_render_seed() -> None:
    render_state = np.random.SeedSequence([42, 1, 5]).generate_state(1, np.uint32)[0]
    assert frame_seed(42, 1, 5) == render_state
    noise_state = noise_rng(42, 1, 5).bit_generator.seed_seq.generate_state(1, np.uint32)[0]
    assert noise_state != render_state


def test_negative_sigma_rejected() -> None:
    with pytest.raises(ValueError, match="sigma must be >= 0"):
        add_noise(np.zeros((2, 2, 3), np.uint8), -1.0, noise_rng(1, 0, 0))


def test_degrade_all_writes_noisy_frames_per_camera(cfg: Config, tmp_path: Path) -> None:
    frames = make_frames(cfg, tmp_path / "frames")
    out = degrade_all(cfg, frames, tmp_path / "degraded")
    for cam_index, cam in enumerate(cfg.cameras.cameras):
        assert out[cam_index] == tuple(tmp_path / "degraded" / cam.name / p.name for p in frames[0])
        for k, path in enumerate(out[cam_index]):
            expected = add_noise(
                read_png(frames[cam_index][k]),
                cfg.sensor.noise_sigma,
                noise_rng(cfg.seed, cam_index, k),
            )
            np.testing.assert_array_equal(read_png(path), expected)


def test_degrade_all_with_zero_sigma_copies_frames(cfg: Config, tmp_path: Path) -> None:
    frames = make_frames(cfg, tmp_path / "frames")
    out = degrade_all(with_sigma(cfg, 0.0), frames, tmp_path / "degraded")
    for src, dst in zip(
        [p for cam in frames for p in cam], [p for cam in out for p in cam], strict=True
    ):
        assert dst.read_bytes() == src.read_bytes()


def test_degrade_all_keeps_only_this_runs_frames(cfg: Config, tmp_path: Path) -> None:
    degraded = tmp_path / "degraded"
    degrade_all(cfg, make_frames(cfg, tmp_path / "long", n_frames=4), degraded)
    (degraded / "old_camera").mkdir()
    out = degrade_all(cfg, make_frames(cfg, tmp_path / "short", n_frames=2), degraded)
    found = sorted(p.relative_to(degraded) for p in degraded.rglob("*") if p.is_file())
    assert found == sorted(p.relative_to(degraded) for cam in out for p in cam)
    assert not (degraded / "old_camera").exists()


def test_degrade_all_needs_frames_for_every_camera(cfg: Config, tmp_path: Path) -> None:
    frames = make_frames(cfg, tmp_path / "frames")
    with pytest.raises(ValueError, match="expected frames for 2 cameras, got 1"):
        degrade_all(cfg, frames[:1], tmp_path / "degraded")


def test_degrade_all_refuses_to_delete_its_sources(cfg: Config, tmp_path: Path) -> None:
    frames = make_frames(cfg, tmp_path / "frames")
    for target in [tmp_path / "frames", tmp_path]:
        with pytest.raises(ValueError, match="would delete source frames"):
            degrade_all(cfg, frames, target)
    assert all(p.is_file() for cam in frames for p in cam)


def test_degrade_all_checks_frames_even_without_noise(cfg: Config, tmp_path: Path) -> None:
    frames = make_frames(cfg, tmp_path / "frames")
    frames[1][2].write_bytes(b"truncated")
    with pytest.raises(ValueError, match="cannot read PNG"):
        degrade_all(with_sigma(cfg, 0.0), frames, tmp_path / "degraded")
