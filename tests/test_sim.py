import dataclasses
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pfp import sim
from pfp.config import Config, LaunchConfig, SimConfig, load_config
from pfp.sim import (
    MIN_GROUND_CLEARANCE,
    STANDARD_GRAVITY,
    GroundTruth,
    SimulationError,
    build_mjcf,
    frame_times,
    gt_from_dict,
    gt_to_dict,
    load_gt,
    load_or_simulate,
    save_gt,
    sim_cache_key,
    simulate,
)

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "toss_basic.yaml"


@pytest.fixture(scope="module")
def cfg() -> Config:
    """The default experiment config."""
    return load_config(DEFAULT_CONFIG)


def with_sim(cfg: Config, **changes: float) -> Config:
    """Copy of ``cfg`` with some ``sim`` fields replaced."""
    return dataclasses.replace(cfg, sim=dataclasses.replace(cfg.sim, **changes))


def analytic(cfg: Config, t: np.ndarray) -> np.ndarray:
    """Exact free-flight position p0 + v0 t + g t^2 / 2 at times ``t``."""
    p0, v0, g = (np.array(v) for v in (cfg.launch.position, cfg.launch.velocity, STANDARD_GRAVITY))
    return p0 + np.outer(t, v0) + 0.5 * np.outer(t**2, g)


def test_mjcf_builds_a_free_ball_without_contacts(cfg: Config) -> None:
    model = mujoco.MjModel.from_xml_string(build_mjcf(cfg.ball, cfg.launch, cfg.sim.timestep))
    assert model.opt.timestep == cfg.sim.timestep
    np.testing.assert_array_equal(model.opt.gravity, STANDARD_GRAVITY)
    assert (model.opt.density, model.opt.viscosity) == (0.0, 0.0)
    assert model.nq == 7  # one free joint
    assert model.body_mass[1] == pytest.approx(cfg.ball.mass)
    assert not model.geom_contype.any() and not model.geom_conaffinity.any()


def test_frame_times_cover_duration_at_fps() -> None:
    t = frame_times(0.85, 60.0)
    assert len(t) == 52
    assert t[0] == 0.0
    assert t[-1] == pytest.approx(0.85)
    np.testing.assert_allclose(np.diff(t), 1 / 60)


def test_trajectory_matches_analytic_parabola(cfg: Config) -> None:
    gt = simulate(cfg)
    np.testing.assert_array_equal(gt.frame_times, frame_times(cfg.sim.duration, cfg.cameras.fps))
    np.testing.assert_allclose(gt.positions, analytic(cfg, gt.frame_times), atol=1e-9, rtol=0)
    np.testing.assert_array_equal(gt.gravity, STANDARD_GRAVITY)
    np.testing.assert_array_equal(gt.launch_velocity, cfg.launch.velocity)


@pytest.mark.parametrize("fps", [30.0, 59.94, 240.0])
def test_trajectory_exact_for_frame_periods_not_multiple_of_timestep(
    cfg: Config, fps: float
) -> None:
    cfg = dataclasses.replace(cfg, cameras=dataclasses.replace(cfg.cameras, fps=fps))
    gt = simulate(cfg)
    np.testing.assert_allclose(gt.positions, analytic(cfg, gt.frame_times), atol=1e-9, rtol=0)


def test_duration_reaching_ground_raises(cfg: Config) -> None:
    with pytest.raises(SimulationError, match=r"shorten sim\.duration"):
        simulate(with_sim(cfg, duration=1.2))


def test_clearance_checked_after_the_last_frame(cfg: Config) -> None:
    # Find a duration whose last frame is clear but whose end is not.
    t_hit = next(
        t
        for t in np.arange(0.85, 1.2, 1e-4)
        if analytic(cfg, np.array([t]))[0, 2] < cfg.ball.radius + MIN_GROUND_CLEARANCE
    )
    duration = float(t_hit) + 1e-5
    fps = cfg.cameras.fps
    last_frame = np.floor(duration * fps) / fps
    assert last_frame < t_hit - 1e-3  # the end of the span lies strictly after the last frame
    assert analytic(cfg, np.array([last_frame]))[0, 2] > cfg.ball.radius + MIN_GROUND_CLEARANCE
    with pytest.raises(SimulationError):
        simulate(with_sim(cfg, duration=duration))


def test_launch_too_low_raises(cfg: Config) -> None:
    low = LaunchConfig(position=(0.0, 0.0, cfg.ball.radius), velocity=cfg.launch.velocity)
    with pytest.raises(SimulationError, match=r"t=0\.0000"):
        simulate(dataclasses.replace(cfg, launch=low))


def test_gt_json_round_trip_is_exact(cfg: Config, tmp_path: Path) -> None:
    gt = simulate(dataclasses.replace(cfg, sim=SimConfig(timestep=0.001, duration=0.1)))
    path = tmp_path / "out" / "gt.json"
    save_gt(gt, path)
    back = load_gt(path)
    for field in ("frame_times", "positions", "launch_position", "launch_velocity", "gravity"):
        np.testing.assert_array_equal(getattr(back, field), getattr(gt, field))
    assert (back.timestep, back.fps) == (gt.timestep, gt.fps)


def test_gt_arrays_are_read_only(cfg: Config) -> None:
    gt = simulate(with_sim(cfg, duration=0.1))
    with pytest.raises(ValueError, match="read-only"):
        gt.positions[0, 0] = 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [("positions", [[0.0, 0.0, 1.0]]), ("gravity", [0.0, -9.81]), ("frame_times", [[0.0]])],
)
def test_inconsistent_gt_rejected(cfg: Config, field: str, value: object) -> None:
    d = gt_to_dict(simulate(with_sim(cfg, duration=0.1)))
    d[field] = value
    with pytest.raises(ValueError, match="GroundTruth"):
        gt_from_dict(d)


def test_ground_truth_direct_construction_checks_lengths() -> None:
    with pytest.raises(ValueError, match=r"positions must have shape \(2, 3\)"):
        GroundTruth(
            frame_times=np.array([0.0, 0.1]),
            positions=np.zeros((3, 3)),
            launch_position=np.zeros(3),
            launch_velocity=np.zeros(3),
            gravity=np.array(STANDARD_GRAVITY),
            timestep=0.001,
            fps=10.0,
        )


@pytest.fixture
def small(cfg: Config) -> Config:
    """A short toss that simulates in milliseconds."""
    return with_sim(cfg, duration=0.1)


def test_cache_reuses_gt_when_inputs_unchanged(small: Config, tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    first = load_or_simulate(small, path)
    stamp = path.stat().st_mtime_ns
    second = load_or_simulate(small, path)
    assert (first.reused, second.reused) == (False, True)
    assert path.stat().st_mtime_ns == stamp
    np.testing.assert_array_equal(second.gt.positions, first.gt.positions)


@pytest.mark.parametrize(
    "change",
    [
        lambda c: dataclasses.replace(c, launch=dataclasses.replace(c.launch, velocity=(2, 0, 4))),
        lambda c: dataclasses.replace(c, ball=dataclasses.replace(c.ball, radius=0.04)),
        lambda c: dataclasses.replace(c, cameras=dataclasses.replace(c.cameras, fps=50.0)),
        lambda c: with_sim(c, timestep=0.001),
    ],
)
def test_cache_recomputes_when_a_relevant_input_changes(
    small: Config, tmp_path: Path, change: Callable[[Config], Config]
) -> None:
    path = tmp_path / "gt.json"
    load_or_simulate(small, path)
    assert not load_or_simulate(change(small), path).reused
    assert load_or_simulate(change(small), path).reused


def test_cache_ignores_irrelevant_inputs(small: Config, tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    load_or_simulate(small, path)
    recoloured = dataclasses.replace(
        small, ball=dataclasses.replace(small.ball, color_rgb=(0, 1, 0))
    )
    respp = dataclasses.replace(small, render=dataclasses.replace(small.render, spp=1))
    assert load_or_simulate(recoloured, path).reused
    assert load_or_simulate(respp, path).reused


def test_cache_force_and_corrupt_file_recompute(small: Config, tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    load_or_simulate(small, path)
    assert not load_or_simulate(small, path, force=True).reused
    path.write_text('{"frame_times": [0.0')
    assert not load_or_simulate(small, path).reused
    assert load_or_simulate(small, path).reused


def test_cache_does_not_skip_clearance_check(small: Config, tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    load_or_simulate(small, path)
    too_low = dataclasses.replace(
        small, launch=dataclasses.replace(small.launch, position=(0, 0, 0.055))
    )
    with pytest.raises(SimulationError):
        load_or_simulate(too_low, path)


def test_cache_key_ignores_int_vs_float(small: Config) -> None:
    as_ints = dataclasses.replace(
        small,
        launch=dataclasses.replace(small.launch, velocity=(2, 0, 4)),  # type: ignore[arg-type]
    )
    as_floats = dataclasses.replace(
        small, launch=dataclasses.replace(small.launch, velocity=(2.0, 0.0, 4.0))
    )
    assert sim_cache_key(as_ints) == sim_cache_key(as_floats)


def test_cache_key_covers_simulation_constants(
    small: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = sim_cache_key(small)
    monkeypatch.setattr(sim, "MIN_GROUND_CLEARANCE", 0.05)
    assert sim_cache_key(small) != before


def test_unreadable_cache_file_recomputes(small: Config, tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    path.mkdir()  # a directory where the file should be: reading raises IsADirectoryError
    with pytest.raises(IsADirectoryError):
        load_or_simulate(small, path)  # the read is tolerated; the atomic save then fails loudly
