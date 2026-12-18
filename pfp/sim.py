"""Simulate the ball toss in MuJoCo and export ground truth at the camera frame times.

World frame: right-handed, z up, metres, seconds. The ball flies freely: no contact, drag,
damping or spin. MuJoCo's RK4 integrator is exact for constant acceleration, so the ground
truth equals the analytic parabola to rounding error.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt

from pfp.config import BallConfig, Config, LaunchConfig, frame_count
from pfp.storage import atomic_write_text, content_key

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

STANDARD_GRAVITY = (0.0, 0.0, -9.81)  #: m/s^2, MuJoCo's default
MIN_GROUND_CLEARANCE = 0.01  #: m, smallest allowed gap between ball and ground
INTEGRATOR = "RK4"
GROUND_HALF_SIZE = 20.0  #: m, half side of the (visual only) ground plane
FRAME_SAMPLING = "exact: each frame interval integrated in equal substeps <= sim.timestep"
_TIME_TOLERANCE = 1e-9  #: s
SIM_CACHE_VERSION = 1  #: bump when `simulate` output changes for identical inputs


class SimulationError(ValueError):
    """Raised when the configured toss violates the simulation's assumptions."""


def _frozen(a: npt.ArrayLike) -> FloatArray:
    """Return a read-only float64 copy of ``a``."""
    out = np.array(a, dtype=np.float64)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class GroundTruth:
    """Exact ball trajectory sampled at the camera frame times, world frame."""

    frame_times: FloatArray  #: (N,) s, t_k = k / fps
    positions: FloatArray  #: (N, 3) ball centre, m
    launch_position: FloatArray  #: (3,) m, at t = 0
    launch_velocity: FloatArray  #: (3,) m/s, at t = 0
    gravity: FloatArray  #: (3,) m/s^2
    timestep: float  #: s, configured integration step (upper bound on substeps)
    fps: float  #: camera frame rate the samples were taken at

    def __post_init__(self) -> None:
        """Store read-only copies of the arrays and check their shapes agree.

        Raises
        ------
        ValueError
            If an array has the wrong shape or positions and frame times differ in length.
        """
        n = np.shape(self.frame_times)[0] if np.ndim(self.frame_times) == 1 else -1
        shapes = {
            "frame_times": (n,),
            "positions": (n, 3),
            "launch_position": (3,),
            "launch_velocity": (3,),
            "gravity": (3,),
        }
        for field, shape in shapes.items():
            value = _frozen(getattr(self, field))
            if n < 0 or value.shape != shape:
                raise ValueError(f"GroundTruth.{field} must have shape {shape}, got {value.shape}")
            object.__setattr__(self, field, value)


def build_mjcf(ball: BallConfig, launch: LaunchConfig, timestep: float) -> str:
    """Return an MJCF model: a free sphere above a ground plane that takes no part in contact."""
    gx, gy, gz = STANDARD_GRAVITY
    x, y, z = launch.position
    return f"""<mujoco model="toss">
  <option timestep="{timestep!r}" integrator="{INTEGRATOR}" gravity="{gx!r} {gy!r} {gz!r}"
          density="0" viscosity="0"/>
  <worldbody>
    <geom name="ground" type="plane" size="{GROUND_HALF_SIZE!r} {GROUND_HALF_SIZE!r} 0.1"
          contype="0" conaffinity="0"/>
    <body name="ball" pos="{x!r} {y!r} {z!r}">
      <freejoint name="ball_free"/>
      <geom name="ball" type="sphere" size="{ball.radius!r}" mass="{ball.mass!r}"
            contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def frame_times(duration: float, fps: float) -> FloatArray:
    """Return the camera frame times t_k = k / fps (s) for all t_k <= duration."""
    return np.arange(frame_count(duration, fps), dtype=np.float64) / fps


def _check_clearance(z: float, t: float, radius: float) -> None:
    """Raise if the ball centre at height ``z`` (m) is too close to the ground at time ``t``."""
    if z < radius + MIN_GROUND_CLEARANCE:
        raise SimulationError(
            f"ball centre at z={z:.4f} m at t={t:.4f} s is below radius + "
            f"{MIN_GROUND_CLEARANCE} m; shorten sim.duration or launch higher"
        )


def simulate(config: Config) -> GroundTruth:
    """Simulate the toss and sample the ball centre at every camera frame time.

    The span between consecutive sample times is integrated in equal substeps no longer than
    ``sim.timestep``, so samples are exact integrator states (no interpolation). The run
    continues to ``sim.duration`` to check ground clearance over the whole configured span.

    Raises
    ------
    SimulationError
        If the ball centre comes within ``radius + MIN_GROUND_CLEARANCE`` of the ground at any
        substep up to ``sim.duration``.
    """
    ball, launch, sim = config.ball, config.launch, config.sim
    model = mujoco.MjModel.from_xml_string(build_mjcf(ball, launch, sim.timestep))
    data = mujoco.MjData(model)
    data.qpos[:3] = launch.position
    data.qvel[:3] = launch.velocity
    mujoco.mj_forward(model, data)

    times = frame_times(sim.duration, config.cameras.fps)
    targets = list(times)
    if sim.duration - times[-1] > _TIME_TOLERANCE:
        targets.append(sim.duration)
    _check_clearance(float(data.qpos[2]), 0.0, ball.radius)
    positions = [data.qpos[:3].copy()]
    for previous, target in itertools.pairwise(targets):
        span = target - previous
        substeps = max(1, math.ceil(span / sim.timestep - _TIME_TOLERANCE))
        model.opt.timestep = span / substeps
        for i in range(1, substeps + 1):
            mujoco.mj_step(model, data)
            _check_clearance(float(data.qpos[2]), previous + i * span / substeps, ball.radius)
        positions.append(data.qpos[:3].copy())

    return GroundTruth(
        frame_times=times,
        positions=np.array(positions[: len(times)], dtype=np.float64),
        launch_position=np.array(launch.position, dtype=np.float64),
        launch_velocity=np.array(launch.velocity, dtype=np.float64),
        gravity=np.array(model.opt.gravity, dtype=np.float64),
        timestep=sim.timestep,
        fps=config.cameras.fps,
    )


@dataclass(frozen=True)
class SimOutcome:
    """Ground truth for a run and whether it came from a cached ``gt.json``."""

    gt: GroundTruth
    reused: bool  #: True when gt.json was reused instead of simulating


def sim_cache_key(config: Config) -> str:
    """Return the content key of every input that can change ``gt.json`` or the clearance check.

    Ball colour, cameras other than their frame rate, rendering and later stages are excluded.
    Values are converted to float, so ``2`` and ``2.0`` give the same key.
    """
    launch, sim = config.launch, config.sim
    return content_key(
        {
            "version": SIM_CACHE_VERSION,
            "mujoco": mujoco.__version__,
            "integrator": INTEGRATOR,
            "frame_sampling": FRAME_SAMPLING,
            "min_ground_clearance": MIN_GROUND_CLEARANCE,
            "gravity": [float(g) for g in STANDARD_GRAVITY],
            "ball": [float(config.ball.radius), float(config.ball.mass)],
            "launch": [[float(v) for v in launch.position], [float(v) for v in launch.velocity]],
            "sim": [float(sim.timestep), float(sim.duration)],
            "fps": float(config.cameras.fps),
        }
    )


def load_or_simulate(config: Config, path: Path, *, force: bool = False) -> SimOutcome:
    """Return ground truth from ``path`` when its cache key matches ``config``, else simulate.

    A fresh simulation is saved to ``path`` with its key. A missing, unreadable or mismatched
    file is replaced; ``force`` always re-simulates.

    Raises
    ------
    SimulationError
        From `simulate`, when the configured toss is invalid.
    """
    key = sim_cache_key(config)
    if not force and path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict) and stored.get("cache_key") == key:
                logger.info("Reusing ground truth from %s (inputs unchanged)", path)
                return SimOutcome(gt=gt_from_dict(stored), reused=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring unreadable %s: %s", path, exc)
    logger.info("Simulating toss (%s)", "forced" if force else "inputs changed or no cache")
    gt = simulate(config)
    save_gt(gt, path, cache_key=key)
    return SimOutcome(gt=gt, reused=False)


def gt_to_dict(gt: GroundTruth) -> dict[str, Any]:
    """Return the JSON-serialisable form written to ``gt.json``."""
    return {
        "frame_times": gt.frame_times.tolist(),
        "positions": gt.positions.tolist(),
        "launch": {
            "position": gt.launch_position.tolist(),
            "velocity": gt.launch_velocity.tolist(),
        },
        "gravity": gt.gravity.tolist(),
        "timestep": gt.timestep,
        "fps": gt.fps,
        "integrator": INTEGRATOR,
        "frame_sampling": FRAME_SAMPLING,
        "mujoco_version": mujoco.__version__,
    }


def gt_from_dict(d: dict[str, Any]) -> GroundTruth:
    """Rebuild a `GroundTruth` from the ``gt.json`` form; floats round-trip exactly."""
    return GroundTruth(
        frame_times=np.array(d["frame_times"], dtype=np.float64),
        positions=np.array(d["positions"], dtype=np.float64),
        launch_position=np.array(d["launch"]["position"], dtype=np.float64),
        launch_velocity=np.array(d["launch"]["velocity"], dtype=np.float64),
        gravity=np.array(d["gravity"], dtype=np.float64),
        timestep=float(d["timestep"]),
        fps=float(d["fps"]),
    )


def save_gt(gt: GroundTruth, path: Path, *, cache_key: str | None = None) -> None:
    """Write ground truth to ``path`` as JSON, atomically, with an optional cache key."""
    d = gt_to_dict(gt)
    if cache_key is not None:
        d["cache_key"] = cache_key
    atomic_write_text(path, json.dumps(d, indent=1) + "\n")


def load_gt(path: Path) -> GroundTruth:
    """Read ground truth written by `save_gt`.

    Raises
    ------
    ValueError
        If the file is not valid JSON or its arrays have inconsistent shapes.
    """
    return gt_from_dict(json.loads(path.read_text(encoding="utf-8")))
