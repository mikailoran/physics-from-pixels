"""Load experiment configs from YAML into validated, immutable dataclasses.

Units: metres, seconds, kilograms, degrees for fields of view. World frame: right-handed, z up.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

Vec3 = tuple[float, float, float]
RGB = tuple[float, float, float]

QUICK_RESOLUTION = (320, 240)
QUICK_FPS = 30.0
QUICK_SPP = 4
MIN_CAMERAS = 2
MIN_FRAMES = 3  # a constant-acceleration fit has 3 unknowns per axis
SUPPORTED_INTEGRATORS = ("direct", "path")
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_YAML_EXPONENT_STRING = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")
_PARALLEL_TOLERANCE = 1e-6  # min sine between up and view direction, keeps R well conditioned
_FRAME_TIME_TOLERANCE = 1e-9  # s, absorbs rounding in duration * fps


class ConfigError(ValueError):
    """Raised when a config is missing a field, has an unknown field, or has an invalid value."""


@dataclass(frozen=True)
class BallConfig:
    """The tossed sphere."""

    radius: float  #: m
    mass: float  #: kg
    color_rgb: RGB  #: diffuse reflectance, linear RGB in [0, 1]


@dataclass(frozen=True)
class LaunchConfig:
    """Initial state of the ball centre at t = 0, world frame."""

    position: Vec3  #: m
    velocity: Vec3  #: m/s


@dataclass(frozen=True)
class SimConfig:
    """Physics integration settings."""

    timestep: float  #: s
    duration: float  #: s, simulated span; the last frame is at or before it


@dataclass(frozen=True)
class CameraConfig:
    """One fixed pinhole camera, given by its pose and horizontal field of view."""

    name: str  #: unique; also used as a directory name
    position: Vec3  #: optical centre, m, world frame
    look_at: Vec3  #: point on the optical axis, m, world frame
    up: Vec3  #: world direction that appears up in the image
    fov_deg: float  #: horizontal field of view across the full image width, degrees


@dataclass(frozen=True)
class CamerasConfig:
    """Synchronised camera rig; all cameras share frame rate and resolution."""

    fps: float  #: frames per second; frame k is at t = k / fps
    resolution: tuple[int, int]  #: (W, H) in pixels
    cameras: tuple[CameraConfig, ...]  #: the YAML key is ``list``


@dataclass(frozen=True)
class RenderConfig:
    """Mitsuba scene and rendering settings."""

    variants: tuple[str, ...]  #: Mitsuba variants in order of preference
    integrator: str  #: Mitsuba integrator plugin name, e.g. ``direct`` or ``path``
    spp: int  #: samples per pixel
    light_position: Vec3  #: point light, m, world frame
    light_intensity: float  #: point light radiant intensity, W/sr
    ambient: float  #: radiance of the uniform environment light
    background_rgb: RGB  #: linear RGB shown where no geometry is seen, in [0, 1]


@dataclass(frozen=True)
class SensorConfig:
    """Image degradation model."""

    noise_sigma: float  #: Gaussian noise std in 8-bit units; 0 disables


@dataclass(frozen=True)
class DetectConfig:
    """Ball detection settings."""

    min_area_px: int  #: smallest accepted blob, pixels


@dataclass(frozen=True)
class Config:
    """A complete virtual experiment: scene, simulation, cameras, rendering and measurement."""

    name: str
    seed: int  #: root of all randomness in the run
    ball: BallConfig
    launch: LaunchConfig
    sim: SimConfig
    cameras: CamerasConfig
    render: RenderConfig
    sensor: SensorConfig
    detect: DetectConfig


class _Section:
    """Typed, path-aware reader over one YAML mapping that rejects unknown keys."""

    def __init__(self, data: object, path: str) -> None:
        """Wrap ``data``, which must be a mapping found at dotted ``path``."""
        if not isinstance(data, dict):
            raise ConfigError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
        self._data: dict[str, Any] = data
        self._path = path
        self._used: set[str] = set()

    def where(self, key: str) -> str:
        """Return the dotted path of ``key`` for error messages."""
        return f"{self._path}.{key}" if self._path else key

    def raw(self, key: str) -> object:
        """Return the raw value of a required key and mark it as used."""
        if key not in self._data:
            raise ConfigError(f"{self.where(key)}: missing required field")
        self._used.add(key)
        return self._data[key]

    def section(self, key: str) -> _Section:
        """Return a reader over the nested mapping at ``key``."""
        return _Section(self.raw(key), self.where(key))

    def number(self, key: str) -> float:
        """Return a required finite number (int or float, not bool)."""
        return _as_number(self.raw(key), self.where(key))

    def integer(self, key: str) -> int:
        """Return a required integer (not bool)."""
        value = self.raw(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{self.where(key)}: expected an integer, got {value!r}")
        return value

    def string(self, key: str) -> str:
        """Return a required non-empty string."""
        value = self.raw(key)
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{self.where(key)}: expected a non-empty string, got {value!r}")
        return value

    def vec3(self, key: str) -> Vec3:
        """Return a required list of three finite numbers as a tuple."""
        value = self.raw(key)
        if not isinstance(value, list) or len(value) != 3:
            raise ConfigError(f"{self.where(key)}: expected a list of 3 numbers, got {value!r}")
        x, y, z = (_as_number(v, f"{self.where(key)}[{i}]") for i, v in enumerate(value))
        return (x, y, z)

    def finish(self) -> None:
        """Raise if the mapping holds keys that were never read."""
        unknown = sorted(str(k) for k in set(self._data) - self._used)
        if unknown:
            raise ConfigError(f"{self._path or 'config'}: unknown field(s) {', '.join(unknown)}")


def _as_number(value: object, where: str) -> float:
    """Return ``value`` as a finite float, or raise with a hint for YAML exponent strings."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        hint = (
            " (YAML 1.1 reads exponents as numbers only with a dot and a sign, e.g. 5.0e-4)"
            if isinstance(value, str) and _YAML_EXPONENT_STRING.fullmatch(value)
            else ""
        )
        raise ConfigError(f"{where}: expected a number, got {value!r}{hint}")
    try:
        number = float(value)
    except OverflowError:
        raise ConfigError(f"{where}: too large, got {value!r}") from None
    if not math.isfinite(number):
        raise ConfigError(f"{where}: must be finite, got {value!r}")
    return number


def _require(condition: bool, where: str, message: str, value: object) -> None:
    """Raise a `ConfigError` naming ``where`` when ``condition`` is false."""
    if not condition:
        raise ConfigError(f"{where}: {message}, got {value!r}")


def _rgb(section: _Section, key: str) -> RGB:
    """Return a required colour with components in [0, 1]."""
    value = section.vec3(key)
    _require(
        all(0.0 <= c <= 1.0 for c in value),
        section.where(key),
        "components must be in [0, 1]",
        value,
    )
    return value


def _check_name(name: str, where: str) -> None:
    """Reject names that are unsafe as directory names (including '.' and '..')."""
    _require(
        bool(_NAME_PATTERN.fullmatch(name)),
        where,
        "start with a letter or digit and use only letters, digits, '_', '.', '-'",
        name,
    )


def _parse_ball(s: _Section) -> BallConfig:
    """Validate the ``ball`` section."""
    ball = BallConfig(
        radius=s.number("radius"), mass=s.number("mass"), color_rgb=_rgb(s, "color_rgb")
    )
    _require(ball.radius > 0, s.where("radius"), "must be > 0", ball.radius)
    _require(ball.mass > 0, s.where("mass"), "must be > 0", ball.mass)
    s.finish()
    return ball


def _parse_launch(s: _Section) -> LaunchConfig:
    """Validate the ``launch`` section."""
    launch = LaunchConfig(position=s.vec3("position"), velocity=s.vec3("velocity"))
    s.finish()
    return launch


def _parse_sim(s: _Section) -> SimConfig:
    """Validate the ``sim`` section."""
    sim = SimConfig(timestep=s.number("timestep"), duration=s.number("duration"))
    _require(sim.timestep > 0, s.where("timestep"), "must be > 0", sim.timestep)
    _require(
        sim.duration > sim.timestep, s.where("duration"), "must exceed sim.timestep", sim.duration
    )
    s.finish()
    return sim


def _parse_camera(s: _Section) -> CameraConfig:
    """Validate one entry of ``cameras.list``, including its viewing geometry."""
    cam = CameraConfig(
        name=s.string("name"),
        position=s.vec3("position"),
        look_at=s.vec3("look_at"),
        up=s.vec3("up"),
        fov_deg=s.number("fov_deg"),
    )
    _check_name(cam.name, s.where("name"))
    _require(0 < cam.fov_deg < 180, s.where("fov_deg"), "must be in (0, 180)", cam.fov_deg)
    view = [t - p for t, p in zip(cam.look_at, cam.position, strict=True)]
    view_norm = math.hypot(*view)
    _require(view_norm > 0, s.where("look_at"), "must differ from position", cam.look_at)
    cross = _cross(view, list(cam.up))
    _require(
        math.hypot(*cross) > _PARALLEL_TOLERANCE * view_norm * math.hypot(*cam.up),
        s.where("up"),
        "must be non-zero and not parallel to the viewing direction",
        cam.up,
    )
    s.finish()
    return cam


def _cross(a: list[float], b: list[float]) -> list[float]:
    """Return the cross product of two 3-vectors."""
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _parse_cameras(s: _Section) -> CamerasConfig:
    """Validate the ``cameras`` section."""
    fps = s.number("fps")
    _require(fps > 0, s.where("fps"), "must be > 0", fps)
    res = s.raw("resolution")
    _require(
        isinstance(res, list)
        and len(res) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in res),
        s.where("resolution"),
        "expected [W, H] as two positive integers",
        res,
    )
    assert isinstance(res, list)  # narrowed by the check above
    entries = s.raw("list")
    _require(
        isinstance(entries, list) and len(entries) >= MIN_CAMERAS,
        s.where("list"),
        f"expected a list of at least {MIN_CAMERAS} cameras",
        entries,
    )
    assert isinstance(entries, list)  # narrowed by the check above
    cameras = tuple(
        _parse_camera(_Section(e, f"{s.where('list')}[{i}]")) for i, e in enumerate(entries)
    )
    names = [c.name for c in cameras]
    _require(len(set(names)) == len(names), s.where("list"), "camera names must be unique", names)
    s.finish()
    return CamerasConfig(fps=fps, resolution=(res[0], res[1]), cameras=cameras)


def _parse_render(s: _Section) -> RenderConfig:
    """Validate the ``render`` section."""
    variants = s.raw("variants")
    _require(
        isinstance(variants, list)
        and bool(variants)
        and all(isinstance(v, str) and v for v in variants),
        s.where("variants"),
        "expected a non-empty list of variant names",
        variants,
    )
    assert isinstance(variants, list)  # narrowed by the check above
    render = RenderConfig(
        variants=tuple(variants),
        integrator=s.string("integrator"),
        spp=s.integer("spp"),
        light_position=s.vec3("light_position"),
        light_intensity=s.number("light_intensity"),
        ambient=s.number("ambient"),
        background_rgb=_rgb(s, "background_rgb"),
    )
    _require(
        render.integrator in SUPPORTED_INTEGRATORS,
        s.where("integrator"),
        f"must be one of {', '.join(SUPPORTED_INTEGRATORS)}",
        render.integrator,
    )
    _require(render.spp >= 1, s.where("spp"), "must be >= 1", render.spp)
    _require(
        render.light_intensity >= 0,
        s.where("light_intensity"),
        "must be >= 0",
        render.light_intensity,
    )
    _require(render.ambient >= 0, s.where("ambient"), "must be >= 0", render.ambient)
    s.finish()
    return render


def _parse_sensor(s: _Section) -> SensorConfig:
    """Validate the ``sensor`` section."""
    sensor = SensorConfig(noise_sigma=s.number("noise_sigma"))
    _require(sensor.noise_sigma >= 0, s.where("noise_sigma"), "must be >= 0", sensor.noise_sigma)
    s.finish()
    return sensor


def _parse_detect(s: _Section) -> DetectConfig:
    """Validate the ``detect`` section."""
    detect = DetectConfig(min_area_px=s.integer("min_area_px"))
    _require(detect.min_area_px >= 1, s.where("min_area_px"), "must be >= 1", detect.min_area_px)
    s.finish()
    return detect


def parse_config(data: object) -> Config:
    """Validate parsed YAML (nested dicts and lists) and build a `Config`.

    Raises
    ------
    ConfigError
        If a field is missing, unknown, of the wrong type, or out of range. The message names
        the offending field by its dotted path, e.g. ``cameras.list[1].fov_deg``.
    """
    root = _Section(data, "")
    name = root.string("name")
    _check_name(name, "name")
    seed = root.integer("seed")
    _require(seed >= 0, "seed", "must be >= 0", seed)
    config = Config(
        name=name,
        seed=seed,
        ball=_parse_ball(root.section("ball")),
        launch=_parse_launch(root.section("launch")),
        sim=_parse_sim(root.section("sim")),
        cameras=_parse_cameras(root.section("cameras")),
        render=_parse_render(root.section("render")),
        sensor=_parse_sensor(root.section("sensor")),
        detect=_parse_detect(root.section("detect")),
    )
    root.finish()
    _check_timing(config)
    return config


def frame_count(duration: float, fps: float) -> int:
    """Return the number of camera frames at t_k = k / fps with t_k <= duration (k >= 0)."""
    return math.floor(duration * fps + _FRAME_TIME_TOLERANCE) + 1


def _check_timing(config: Config) -> None:
    """Check rules that span sections: frame count and timestep vs frame period."""
    n = frame_count(config.sim.duration, config.cameras.fps)
    _require(
        n >= MIN_FRAMES,
        "sim.duration",
        f"gives {n} frame(s) at cameras.fps={config.cameras.fps:g}; at least {MIN_FRAMES} needed",
        config.sim.duration,
    )
    _require(
        config.sim.timestep <= 1.0 / config.cameras.fps,
        "sim.timestep",
        "must not exceed the camera frame period 1 / cameras.fps",
        config.sim.timestep,
    )


class _UniqueKeyLoader(yaml.SafeLoader):  # type: ignore[misc]  # PyYAML ships no type stubs
    """YAML safe loader that rejects duplicate keys in a mapping."""


def _construct_unique_mapping(loader: Any, node: Any, deep: bool = False) -> Any:
    """Build a mapping like SafeLoader does, raising `ConfigError` on a repeated key."""
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            line = key_node.start_mark.line + 1
            raise ConfigError(f"duplicate key {key!r} at line {line}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def parse_config_yaml(text: str, source: str = "<config>") -> Config:
    """Parse YAML config text and validate it; see `parse_config` for the errors raised.

    ``source`` names the text in error messages, usually its file path.
    """
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)  # safe: SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ConfigError(f"{source}: invalid YAML: {exc}") from exc
    return parse_config(data)


def load_config(path: str | Path) -> Config:
    """Read a YAML config file and validate it; see `parse_config` for the errors raised."""
    return parse_config_yaml(Path(path).read_text(encoding="utf-8"), str(path))


def apply_quick(config: Config) -> Config:
    """Return a copy with the fast settings of ``run_demo --quick`` (320x240, 30 fps, 4 spp).

    Raises
    ------
    ConfigError
        If the lower frame rate leaves too few frames for the experiment.
    """
    cameras = dataclasses.replace(config.cameras, resolution=QUICK_RESOLUTION, fps=QUICK_FPS)
    render = dataclasses.replace(config.render, spp=QUICK_SPP)
    quick = dataclasses.replace(config, cameras=cameras, render=render)
    _check_timing(quick)
    return quick
