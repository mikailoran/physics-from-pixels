"""Render camera frames of the virtual experiment with Mitsuba 3, on the CPU.

Scene: a diffuse sphere (ball colour) at the ground-truth ball centre, a diffuse grey ground
rectangle at z = 0, a point light, and a uniform ambient environment light of radiance
``render.ambient``. Emitters are hidden from camera rays, so pixels that see no geometry get
alpha 0 and are composited onto ``render.background_rgb``. Frames are 8-bit sRGB.

`render_all` writes ``<frames_dir>/<camera>/<frame:05d>.png`` and is resumable: each camera
folder holds ``keys.json``, the content key of every frame, and a frame is rendered again only
when its PNG is missing or its key changed.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from pfp.cameras import to_mitsuba_sensor_dict
from pfp.config import RGB, Config
from pfp.sim import GROUND_HALF_SIZE
from pfp.storage import atomic_write_text, content_key, write_png

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
ImageU8 = npt.NDArray[np.uint8]

GROUND_ALBEDO = 0.5  #: diffuse reflectance of the grey ground
_SRGB_LINEAR_LIMIT = 0.0031308  # IEC 61966-2-1 transfer-function breakpoint
_SRGB_GAMMA = 2.4
_U8_MAX = 255

RENDER_CACHE_VERSION = 1  #: bump whenever rendering code changes the frames it writes
FRAME_KEYS_FILE = "keys.json"  #: per-camera map from frame file name to content key
_FRAME_NAME = re.compile(r"(\d{5,})\.png")


@dataclass(frozen=True)
class RenderOutcome:
    """Frame files written or reused by `render_all`."""

    frame_paths: tuple[tuple[Path, ...], ...]  #: [camera][frame], cameras in config order
    rendered: int  #: frames rendered by this call
    reused: int  #: frames kept because their key was unchanged


def select_variant(candidates: Sequence[str]) -> str:
    """Set and return the first Mitsuba variant in ``candidates`` that works on this machine.

    Raises
    ------
    RuntimeError
        If none can be set (each failure reason is listed in the message).
    """
    import mitsuba as mi

    reasons = []
    for variant in candidates:
        if variant not in mi.variants():
            reasons.append(f"{variant}: not built into this Mitsuba")
            continue
        try:
            mi.set_variant(variant)
        except Exception as exc:  # e.g. LLVM shared library missing for llvm_* variants
            reasons.append(f"{variant}: {exc}")
            continue
        logger.info("Using Mitsuba variant %s", variant)
        return variant
    raise RuntimeError("no usable Mitsuba variant: " + "; ".join(reasons))


def frame_seed(seed: int, cam_index: int, frame_index: int) -> int:
    """Return the 32-bit sampler seed for one frame of one camera, derived from the run seed."""
    state = np.random.SeedSequence([seed, cam_index, frame_index]).generate_state(1, np.uint32)
    return int(state[0])


def scene_dict(
    config: Config, cam_index: int, ball_center: npt.ArrayLike, seed: int
) -> dict[str, Any]:
    """Build the Mitsuba scene dict for one camera with the ball centred at ``ball_center``.

    ``ball_center`` is in world coordinates (m). Requires a Mitsuba variant to be set.
    """
    import mitsuba as mi

    render, ball = config.render, config.ball
    cam = config.cameras.cameras[cam_index]
    center = [float(c) for c in np.asarray(ball_center, dtype=np.float64)]
    return {
        "type": "scene",
        "integrator": {"type": render.integrator, "hide_emitters": True},
        "sensor": to_mitsuba_sensor_dict(cam, config.cameras.resolution, spp=render.spp, seed=seed),
        "ball": {
            "type": "sphere",
            "center": center,
            "radius": ball.radius,
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": list(ball.color_rgb)},
            },
        },
        "ground": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().scale([GROUND_HALF_SIZE, GROUND_HALF_SIZE, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": GROUND_ALBEDO}},
        },
        "light": {
            "type": "point",
            "position": list(render.light_position),
            "intensity": {"type": "uniform", "value": render.light_intensity},
        },
        "ambient": {"type": "constant", "radiance": {"type": "uniform", "value": render.ambient}},
    }


def render_linear(scene: dict[str, Any], seed: int) -> FloatArray:
    """Render a scene dict to an (H, W, 4) linear RGBA array; alpha is geometry coverage."""
    import mitsuba as mi

    image = mi.render(mi.load_dict(scene), seed=mi.UInt32(seed))
    return np.array(image, dtype=np.float64)


def linear_to_srgb8(rgba: FloatArray, background: RGB) -> ImageU8:
    """Composite linear RGBA (premultiplied) onto ``background`` and encode as 8-bit sRGB."""
    alpha = rgba[..., 3:4]
    rgb = np.clip(rgba[..., :3] + (1.0 - alpha) * np.asarray(background), 0.0, 1.0)
    srgb = np.where(
        rgb <= _SRGB_LINEAR_LIMIT,
        12.92 * rgb,
        1.055 * rgb ** (1.0 / _SRGB_GAMMA) - 0.055,
    )
    out: ImageU8 = np.round(srgb * _U8_MAX).astype(np.uint8)
    return out


def render_frame(
    config: Config, cam_index: int, frame_index: int, ball_center: npt.ArrayLike
) -> ImageU8:
    """Render frame ``frame_index`` of camera ``cam_index`` as an (H, W, 3) 8-bit sRGB image.

    ``ball_center`` is the ball centre in world coordinates (m). The sampler seed derives from
    (config seed, camera index, frame index), so the result is reproducible. Requires a Mitsuba
    variant to be set (see `select_variant`).
    """
    seed = frame_seed(config.seed, cam_index, frame_index)
    scene = scene_dict(config, cam_index, ball_center, seed)
    return _render_image(scene, seed, config.render.background_rgb)


def _render_image(scene: dict[str, Any], seed: int, background: RGB) -> ImageU8:
    """Render ``scene`` and composite it onto ``background`` as an 8-bit sRGB image."""
    return linear_to_srgb8(render_linear(scene, seed), background)


def frame_path(frames_dir: Path, cam_name: str, frame_index: int) -> Path:
    """Return the PNG path of one frame: ``<frames_dir>/<cam_name>/<frame_index:05d>.png``."""
    return frames_dir / cam_name / f"{frame_index:05d}.png"


def _jsonable(value: Any) -> Any:
    """Return a JSON-ready copy of a scene dict: numbers as float, transforms as 4x4 matrices.

    Raises
    ------
    TypeError
        For a value of any other type, so new scene entries cannot be left out of the key.
    """
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, bool | str):
        return value
    if isinstance(value, int | float):
        return float(value)
    if hasattr(value, "matrix"):  # Mitsuba transform
        return np.array(value.matrix, dtype=np.float64).tolist()
    raise TypeError(f"cannot key scene value of type {type(value).__name__}")


def frame_cache_key(scene: dict[str, Any], background: RGB) -> str:
    """Return the content key of everything that determines one frame's PNG.

    Covers the whole scene dict (camera, film, sampler seed, ball, ground, lights, integrator),
    the background colour, the Mitsuba version and variant, and `RENDER_CACHE_VERSION`. Numbers
    are compared as floats, so ``60`` and ``60.0`` give the same key. Requires a Mitsuba variant
    to be set.
    """
    import mitsuba as mi

    return content_key(
        {
            "version": RENDER_CACHE_VERSION,
            "mitsuba": mi.__version__,
            "variant": mi.variant(),
            "scene": _jsonable(scene),
            "background_rgb": _jsonable(background),
        }
    )


def _load_keys(path: Path) -> dict[str, str]:
    """Return the frame-name to key map stored at ``path``, or an empty map if unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str)}


def _save_keys(path: Path, keys: dict[str, str]) -> None:
    """Write the frame-name to key map to ``path`` atomically."""
    atomic_write_text(path, json.dumps(keys, indent=1, sort_keys=True) + "\n")


def _remove_stale_frames(cam_dir: Path, n_frames: int, keys: dict[str, str]) -> None:
    """Delete frame PNGs numbered ``n_frames`` or above, left by a longer earlier run."""
    stale = [
        path
        for path in cam_dir.glob("*.png")
        if (match := _FRAME_NAME.fullmatch(path.name)) and int(match.group(1)) >= n_frames
    ]
    for path in stale:
        path.unlink()
        keys.pop(path.name, None)
    if stale:
        _save_keys(cam_dir / FRAME_KEYS_FILE, keys)


def _remove_stale_cameras(frames_dir: Path, names: set[str]) -> None:
    """Delete camera folders made by `render_all` for cameras no longer in the config.

    Requires ``frames_dir`` to exist.
    """
    for cam_dir in frames_dir.iterdir():
        if cam_dir.name not in names and (cam_dir / FRAME_KEYS_FILE).is_file():
            shutil.rmtree(cam_dir)


def render_all(
    config: Config, positions: npt.ArrayLike, frames_dir: Path, *, force: bool = False
) -> RenderOutcome:
    """Render every frame of every camera, reusing frames whose inputs are unchanged.

    ``positions`` holds the ball centre of each frame, shape (N, 3), world coordinates (m).
    Each PNG is written atomically before its key is recorded, so an interrupted run resumes
    where it stopped. ``force`` renders every frame again. Frames numbered N or above and
    folders of cameras no longer configured, left by earlier runs, are deleted. Requires a
    Mitsuba variant to be set.

    Raises
    ------
    ValueError
        If ``positions`` is not a finite (N, 3) array.
    """
    centers = np.asarray(positions, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {centers.shape}")
    if not np.isfinite(centers).all():
        bad = np.flatnonzero(~np.isfinite(centers).all(axis=1))
        raise ValueError(f"positions must be finite; frames {bad.tolist()} are not")
    background = config.render.background_rgb
    rendered = reused = 0
    frame_paths = []
    for cam_index, cam in enumerate(config.cameras.cameras):
        keys_path = frames_dir / cam.name / FRAME_KEYS_FILE
        keys = _load_keys(keys_path)
        if not keys_path.is_file():  # marks the folder as made by render_all
            _save_keys(keys_path, keys)
        paths = []
        for frame_index, center in enumerate(centers):
            path = frame_path(frames_dir, cam.name, frame_index)
            seed = frame_seed(config.seed, cam_index, frame_index)
            scene = scene_dict(config, cam_index, center, seed)
            key = frame_cache_key(scene, background)
            if not force and path.is_file() and keys.get(path.name) == key:
                reused += 1
            else:
                if keys.pop(path.name, None) is not None:  # never pair an old key with a new PNG
                    _save_keys(keys_path, keys)
                write_png(path, _render_image(scene, seed, background))
                keys[path.name] = key
                _save_keys(keys_path, keys)
                rendered += 1
            paths.append(path)
        _remove_stale_frames(frames_dir / cam.name, len(centers), keys)
        frame_paths.append(tuple(paths))
    _remove_stale_cameras(frames_dir, {cam.name for cam in config.cameras.cameras})
    logger.info("Frames: %d rendered, %d reused", rendered, reused)
    return RenderOutcome(tuple(frame_paths), rendered, reused)
