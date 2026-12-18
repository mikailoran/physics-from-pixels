"""Render camera frames of the virtual experiment with Mitsuba 3, on the CPU.

Scene: a diffuse sphere (ball colour) at the ground-truth ball centre, a diffuse grey ground
rectangle at z = 0, a point light, and a uniform ambient environment light of radiance
``render.ambient``. Emitters are hidden from camera rays, so pixels that see no geometry get
alpha 0 and are composited onto ``render.background_rgb``. Frames are 8-bit sRGB.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from pfp.cameras import to_mitsuba_sensor_dict
from pfp.config import RGB, Config
from pfp.sim import GROUND_HALF_SIZE

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]
ImageU8 = npt.NDArray[np.uint8]

GROUND_ALBEDO = 0.5  #: diffuse reflectance of the grey ground
_SRGB_LINEAR_LIMIT = 0.0031308  # IEC 61966-2-1 transfer-function breakpoint
_SRGB_GAMMA = 2.4
_U8_MAX = 255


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
    rgba = render_linear(scene_dict(config, cam_index, ball_center, seed), seed)
    return linear_to_srgb8(rgba, config.render.background_rgb)
