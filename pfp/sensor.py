"""Minimal camera sensor model: seeded additive Gaussian noise on 8-bit sRGB frames.

Noise is added to the stored 8-bit values (not to linear radiance), then rounded and clipped to
[0, 255]. Each frame's noise derives from (config seed, camera index, frame index), so degraded
frames are reproducible and independent of the render sampler seeds.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pfp.config import Config
from pfp.storage import atomic_write_bytes, read_png, write_png

logger = logging.getLogger(__name__)

ImageU8 = npt.NDArray[np.uint8]

NOISE_STREAM = 1  #: tag that keeps noise random streams apart from render sampler seeds
_U8_MAX = 255


def noise_rng(seed: int, cam_index: int, frame_index: int) -> np.random.Generator:
    """Return the noise generator of one frame of one camera, derived from the run seed."""
    return np.random.default_rng([seed, NOISE_STREAM, cam_index, frame_index])


def add_noise(image: ImageU8, sigma: float, rng: np.random.Generator) -> ImageU8:
    """Return ``image`` plus zero-mean Gaussian noise, rounded and clipped to [0, 255].

    ``sigma`` is the noise standard deviation in 8-bit units; 0 returns an unchanged copy.

    Raises
    ------
    ValueError
        If ``sigma`` is negative.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if sigma == 0:
        return image.copy()
    noisy = image.astype(np.float64) + rng.normal(0.0, sigma, image.shape)
    out: ImageU8 = np.clip(np.round(noisy), 0, _U8_MAX).astype(np.uint8)
    return out


def degrade_all(
    config: Config, frame_paths: Sequence[Sequence[Path]], degraded_dir: Path
) -> tuple[tuple[Path, ...], ...]:
    """Write a degraded copy of every frame to ``<degraded_dir>/<camera>/<frame name>``.

    ``frame_paths`` lists the rendered PNGs as [camera][frame], cameras in config order and
    every frame in order from frame 0 (as in `pfp.render.RenderOutcome`), since the noise seed
    follows the position. ``degraded_dir`` is emptied first, so it holds only this run's frames.
    With ``sensor.noise_sigma`` = 0 the PNGs are checked, then copied byte for byte. Returns the
    degraded paths in the same layout.

    Raises
    ------
    ValueError
        If ``frame_paths`` does not have one entry per configured camera, if a source frame lies
        inside ``degraded_dir``, or if a source frame is not a readable 8-bit RGB PNG.
    """
    cameras = config.cameras.cameras
    if len(frame_paths) != len(cameras):
        raise ValueError(f"expected frames for {len(cameras)} cameras, got {len(frame_paths)}")
    target = degraded_dir.resolve()
    inside = [str(p) for cam in frame_paths for p in cam if p.resolve().is_relative_to(target)]
    if inside:
        raise ValueError(f"{degraded_dir} would delete source frames, e.g. {inside[0]}")
    sigma = config.sensor.noise_sigma
    if degraded_dir.exists():
        shutil.rmtree(degraded_dir)
    out = []
    for cam_index, (cam, sources) in enumerate(zip(cameras, frame_paths, strict=True)):
        paths = []
        for frame_index, src in enumerate(sources):
            dst = degraded_dir / cam.name / src.name
            image = read_png(src)
            if sigma == 0:
                atomic_write_bytes(dst, src.read_bytes())
            else:
                rng = noise_rng(config.seed, cam_index, frame_index)
                write_png(dst, add_noise(image, sigma, rng))
            paths.append(dst)
        out.append(tuple(paths))
    logger.info("Degraded %d frames (noise sigma %g)", sum(len(p) for p in out), sigma)
    return tuple(out)
