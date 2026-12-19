"""Find the ball in an 8-bit sRGB frame by its colour and measure its sub-pixel centre.

Each pixel gets a ball *membership* in [0, 1]: its chromaticity (R, G, B) / (R + G + B),
measured from neutral grey, projected onto the direction of the ball's own chromaticity.
Grey ground, background and shadows score 0, fully covered ball pixels about 1, and edge
pixels in between, roughly in proportion to how much of them the ball covers. Shading scales
all channels alike, so it barely changes membership.

Pixels with membership >= `MASK_THRESHOLD` are labelled with `scipy.ndimage.label`; the largest
component with at least ``detect.min_area_px`` pixels is the ball. Its centre is the
membership-weighted mean of pixel coordinates over the component grown by `EDGE_DILATION_PX`,
in our pixel convention (x right, y down, pixel centres at integers). A ball whose
grown region reaches the image border is reported missing: its visible part would bias the
centre inward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from pfp.config import RGB, Config
from pfp.render import linear_to_srgb8

FloatArray = npt.NDArray[np.float64]
ImageU8 = npt.NDArray[np.uint8]

MASK_THRESHOLD = 0.5  #: membership from which a pixel is segmented as ball
MIN_BRIGHTNESS = 60  #: R + G + B (8-bit) below which chromaticity is too noisy to use
EDGE_DILATION_PX = 2  #: ring of partly covered pixels added around the mask for the centroid
MIN_COLOURFULNESS = 0.05  #: least chromaticity distance from grey for a detectable ball colour
MAX_BACKGROUND_MEMBERSHIP = 0.1  #: most membership the background colour may have
_NEUTRAL = np.full(3, 1.0 / 3.0)  # chromaticity of grey


@dataclass(frozen=True)
class Detection:
    """Ball measurement in one image, in pixels (x right, y down, centres at integers).

    Test ``found`` rather than comparing with `MISSING`: NaN fields never compare equal.
    """

    found: bool  #: False when no ball-coloured component reaches ``detect.min_area_px``
    u: float  #: centroid column, x right (px); NaN when not found
    v: float  #: centroid row, y down (px); NaN when not found
    area_px: int  #: pixels in the segmented component; 0 when not found


MISSING = Detection(found=False, u=math.nan, v=math.nan, area_px=0)


def ball_chromaticity(color_rgb: RGB) -> FloatArray:
    """Return the chromaticity (r, g, b; sums to 1) of a linear reflectance as sRGB pixels show it.

    Raises
    ------
    ValueError
        If the colour is within `MIN_COLOURFULNESS` of grey (or black): 8-bit noise would then
        swamp the membership score.
    """
    chroma = _srgb_chromaticity(color_rgb)
    if float(np.linalg.norm(chroma - _NEUTRAL)) < MIN_COLOURFULNESS:
        raise ValueError(f"ball colour {color_rgb} is too close to grey to detect by colour")
    return chroma


def _srgb_chromaticity(color_rgb: RGB) -> FloatArray:
    """Return the chromaticity of a linear colour after 8-bit sRGB encoding; grey if black."""
    srgb = linear_to_srgb8(np.array([[[*color_rgb, 1.0]]]), (0.0, 0.0, 0.0))[0, 0]
    total = float(srgb.sum())
    result: FloatArray = srgb / total if total > 0 else _NEUTRAL.copy()
    return result


def membership(image: ImageU8, ball_chroma: FloatArray) -> FloatArray:
    """Return each pixel's ball membership in [0, 1] for an (H, W, 3) 8-bit sRGB image.

    0 means grey or darker than `MIN_BRIGHTNESS`; 1 means the ball's chromaticity or beyond.
    """
    pixels = image.astype(np.float64)
    total = pixels.sum(axis=-1)
    chroma = pixels / np.maximum(total, 1.0)[..., None] - _NEUTRAL
    ref = ball_chroma - _NEUTRAL
    score = (chroma @ ref) / float(ref @ ref)
    score[total < MIN_BRIGHTNESS] = 0.0
    result: FloatArray = np.clip(score, 0.0, 1.0)
    return result


def detect_ball(image: ImageU8, config: Config) -> Detection:
    """Detect the ball in an (H, W, 3) 8-bit sRGB image and return its sub-pixel centre.

    Returns `MISSING` when no ball-coloured component has ``detect.min_area_px`` pixels, or when
    the ball reaches the image border.

    Raises
    ------
    ValueError
        If the ball colour is too close to grey, or ``render.background_rgb`` looks like the
        ball (membership above `MAX_BACKGROUND_MEMBERSHIP`).
    """
    chroma = ball_chromaticity(config.ball.color_rgb)
    background = _srgb_chromaticity(config.render.background_rgb)
    ref = chroma - _NEUTRAL
    if float((background - _NEUTRAL) @ ref) / float(ref @ ref) > MAX_BACKGROUND_MEMBERSHIP:
        raise ValueError(
            f"background colour {config.render.background_rgb} is too close to the ball colour"
        )
    weights = membership(image, chroma)
    labels, count = ndimage.label(weights >= MASK_THRESHOLD)
    if count == 0:
        return MISSING
    areas = np.bincount(labels.ravel())[1:]
    best = int(np.argmax(areas))
    area = int(areas[best])
    if area < config.detect.min_area_px:
        return MISSING
    region = ndimage.binary_dilation(labels == best + 1, iterations=EDGE_DILATION_PX)
    if region[[0, -1], :].any() or region[:, [0, -1]].any():
        return MISSING
    w = np.where(region, weights, 0.0)
    rows, cols = np.indices(w.shape)
    total = float(w.sum())
    return Detection(
        found=True,
        u=float((w * cols).sum() / total),
        v=float((w * rows).sum() / total),
        area_px=area,
    )
