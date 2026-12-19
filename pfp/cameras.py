"""Calibrated pinhole cameras in the OpenCV convention.

Camera frame: x right, y down, z forward (optical axis). Extrinsics map world to camera,
``x_cam = R @ x_world + t``. Pixel coordinates are continuous with pixel centres at integer
values: pixel (0, 0) is centred on (0.0, 0.0) and the image spans [-0.5, W - 0.5] x
[-0.5, H - 0.5]. No lens distortion.

The Mitsuba sensor is built from the same config values. Its film position (x, y) in [0, 1]^2
maps to our pixels as ``u = x * W - 0.5``, ``v = y * H - 0.5`` (no axis flip); the camera
consistency test (``tests/test_cameras.py``) checks this mapping against Mitsuba's own rays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from pfp.config import CameraConfig

FloatArray = npt.NDArray[np.float64]


def _unit(v: FloatArray) -> FloatArray:
    """Return ``v`` scaled to unit length."""
    return v / np.linalg.norm(v)


def _frozen(a: npt.ArrayLike) -> FloatArray:
    """Return a read-only float64 copy of ``a``."""
    out = np.array(a, dtype=np.float64)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class Camera:
    """A calibrated pinhole camera: intrinsics, world-to-camera pose and image size.

    Build one with `Camera.from_config`. Arrays are read-only.
    """

    name: str
    K: FloatArray  #: (3, 3) intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], pixels
    R: FloatArray  #: (3, 3) rotation world -> camera; rows are the camera axes in world frame
    t: FloatArray  #: (3,) translation world -> camera, m
    W: int  #: image width, pixels
    H: int  #: image height, pixels

    def __post_init__(self) -> None:
        """Store read-only float64 copies of the arrays and check their shapes."""
        for field, shape in (("K", (3, 3)), ("R", (3, 3)), ("t", (3,))):
            value = _frozen(getattr(self, field))
            if value.shape != shape:
                raise ValueError(f"Camera.{field} must have shape {shape}, got {value.shape}")
            object.__setattr__(self, field, value)

    @classmethod
    def from_config(cls, cfg: CameraConfig, resolution: tuple[int, int]) -> Camera:
        """Derive K, R, t from position, look-at target, up vector and horizontal FOV.

        ``fx = fy = (W / 2) / tan(fov_x / 2)`` so the full image width spans ``fov_deg``;
        the principal point is the image centre ``((W - 1) / 2, (H - 1) / 2)``.
        """
        width, height = resolution
        position = np.asarray(cfg.position, dtype=np.float64)
        forward = _unit(np.asarray(cfg.look_at, dtype=np.float64) - position)
        right = _unit(np.cross(forward, np.asarray(cfg.up, dtype=np.float64)))
        down = np.cross(forward, right)
        R = np.stack([right, down, forward])
        f = (width / 2.0) / math.tan(math.radians(cfg.fov_deg) / 2.0)
        K = [[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]]
        return cls(name=cfg.name, K=np.array(K), R=R, t=-R @ position, W=width, H=height)

    @property
    def P(self) -> FloatArray:
        """(3, 4) projection matrix ``K [R | t]`` mapping homogeneous world points to pixels."""
        return self.K @ np.column_stack([self.R, self.t])

    @property
    def center(self) -> FloatArray:
        """(3,) optical centre in the world frame, m."""
        return -self.R.T @ self.t

    def to_camera(self, points_world: npt.ArrayLike) -> FloatArray:
        """Transform (N, 3) world points (m) to the camera frame (m)."""
        pts = np.atleast_2d(np.asarray(points_world, dtype=np.float64))
        return pts @ self.R.T + self.t

    def project(self, points_world: npt.ArrayLike) -> FloatArray:
        """Project (N, 3) world points (m) to (N, 2) pixel coordinates (u, v).

        Points on or behind the camera plane (z_cam <= 0) give NaN.
        """
        cam = self.to_camera(points_world)
        z = cam[:, 2:3]
        in_front = z > 0
        uv1 = (cam @ self.K.T) / np.where(in_front, z, 1.0)
        return np.where(in_front, uv1[:, :2], np.nan)

    def ray_directions(self, pixels: npt.ArrayLike) -> FloatArray:
        """Return (N, 3) unit viewing directions in the world frame for (N, 2) pixels (u, v)."""
        uv = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
        homogeneous = np.column_stack([uv, np.ones(len(uv))])
        d_cam = np.linalg.solve(self.K, homogeneous.T).T
        d_world = d_cam @ self.R
        return d_world / np.linalg.norm(d_world, axis=1, keepdims=True)


MAX_SEED = 2**32 - 1  # Mitsuba samplers take 32-bit unsigned seeds


def _mitsuba() -> Any:
    """Import Mitsuba and return the module, checking that a variant is set.

    Raises
    ------
    RuntimeError
        If no Mitsuba variant is set.
    """
    import mitsuba as mi

    if mi.variant() is None:
        raise RuntimeError("no Mitsuba variant is set")
    return mi


def pixel_to_film(pixels: npt.ArrayLike, resolution: tuple[int, int]) -> FloatArray:
    """Map (N, 2) pixel coordinates (u, v) to Mitsuba normalised film positions in [0, 1]^2."""
    width, height = resolution
    uv = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    return (uv + 0.5) / np.array([width, height], dtype=np.float64)


def to_mitsuba_sensor_dict(
    cfg: CameraConfig, resolution: tuple[int, int], *, spp: int = 1, seed: int = 0
) -> dict[str, Any]:
    """Build a Mitsuba ``perspective`` sensor dict from the same values as `Camera.from_config`.

    The film is linear RGBA with a box filter, so each pixel integrates over its own square;
    alpha is geometry coverage when the integrator hides emitters. ``seed`` must fit in 32 bits.

    Raises
    ------
    RuntimeError
        If no Mitsuba variant is set.
    ValueError
        If ``seed`` is outside [0, 2**32 - 1].
    """
    mi = _mitsuba()
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in [0, {MAX_SEED}], got {seed}")
    width, height = resolution
    to_world = mi.ScalarTransform4f().look_at(
        origin=list(cfg.position), target=list(cfg.look_at), up=list(cfg.up)
    )
    return {
        "type": "perspective",
        "fov": cfg.fov_deg,
        "fov_axis": "x",
        "to_world": to_world,
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": height,
            "rfilter": {"type": "box"},
            "pixel_format": "rgba",
        },
        "sampler": {"type": "independent", "sample_count": spp, "seed": seed},
    }


def mitsuba_ray_directions(
    cfg: CameraConfig, resolution: tuple[int, int], pixels: npt.ArrayLike
) -> FloatArray:
    """Return (N, 3) unit world directions of the rays Mitsuba traces through (N, 2) pixels.

    Raises
    ------
    RuntimeError
        If no Mitsuba variant is set.
    """
    mi = _mitsuba()
    sensor = mi.load_dict(to_mitsuba_sensor_dict(cfg, resolution))
    film = pixel_to_film(pixels, resolution)
    centre = mi.Point2f(0.5, 0.5)
    if mi.variant().startswith("scalar"):
        rays = [sensor.sample_ray(0.0, 0.5, mi.Point2f(x, y), centre)[0] for x, y in film]
        dirs = np.array([[r.d.x, r.d.y, r.d.z] for r in rays], dtype=np.float64)
    else:
        ray, _ = sensor.sample_ray(0.0, 0.5, mi.Point2f(film[:, 0], film[:, 1]), centre)
        dirs = np.column_stack([np.array(c, dtype=np.float64) for c in (ray.d.x, ray.d.y, ray.d.z)])
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def camera_consistency_error(
    cfg: CameraConfig, resolution: tuple[int, int], grid: int = 9
) -> float:
    """Largest angle (rad) between our and Mitsuba's ray through a grid x grid set of pixels.

    The grid spans the whole image, edges included.

    Raises
    ------
    RuntimeError
        If no Mitsuba variant is set.
    """
    width, height = resolution
    us, vs = np.meshgrid(
        np.linspace(-0.5, width - 0.5, grid), np.linspace(-0.5, height - 0.5, grid)
    )
    pixels = np.column_stack([us.ravel(), vs.ravel()])
    ours = Camera.from_config(cfg, resolution).ray_directions(pixels)
    theirs = mitsuba_ray_directions(cfg, resolution, pixels)
    cross = np.linalg.norm(np.cross(ours, theirs), axis=1)
    return float(np.max(np.arctan2(cross, np.sum(ours * theirs, axis=1))))
