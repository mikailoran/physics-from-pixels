"""Calibrated pinhole cameras in the OpenCV convention.

Camera frame: x right, y down, z forward (optical axis). Extrinsics map world to camera,
``x_cam = R @ x_world + t``. Pixel coordinates are continuous with pixel centres at integer
values: pixel (0, 0) is centred on (0.0, 0.0) and the image spans [-0.5, W - 0.5] x
[-0.5, H - 0.5]. No lens distortion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
