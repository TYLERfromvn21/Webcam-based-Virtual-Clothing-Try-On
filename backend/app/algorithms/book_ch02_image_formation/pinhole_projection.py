"""Pinhole camera projection (3D -> 2D).

Source: Szeliski Book, Section 2.1.5 "3D to 2D projections" and 2.1.4 camera intrinsics.
    x_cam = R X + t,   u = fx * x/z + cx,   v = fy * y/z + cy
Used in phase 3 to render a parametric 3D garment mesh (cylinders around torso/legs).
"""
from __future__ import annotations

import math

import numpy as np


def intrinsics_from_fov(width: int, height: int, horizontal_fov: float) -> np.ndarray:
    """Build a 3x3 K matrix assuming square pixels and a centred principal point."""
    f = (width / 2.0) / math.tan(horizontal_fov / 2.0)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def project_points(
    points_3d: np.ndarray, k: np.ndarray, rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
) -> np.ndarray:
    """Project (N, 3) world points to (N, 2) pixels."""
    r = np.eye(3) if rotation is None else rotation
    t = np.zeros(3) if translation is None else translation
    cam = points_3d @ r.T + t
    uvw = cam @ k.T
    return uvw[:, :2] / uvw[:, 2:3]


def rotation_y(angle: float) -> np.ndarray:
    """Rotation about the vertical axis (body yaw)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
