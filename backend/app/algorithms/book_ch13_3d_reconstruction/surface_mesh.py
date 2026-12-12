"""Triangle strips for parametric surfaces (Szeliski 13.3, 13.6.4)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass
class SurfaceMesh:
    vertices: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    faces: np.ndarray


@lru_cache(maxsize=16)
def tube_faces(rings: int, sides: int) -> np.ndarray:
    row, col = np.mgrid[:rings - 1, :sides]
    a = (row * (sides + 1) + col).ravel()
    b = a + sides + 1
    return np.stack((np.column_stack((a, b, a + 1)),
                     np.column_stack((a + 1, b, b + 1))), axis=1).reshape(-1, 3)


def elliptical_surface(
    centers: np.ndarray, across: np.ndarray, front: np.ndarray,
    radii: np.ndarray, v: np.ndarray, sides: int = 16,
    ring_offset: np.ndarray | None = None,
) -> SurfaceMesh:
    """Connect elliptical cross-sections, duplicating the UV seam behind the body."""
    u = np.linspace(0., 1., sides + 1)
    theta = 2 * np.pi * (u - 0.5)
    x = np.sin(theta)[None, :, None] * across[:, None, :]
    z = np.cos(theta)[None, :, None] * front[:, None, :]
    rx, rz = radii[:, 0, None, None], radii[:, 1, None, None]
    vertices = centers[:, None, :] + rx * x + rz * z
    if ring_offset is not None:
        vertices[0] += ring_offset
    normals = x / rx + z / rz
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    uv = np.stack(np.meshgrid(u, v), axis=-1)
    return SurfaceMesh(vertices.reshape(-1, 3), normals.reshape(-1, 3),
                       uv.reshape(-1, 2), tube_faces(len(centers), sides))
