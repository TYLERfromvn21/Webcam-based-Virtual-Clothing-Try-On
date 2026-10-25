"""Lambertian shading on a cylinder (2.5D body volume).

Source: Szeliski Book, Section 2.2 "Photometric image formation" (diffuse/Lambertian
reflection: intensity ~ max(0, n . l)).
The torso is approximated by a vertical cylinder. For image column u in [0, 1] the surface
normal is n = (sin(phi), 0, cos(phi)) with phi spanning [-half_angle, +half_angle] and
offset by the body yaw. Darker sides make a flat garment look like it wraps the body.
"""
from __future__ import annotations

import numpy as np

DEFAULT_LIGHT = (-0.35, -0.25, 0.90)  # from upper-left, towards the viewer


def lambert_intensity(normals: np.ndarray, light: tuple[float, float, float]) -> np.ndarray:
    """max(0, n . l) for an (..., 3) normal array and a light vector."""
    l = np.asarray(light, dtype=np.float64)
    l = l / np.linalg.norm(l)
    return np.clip(normals @ l, 0.0, 1.0)


def cylinder_normals(width: int, yaw: float = 0.0, half_angle: float = np.deg2rad(75)) -> np.ndarray:
    """Per-column unit normals, shape (width, 3)."""
    u = np.linspace(-1.0, 1.0, width)
    phi = u * half_angle + yaw
    return np.stack([np.sin(phi), np.zeros_like(phi), np.cos(phi)], axis=1)


def shading_map(
    width: int,
    height: int,
    yaw: float = 0.0,
    light: tuple[float, float, float] = DEFAULT_LIGHT,
    ambient: float = 0.55,
) -> np.ndarray:
    """(height, width) multiplier in (0, 1], normalised so the brightest column is 1."""
    lam = lambert_intensity(cylinder_normals(width, yaw), light)
    shade = ambient + (1.0 - ambient) * lam
    shade = shade / max(shade.max(), 1e-6)
    return np.tile(shade[None, :], (height, 1)).astype(np.float32)


def apply_shading(rgb: np.ndarray, shade: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Multiply colour by the shading map; strength blends between no shading (0) and full (1)."""
    factor = (1.0 - strength) + strength * shade
    return rgb * factor[..., None]
