"""2.5D torso effect: wrap a flat garment texture around a vertical cylinder.

Source: Szeliski Book 2.1 (geometry) + 2.2 (Lambertian shading). A cylinder of radius R seen
from the front maps screen position x = R sin(phi) while texture arc length is s = R phi.
So texture near the silhouette is foreshortened (squeezed). We resample the garment columns
accordingly, then multiply by a Lambertian shading map so the sides darken.
"""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch02_image_formation.lambertian_shading import apply_shading, shading_map
from ..algorithms.book_ch03_image_processing.inverse_warping import warp_with_maps


def cylinder_column_map(width: int, half_angle: float) -> np.ndarray:
    """For each output column return the SOURCE column (pixels) that lands there.

    out column u in [-1, 1] -> phi = asin(u * sin(half_angle)) -> texture t = phi / half_angle.
    """
    u = np.linspace(-1.0, 1.0, width)
    phi = np.arcsin(np.clip(u * np.sin(half_angle), -1.0, 1.0))
    t = phi / half_angle
    return ((t + 1.0) * 0.5 * (width - 1)).astype(np.float32)


def apply_cylinder_effect(
    garment_bgra: np.ndarray,
    yaw: float = 0.0,
    half_angle_deg: float = 55.0,
    shading_strength: float = 0.6,
) -> np.ndarray:
    """Return a new BGRA image with foreshortened columns and Lambertian shading."""
    h, w = garment_bgra.shape[:2]
    cols = cylinder_column_map(w, np.deg2rad(half_angle_deg))
    map_x = np.tile(cols[None, :], (h, 1))
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    wrapped = warp_with_maps(garment_bgra, map_x, map_y).astype(np.float32)
    shade = shading_map(w, h, yaw=yaw)
    wrapped[..., :3] = apply_shading(wrapped[..., :3], shade, shading_strength)
    return np.clip(wrapped, 0, 255).astype(np.uint8)
