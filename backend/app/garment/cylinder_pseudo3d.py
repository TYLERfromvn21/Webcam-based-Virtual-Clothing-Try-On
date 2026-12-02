"""2.5D torso effect: wrap a flat garment texture around a vertical cylinder.

Source: Szeliski Book 2.1 (geometry) + 2.2 (Lambertian shading). A cylinder of radius R seen
from the front maps screen position x = R sin(phi) while texture arc length is s = R phi.
So texture near the silhouette is foreshortened (squeezed). We resample the garment columns
accordingly, then multiply by a Lambertian shading map so the sides darken.

The column resampling does not depend on yaw, so it is split out (`wrap_columns`) and can be
cached per garment; only the shading (`shade_wrapped`) depends on the current yaw.
"""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch02_image_formation.lambertian_shading import shading_map
from ..algorithms.book_ch03_image_processing.inverse_warping import warp_with_maps


def cylinder_column_map(width: int, half_angle: float) -> np.ndarray:
    """For each output column return the SOURCE column (pixels) that lands there.

    out column u in [-1, 1] -> phi = asin(u * sin(half_angle)) -> texture t = phi / half_angle.
    """
    u = np.linspace(-1.0, 1.0, width)
    phi = np.arcsin(np.clip(u * np.sin(half_angle), -1.0, 1.0))
    t = phi / half_angle
    return ((t + 1.0) * 0.5 * (width - 1)).astype(np.float32)


def wrap_columns(garment_bgra: np.ndarray, half_angle_deg: float = 55.0) -> np.ndarray:
    """Yaw-independent part: foreshorten the columns. Returns float32 BGRA (cache per garment)."""
    h, w = garment_bgra.shape[:2]
    cols = cylinder_column_map(w, np.deg2rad(half_angle_deg))
    map_x = np.tile(cols[None, :], (h, 1))
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    return warp_with_maps(garment_bgra, map_x, map_y).astype(np.float32)


def shade_wrapped(
    wrapped: np.ndarray, yaw: float = 0.0, shading_strength: float = 0.6
) -> np.ndarray:
    """Apply Lambertian shading to a wrapped texture. Does not modify `wrapped`.

    shading_map() is constant down each column, so one row is enough: the per-pixel factor
    (1 - strength) + strength * shade of lambertian_shading.apply_shading becomes a
    per-column vector, which avoids building a full (H, W) shading image.
    """
    h, w = wrapped.shape[:2]
    row = shading_map(w, 1, yaw=yaw)[0]
    factor = ((1.0 - shading_strength) + shading_strength * row).astype(np.float32)
    out = wrapped.copy()
    out[..., :3] *= factor[None, :, None]
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def apply_cylinder_effect(
    garment_bgra: np.ndarray,
    yaw: float = 0.0,
    half_angle_deg: float = 55.0,
    shading_strength: float = 0.6,
) -> np.ndarray:
    """Return a new BGRA image with foreshortened columns and Lambertian shading."""
    return shade_wrapped(wrap_columns(garment_bgra, half_angle_deg), yaw, shading_strength)