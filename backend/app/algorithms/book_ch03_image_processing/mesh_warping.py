"""Mesh / control-point based image warping.

Source: Szeliski Book, Section 3.6.2 "Mesh-based warping" and 3.6.3 "Feature-based morphing".
The dense warp is derived from a smooth interpolant (thin-plate spline, Book 4.1) that is
evaluated on a COARSE grid and bilinearly upsampled, which is far cheaper than evaluating
the spline at every pixel and visually identical for smooth deformations.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..book_ch04_model_fitting.thin_plate_spline import ThinPlateSpline
from .inverse_warping import warp_with_maps


def _lerp_axis(values: np.ndarray, coarse: np.ndarray, full: np.ndarray, axis: int) -> np.ndarray:
    idx = np.clip(np.searchsorted(coarse, full, side="right") - 1, 0, len(coarse) - 2)
    t = (full - coarse[idx]) / (coarse[idx + 1] - coarse[idx])
    shape = [1] * values.ndim
    shape[axis] = -1
    t = t.reshape(shape).astype(np.float32)
    return values.take(idx, axis=axis) * (1 - t) + values.take(idx + 1, axis=axis) * t


def build_dense_maps(
    dst_to_src: Callable[[np.ndarray], np.ndarray], out_shape: tuple[int, int], grid_step: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `dst_to_src` on a coarse grid and upsample to per-pixel (map_x, map_y)."""
    h, w = out_shape
    xs_c = np.unique(np.append(np.arange(0, w, grid_step), w - 1)).astype(np.float64)
    ys_c = np.unique(np.append(np.arange(0, h, grid_step), h - 1)).astype(np.float64)
    gx, gy = np.meshgrid(xs_c, ys_c)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    src = dst_to_src(pts).reshape(len(ys_c), len(xs_c), 2).astype(np.float32)
    full_x, full_y = np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)
    out = [_lerp_axis(_lerp_axis(src[..., c], xs_c, full_x, 1), ys_c, full_y, 0) for c in (0, 1)]
    return out[0], out[1]


def warp_with_control_points(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    out_shape: tuple[int, int],
    grid_step: int = 16,
    regularization: float = 1e-3,
) -> np.ndarray:
    """Warp `image` so that src_points land on dst_points (both (N, 2) pixel coordinates).

    The spline is fitted in the inverse direction (dst -> src) because we use inverse warping.
    """
    tps = ThinPlateSpline(regularization).fit(dst_points, src_points)
    map_x, map_y = build_dense_maps(tps.transform, out_shape, grid_step)
    return warp_with_maps(image, map_x, map_y)
