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
    dst_to_src: Callable[[np.ndarray], np.ndarray],
    out_shape: tuple[int, int],
    grid_step: int = 16,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `dst_to_src` on a coarse grid and upsample to per-pixel (map_x, map_y).

    When `roi` is given, return maps only for that output rectangle while retaining the
    full-image sampling grid, so the ROI maps are identical to the corresponding full maps.
    """
    h, w = out_shape
    if grid_step < 1:
        raise ValueError("grid_step must be a positive integer")
    x0, y0, x1, y1 = roi or (0, 0, w, h)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("roi must be a non-empty rectangle inside out_shape")

    def grid(length: int, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        full = np.unique(np.append(np.arange(0, length, grid_step), length - 1)).astype(np.float64)
        first = max(int(np.searchsorted(full, start, side="right")) - 1, 0)
        last = min(int(np.searchsorted(full, stop - 1, side="right")), len(full) - 1)
        return full[first:last + 1], np.arange(start, stop, dtype=np.float64)

    xs_c, full_x = grid(w, x0, x1)
    ys_c, full_y = grid(h, y0, y1)
    gx, gy = np.meshgrid(xs_c, ys_c)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    src = dst_to_src(pts).reshape(len(ys_c), len(xs_c), 2).astype(np.float32)
    out = [_lerp_axis(_lerp_axis(src[..., c], xs_c, full_x, 1), ys_c, full_y, 0) for c in (0, 1)]
    return out[0], out[1]


def warp_with_control_points(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    out_shape: tuple[int, int],
    grid_step: int = 16,
    regularization: float = 1e-3,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Warp `image` so that src_points land on dst_points (both (N, 2) pixel coordinates).

    The spline is fitted in the inverse direction (dst -> src) because we use inverse warping.

    `roi` = (x0, y0, x1, y1) in output pixels. When given, only that rectangle is warped
    (the cost scales with its area) and the rest of the output is zero. The result still
    has the full `out_shape`, and pixels inside the ROI match the full warp.
    """
    tps = ThinPlateSpline(regularization).fit(dst_points, src_points)
    if roi is None:
        map_x, map_y = build_dense_maps(tps.transform, out_shape, grid_step)
        return warp_with_maps(image, map_x, map_y)

    x0, y0, x1, y1 = roi
    map_x, map_y = build_dense_maps(tps.transform, out_shape, grid_step, roi)
    patch = warp_with_maps(image, map_x, map_y)
    out = np.zeros(tuple(out_shape) + patch.shape[2:], dtype=patch.dtype)
    out[y0:y1, x0:x1] = patch
    return out