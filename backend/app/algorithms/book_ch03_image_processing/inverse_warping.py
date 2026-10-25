"""Inverse warping with bilinear interpolation.

Source: Szeliski Book, Section 3.6 "Geometric transformations" (3.6.1 forward vs inverse
warping). Inverse warping: for every OUTPUT pixel find where it comes from in the SOURCE,
sample there. This avoids holes that forward warping leaves behind.
"""
from __future__ import annotations

import cv2
import numpy as np


def bilinear_sample(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Reference bilinear sampler. Out-of-range samples become 0. Output shape = map shape."""
    h, w = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int64)
    y0 = np.floor(map_y).astype(np.int64)
    fx = (map_x - x0).astype(np.float32)
    fy = (map_y - y0).astype(np.float32)

    def fetch(xi: np.ndarray, yi: np.ndarray) -> np.ndarray:
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        out = image[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.float32)
        out[~valid] = 0
        return out

    def expand(a: np.ndarray) -> np.ndarray:
        return a[..., None] if image.ndim == 3 else a

    top = fetch(x0, y0) * expand(1 - fx) + fetch(x0 + 1, y0) * expand(fx)
    bottom = fetch(x0, y0 + 1) * expand(1 - fx) + fetch(x0 + 1, y0 + 1) * expand(fx)
    return top * expand(1 - fy) + bottom * expand(fy)


def warp_with_maps(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Fast version using OpenCV. Transparent (0) outside the source, which keeps RGBA clean."""
    return cv2.remap(
        image, map_x.astype(np.float32), map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def warp_homography_inverse(
    image: np.ndarray, h_src_to_dst: np.ndarray, out_shape: tuple[int, int]
) -> np.ndarray:
    """Warp `image` by a homography using inverse mapping into an (H, W) output."""
    out_h, out_w = out_shape
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size, np.float32)], axis=0)
    src = np.linalg.inv(h_src_to_dst) @ pts
    map_x = (src[0] / src[2]).reshape(out_h, out_w)
    map_y = (src[1] / src[2]).reshape(out_h, out_w)
    return warp_with_maps(image, map_x, map_y)
