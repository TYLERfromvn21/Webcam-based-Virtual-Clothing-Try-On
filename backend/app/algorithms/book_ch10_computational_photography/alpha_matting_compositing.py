"""Alpha compositing, trimaps and alpha refinement.

Source: Szeliski Book, Section 10.4 "Image matting and compositing". The compositing
equation for a foreground F with opacity alpha over a background B is
    C = alpha * F + (1 - alpha) * B
A trimap (definite fg / definite bg / unknown band) restricts where alpha must be estimated.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..book_ch03_image_processing.morphological_operations import dilate, erode


def composite_over(foreground: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    """C = alpha*F + (1-alpha)*B. Colours float; alpha float in [0,1] with shape (H, W)."""
    active = np.asarray(alpha) > 1e-5
    if not active.any():
        return background.copy()
    ys, xs = np.where(active)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    region = np.s_[y0:y1, x0:x1]
    a = np.clip(alpha[region], 0.0, 1.0)[..., None]
    output = background.copy()
    output[region] = foreground[region] * a + background[region] * (1.0 - a)
    return output


def trimap_from_mask(mask: np.ndarray, band_px: int = 6) -> np.ndarray:
    """0 = background, 128 = unknown band around the boundary, 255 = foreground."""
    fg = erode(mask, band_px)
    maybe = dilate(mask, band_px)
    trimap = np.zeros_like(mask)
    trimap[maybe > 0] = 128
    trimap[fg > 0] = 255
    return trimap


def refine_alpha(mask: np.ndarray, band_px: int = 4, sigma: float = 1.5) -> np.ndarray:
    """Soft alpha: blur the hard mask only inside the trimap unknown band."""
    trimap = trimap_from_mask(mask, band_px)
    hard = (mask > 0).astype(np.float32)
    soft = cv2.GaussianBlur(hard, (0, 0), sigma)
    alpha = np.where(trimap == 128, soft, hard)
    return alpha.astype(np.float32)


def feather_alpha(alpha: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-soften an existing float alpha (slide Chap02 Gaussian filtering)."""
    if sigma <= 0:
        return alpha
    return cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), sigma)
