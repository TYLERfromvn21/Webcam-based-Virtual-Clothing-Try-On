"""Structural similarity (SSIM), single-scale, using Gaussian windows.

Uses the Gaussian kernel from Slide Chap02. SSIM = ((2 mu_x mu_y + C1)(2 s_xy + C2)) /
((mu_x^2 + mu_y^2 + C1)(s_x^2 + s_y^2 + C2)), averaged over the image.
"""
from __future__ import annotations

import cv2
import numpy as np


def ssim(img_a: np.ndarray, img_b: np.ndarray, sigma: float = 1.5) -> float:
    """Mean SSIM of two images (uint8, gray or colour)."""
    a, b = img_a.astype(np.float64), img_b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (0, 0), sigma)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(m.mean())
