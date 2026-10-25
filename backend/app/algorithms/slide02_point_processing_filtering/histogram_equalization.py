"""Histogram, cumulative histogram, and histogram equalization.

Source: Slide Chap02 "Image Histograms", "Cumulative Histograms  s = T(r)",
"Histogram Equalization". The transfer function T is the normalised cumulative
histogram, which flattens the output histogram.
"""
from __future__ import annotations

import cv2
import numpy as np


def compute_histogram(gray_u8: np.ndarray) -> np.ndarray:
    """256-bin histogram."""
    return np.bincount(gray_u8.ravel(), minlength=256).astype(np.int64)


def cumulative_histogram(hist: np.ndarray) -> np.ndarray:
    """Running sum of the histogram."""
    return np.cumsum(hist)


def equalize_gray(gray_u8: np.ndarray) -> np.ndarray:
    """s = T(r) = round(255 * (cdf(r) - cdf_min) / (N - cdf_min))."""
    hist = compute_histogram(gray_u8)
    cdf = cumulative_histogram(hist)
    nonzero = cdf[cdf > 0]
    cdf_min = nonzero[0] if nonzero.size else 0
    total = gray_u8.size
    if total == cdf_min:
        return gray_u8.copy()
    lut = np.round((cdf - cdf_min) / float(total - cdf_min) * 255.0)
    return np.clip(lut, 0, 255).astype(np.uint8)[gray_u8]


def equalize_luminance_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Equalize only the luma channel so colours are not shifted."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = equalize_gray(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
