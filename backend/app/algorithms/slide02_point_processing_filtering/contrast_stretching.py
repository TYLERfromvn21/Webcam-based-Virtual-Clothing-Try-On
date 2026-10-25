"""Contrast stretching.

Source: Slide Chap02 "Contrast Stretching" (linear map of [r_min, r_max] to [0, 255]).
Percentile clipping makes the stretch robust to outlier pixels.
"""
from __future__ import annotations

import numpy as np


def contrast_stretch(
    image_u8: np.ndarray, low_percentile: float = 2.0, high_percentile: float = 98.0
) -> np.ndarray:
    """Linearly map [p_low, p_high] to [0, 255], clipping the tails."""
    lo, hi = np.percentile(image_u8, [low_percentile, high_percentile])
    if hi <= lo:
        return image_u8.copy()
    out = (image_u8.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def piecewise_linear(image_u8: np.ndarray, r1: int, s1: int, r2: int, s2: int) -> np.ndarray:
    """Classic three-segment contrast curve through (0,0), (r1,s1), (r2,s2), (255,255)."""
    xp = [0, r1, r2, 255]
    fp = [0, s1, s2, 255]
    lut = np.interp(np.arange(256), xp, fp).astype(np.uint8)
    return lut[image_u8]
