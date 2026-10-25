"""Power-law (gamma) transformation.

Source: Slide Chap02 "Power-law transformations":  s = c * r ** gamma, r in [0, 1].
Used to brighten/darken the garment so it matches the scene exposure.
"""
from __future__ import annotations

import numpy as np


def power_law(image: np.ndarray, gamma: float, c: float = 1.0) -> np.ndarray:
    """Apply s = c * r^gamma. Accepts uint8 (0..255) or float (0..1); dtype is preserved."""
    if image.dtype == np.uint8:
        r = image.astype(np.float32) / 255.0
        s = np.clip(c * np.power(r, gamma), 0.0, 1.0)
        return np.round(s * 255.0).astype(np.uint8)
    return np.clip(c * np.power(np.clip(image, 0.0, 1.0), gamma), 0.0, 1.0).astype(image.dtype)


def build_gamma_lut(gamma: float, c: float = 1.0) -> np.ndarray:
    """256-entry uint8 look-up table, much faster than per-frame pow() for video."""
    r = np.arange(256, dtype=np.float32) / 255.0
    return np.round(np.clip(c * np.power(r, gamma), 0, 1) * 255).astype(np.uint8)


def apply_lut(image_u8: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a 256-entry LUT to a uint8 image (any number of channels)."""
    return lut[image_u8]
