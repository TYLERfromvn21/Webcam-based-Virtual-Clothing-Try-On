"""Log and negative point operators.

Source: Slide Chap02 "Basic Point Processing", "Negative", "Log".
    negative:  s = 1 - r
    log:       s = c * log(1 + r)   (expands dark values, compresses bright ones)
"""
from __future__ import annotations

import numpy as np


def negative(image_u8: np.ndarray) -> np.ndarray:
    """s = 255 - r for uint8 images."""
    return 255 - image_u8


def log_transform(image_u8: np.ndarray) -> np.ndarray:
    """s = c * log(1 + r) with c chosen so the output spans the full 0..255 range."""
    r = image_u8.astype(np.float32)
    c = 255.0 / np.log1p(255.0)
    return np.clip(c * np.log1p(r), 0, 255).astype(np.uint8)
