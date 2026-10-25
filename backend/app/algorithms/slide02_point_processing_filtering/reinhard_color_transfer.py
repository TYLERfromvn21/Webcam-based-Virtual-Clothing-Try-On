"""Reinhard colour transfer in the l-alpha-beta space.

Source: Slide Chap02 "Color Transfer [Reinhard et al., 2001]".
Algorithm: convert both images to l-alpha-beta (decorrelated), then per channel
    out = (src - mean_src) * (std_tgt / std_src) + mean_tgt
and convert back. Used here to adapt garment colours to scene illumination.
All images are RGB float32 in [0, 1].
"""
from __future__ import annotations

import numpy as np

_RGB2LMS = np.array(
    [[0.3811, 0.5783, 0.0402], [0.1967, 0.7244, 0.0782], [0.0241, 0.1288, 0.8444]],
    dtype=np.float32,
)
_LMS2RGB = np.linalg.inv(_RGB2LMS)
_LMS2LAB = np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)]).astype(np.float32) @ np.array(
    [[1, 1, 1], [1, 1, -2], [1, -1, 0]], dtype=np.float32
)
_LAB2LMS = np.linalg.inv(_LMS2LAB)
_EPS = 1e-6


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB -> LMS -> log10 -> l-alpha-beta."""
    lms = rgb @ _RGB2LMS.T
    return np.log10(np.maximum(lms, _EPS)) @ _LMS2LAB.T


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Inverse of rgb_to_lab."""
    lms = np.power(10.0, lab @ _LAB2LMS.T)
    return np.clip(lms @ _LMS2RGB.T, 0.0, 1.0)


def _masked_stats(lab: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    pixels = lab[mask] if mask is not None else lab.reshape(-1, 3)
    if pixels.shape[0] < 2:
        return np.zeros(3, np.float32), np.ones(3, np.float32)
    return pixels.mean(axis=0), pixels.std(axis=0)


def reinhard_transfer(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    source_mask: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
    strength: float = 1.0,
) -> np.ndarray:
    """Give `source` the colour statistics of `target`.

    strength in [0, 1] linearly blends between the original (0) and full transfer (1).
    """
    src_selector = np.asarray(source_mask, dtype=bool) if source_mask is not None else None
    tgt_selector = np.asarray(target_mask, dtype=bool) if target_mask is not None else None
    src_pixels = source_rgb[src_selector] if src_selector is not None else source_rgb.reshape(-1, 3)
    tgt_pixels = target_rgb[tgt_selector] if tgt_selector is not None else target_rgb.reshape(-1, 3)
    src_lab = rgb_to_lab(src_pixels.astype(np.float32))
    tgt_lab = rgb_to_lab(tgt_pixels.astype(np.float32))
    mean_s, std_s = _masked_stats(src_lab, None)
    mean_t, std_t = _masked_stats(tgt_lab, None)
    scale = std_t / np.maximum(std_s, _EPS)
    transferred = (src_lab - mean_s) * scale + mean_t
    blended = (1.0 - strength) * src_lab + strength * transferred
    converted = lab_to_rgb(blended).astype(np.float32)
    if src_selector is None:
        return converted.reshape(source_rgb.shape)
    output = source_rgb.astype(np.float32, copy=True)
    output[src_selector] = converted
    return output
