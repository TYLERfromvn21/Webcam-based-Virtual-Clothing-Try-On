"""Histogram matching (specification).

Source: Slide Chap02 "Cumulative Histograms" - map the source CDF onto a reference CDF:
    s = T_ref^{-1}( T_src(r) )
Used to make garment tones follow the scene's tonal distribution.
"""
from __future__ import annotations

import numpy as np


def _cdf(channel_u8: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    values = channel_u8[mask] if mask is not None else channel_u8.ravel()
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    return cdf / max(cdf[-1], 1.0)


def match_histogram(
    source_u8: np.ndarray,
    reference_u8: np.ndarray,
    source_mask: np.ndarray | None = None,
    reference_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Per-channel histogram matching of `source` to `reference` (both uint8)."""
    if source_u8.ndim == 2:
        source_u8 = source_u8[..., None]
        reference_u8 = reference_u8[..., None]
        squeeze = True
    else:
        squeeze = False
    out = np.empty_like(source_u8)
    levels = np.arange(256)
    for c in range(source_u8.shape[2]):
        src_cdf = _cdf(source_u8[..., c], source_mask)
        ref_cdf = _cdf(reference_u8[..., c], reference_mask)
        lut = np.interp(src_cdf, ref_cdf, levels)
        out[..., c] = np.round(lut).astype(np.uint8)[source_u8[..., c]]
    return out[..., 0] if squeeze else out
