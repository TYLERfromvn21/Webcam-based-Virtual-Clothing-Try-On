"""2D cross-correlation, convolution and border handling (reference implementation).

Source: Slide Chap02 "Cross-correlation", "Image filtering", "Cross-correlation vs.
Convolution", "Convolution is nice!".
    cross-correlation: g[m, n] = sum_{k,l} h[k, l] * f[m + k, n + l]
    convolution:       the same with the kernel flipped horizontally AND vertically.
Border modes (slide Chap03 "Practical matters"): zero (clip), wrap, replicate (copy edge),
reflect. Output has the same size as the input ("same").
This is a clear reference implementation; the pipeline calls OpenCV for speed.
"""
from __future__ import annotations

import numpy as np

_PAD_MODES = {"zero": "constant", "wrap": "wrap", "replicate": "edge", "reflect": "reflect"}


def _correlate_single(channel: np.ndarray, kernel: np.ndarray, border: str) -> np.ndarray:
    kh, kw = kernel.shape
    pad_top, pad_left = kh // 2, kw // 2
    pad_bottom, pad_right = kh - 1 - pad_top, kw - 1 - pad_left
    padded = np.pad(
        channel, ((pad_top, pad_bottom), (pad_left, pad_right)), mode=_PAD_MODES[border]
    )
    h, w = channel.shape
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i : i + h, j : j + w]
    return out


def cross_correlate2d(image: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Cross-correlate a 2D or HxWxC image with a 2D kernel."""
    img = image.astype(np.float32)
    ker = kernel.astype(np.float32)
    if img.ndim == 2:
        return _correlate_single(img, ker, border)
    return np.stack(
        [_correlate_single(img[..., c], ker, border) for c in range(img.shape[2])], axis=-1
    )


def convolve2d(image: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """Convolution = cross-correlation with the kernel flipped in both axes."""
    return cross_correlate2d(image, kernel[::-1, ::-1], border)


def separable_convolve(
    image: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray, border: str = "reflect"
) -> np.ndarray:
    """Apply a separable filter as two 1D passes (O(2k) instead of O(k^2) per pixel)."""
    horizontal = convolve2d(image, kernel_x.reshape(1, -1), border)
    return convolve2d(horizontal, kernel_y.reshape(-1, 1), border)
