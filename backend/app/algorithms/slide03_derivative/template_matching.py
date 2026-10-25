"""Template matching with SSD, correlation, zero-mean correlation and NCC.

Source: Slide Chap03 "Template matching", "Matching with filters" (Methods 0, 1, 2) and NCC.
    SSD:   h[m,n] = sum (g[k,l] - f[m+k, n+l])^2             (minimum = best)
    CORR:  h[m,n] = sum  g[k,l] * f[m+k, n+l]                (maximum = best, biased to bright)
    ZNCC:  zero-mean, divided by the product of norms          (maximum = best, in [-1, 1])
Here f is the search image and g the template. Used as the classical baseline for
locating a face/torso patch to compare against MediaPipe.
Memory note: the sliding-window view is cheap, but the arithmetic is O(H*W*h*w); keep the
search image small (use an ROI).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def match_template(image: np.ndarray, template: np.ndarray, method: str = "zncc") -> np.ndarray:
    """Return a score map of shape (H-h+1, W-w+1). method in {"ssd", "corr", "zncc"}."""
    f = image.astype(np.float64)
    g = template.astype(np.float64)
    windows = sliding_window_view(f, g.shape)  # (H-h+1, W-w+1, h, w)
    if method == "ssd":
        return ((windows - g) ** 2).sum(axis=(-2, -1))
    if method == "corr":
        return (windows * g).sum(axis=(-2, -1))
    if method == "zncc":
        g0 = g - g.mean()
        w0 = windows - windows.mean(axis=(-2, -1), keepdims=True)
        num = (w0 * g0).sum(axis=(-2, -1))
        den = np.sqrt((w0**2).sum(axis=(-2, -1)) * (g0**2).sum()) + 1e-12
        return num / den
    raise ValueError(f"Unknown method: {method}")


def best_match(scores: np.ndarray, method: str) -> tuple[tuple[int, int], float]:
    """Location (x, y) of the top-left corner of the best match and its score."""
    idx = np.argmin(scores) if method == "ssd" else np.argmax(scores)
    y, x = np.unravel_index(idx, scores.shape)
    return (int(x), int(y)), float(scores[y, x])
