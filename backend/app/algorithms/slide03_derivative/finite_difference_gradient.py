"""Finite-difference image derivatives.

Source: Slide Chap03 "Partial derivatives with convolution", "Finite difference filters".
    df/dx ~ f(x + 1, y) - f(x, y)
Also provides the Sobel kernels (slide Chap02 "Other filters").
"""
from __future__ import annotations

import numpy as np

from ..slide02_point_processing_filtering.cross_correlation_convolution import cross_correlate2d

SOBEL_X = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
SOBEL_Y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)


def forward_difference_gradient(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (gx, gy) using f(x+1) - f(x). The last column/row is zero-padded."""
    f = gray.astype(np.float32)
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    gx[:, :-1] = f[:, 1:] - f[:, :-1]
    gy[:-1, :] = f[1:, :] - f[:-1, :]
    return gx, gy


def sobel_gradient(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (gx, gy) of Sobel responses. Note: SOBEL_X/Y are correlation kernels whose
    sign follows the slide convention (positive on the left side of a left-to-right edge)."""
    f = gray.astype(np.float32)
    return cross_correlate2d(f, SOBEL_X), cross_correlate2d(f, SOBEL_Y)
