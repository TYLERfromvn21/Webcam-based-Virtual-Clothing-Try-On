"""Gaussian kernels.

Source: Slide Chap02 "Gaussian filtering", "Gaussian Kernel", "Choosing kernel width".
    G(x, y) = 1 / (2 pi sigma^2) * exp(-(x^2 + y^2) / (2 sigma^2))
Rule of thumb from the slides: kernel half-width ~ 3 sigma. Kernels sum to one so
constant regions are unchanged.
"""
from __future__ import annotations

import math

import numpy as np


def gaussian_kernel_1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Normalised 1D Gaussian. radius defaults to ceil(3 * sigma)."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if radius is None:
        radius = max(1, math.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2.0 * sigma**2))
    return (k / k.sum()).astype(np.float32)


def gaussian_kernel_2d(sigma: float, radius: int | None = None) -> np.ndarray:
    """2D Gaussian as the outer product of two 1D kernels (the filter is separable)."""
    k = gaussian_kernel_1d(sigma, radius)
    return np.outer(k, k).astype(np.float32)
