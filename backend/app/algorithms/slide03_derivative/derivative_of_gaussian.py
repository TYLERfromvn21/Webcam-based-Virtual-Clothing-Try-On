"""Derivative-of-Gaussian (DoG) filters.

Source: Slide Chap03 "Solution: smooth first", "Derivative theorem of convolution":
    d/dx (f * g) = f * (dg/dx)
so smoothing + differentiation collapses into a single convolution with
    dG/dx = -x / sigma^2 * G(x, y),   dG/dy = -y / sigma^2 * G(x, y)
"""
from __future__ import annotations

import math

import numpy as np

from ..slide02_point_processing_filtering.cross_correlation_convolution import convolve2d


def dog_kernels(sigma: float, radius: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (Gx, Gy), the analytic x/y derivatives of a 2D Gaussian."""
    if radius is None:
        radius = max(1, math.ceil(3.0 * sigma))
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    x, y = np.meshgrid(ax, ax)
    g = np.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * math.pi * sigma**2)
    return (-x / sigma**2 * g).astype(np.float32), (-y / sigma**2 * g).astype(np.float32)


def derivative_of_gaussian_gradient(
    gray: np.ndarray, sigma: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """Noise-robust image gradient (gx, gy); positive where intensity increases along +x / +y."""
    gx_kernel, gy_kernel = dog_kernels(sigma)
    f = gray.astype(np.float32)
    return convolve2d(f, gx_kernel), convolve2d(f, gy_kernel)
