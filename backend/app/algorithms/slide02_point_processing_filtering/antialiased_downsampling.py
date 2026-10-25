"""Anti-aliased down-sampling.

Source: Slide Chap02 "Sampling and Reconstruction", "Undersampling", "Aliasing",
"Antialiasing", "Preventing aliasing": remove high frequencies with a low-pass (Gaussian)
filter BEFORE dropping samples, otherwise high frequencies masquerade as low ones.
"""
from __future__ import annotations

import cv2
import numpy as np

from .cross_correlation_convolution import separable_convolve
from .gaussian_kernel import gaussian_kernel_1d


def gaussian_blur(image: np.ndarray, sigma: float, fast: bool = True) -> np.ndarray:
    """Gaussian low-pass filter. fast=True uses OpenCV, otherwise the reference code."""
    if fast:
        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    k = gaussian_kernel_1d(sigma)
    return separable_convolve(image, k, k)


def downsample(image: np.ndarray, factor: int, sigma: float | None = None, fast: bool = True):
    """Low-pass then keep every `factor`-th pixel. sigma defaults to 0.5 * factor."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return image.copy()
    s = sigma if sigma is not None else 0.5 * factor
    blurred = gaussian_blur(image, s, fast=fast)
    return blurred[::factor, ::factor]


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """Shrink to `width` keeping aspect ratio. INTER_AREA averages source pixels (a box
    low-pass filter), which is the anti-aliased choice for shrinking."""
    h, w = image.shape[:2]
    if w <= width:
        return image
    new_h = int(round(h * width / w))
    return cv2.resize(image, (width, new_h), interpolation=cv2.INTER_AREA)
