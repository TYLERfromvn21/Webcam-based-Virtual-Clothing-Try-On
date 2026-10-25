"""Gaussian/Laplacian pyramids and multi-band blending.

Source: Szeliski Book, Section 3.5 "Pyramids and wavelets", 3.5.5 "Application: Image
blending" (Burt & Adelson). Low frequencies are blended over a wide transition, high
frequencies over a narrow one, which hides seams between garment and body.
"""
from __future__ import annotations

import cv2
import numpy as np


def gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """[G0, G1, ..., G_levels], each level low-passed and halved."""
    pyr = [image.astype(np.float32)]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def laplacian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    """Band-pass levels L_i = G_i - up(G_{i+1}), plus the final low-pass residual."""
    g = gaussian_pyramid(image, levels)
    lap = []
    for i in range(levels):
        size = (g[i].shape[1], g[i].shape[0])
        lap.append(g[i] - cv2.pyrUp(g[i + 1], dstsize=size))
    lap.append(g[-1])
    return lap


def collapse_pyramid(lap: list[np.ndarray]) -> np.ndarray:
    """Reconstruct the image from its Laplacian pyramid."""
    img = lap[-1]
    for level in reversed(lap[:-1]):
        img = cv2.pyrUp(img, dstsize=(level.shape[1], level.shape[0])) + level
    return img


def laplacian_blend(
    foreground: np.ndarray, background: np.ndarray, mask: np.ndarray, levels: int = 4
) -> np.ndarray:
    """Blend two float images with a float mask (1 = foreground) in each frequency band."""
    levels = int(max(1, min(levels, np.log2(min(mask.shape[:2])) - 2)))
    lap_f = laplacian_pyramid(foreground, levels)
    lap_b = laplacian_pyramid(background, levels)
    gm = gaussian_pyramid(mask.astype(np.float32), levels)
    blended = []
    for lf, lb, m in zip(lap_f, lap_b, gm):
        m3 = m[..., None] if lf.ndim == 3 else m
        blended.append(lf * m3 + lb * (1.0 - m3))
    return collapse_pyramid(blended)
