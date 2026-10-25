"""Binary morphology: erosion, dilation, opening, closing.

Source: Szeliski Book, Section 3.3.1 "Non-linear filtering" / morphology.
Opening (erode then dilate) removes small specks; closing (dilate then erode) fills small
holes. Used to clean the garment mask produced by GrabCut.
"""
from __future__ import annotations

import cv2
import numpy as np


def structuring_element(radius: int, shape: str = "ellipse") -> np.ndarray:
    """Disk (ellipse) or square structuring element with the given radius."""
    size = 2 * radius + 1
    kind = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT}[shape]
    return cv2.getStructuringElement(kind, (size, size))


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.erode(mask, structuring_element(radius))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.dilate(mask, structuring_element(radius))


def opening(mask: np.ndarray, radius: int) -> np.ndarray:
    return dilate(erode(mask, radius), radius)


def closing(mask: np.ndarray, radius: int) -> np.ndarray:
    return erode(dilate(mask, radius), radius)


def clean_mask(mask: np.ndarray, open_radius: int = 2, close_radius: int = 5) -> np.ndarray:
    """Opening then closing; input/output uint8 with values 0 or 255."""
    return closing(opening(mask, open_radius), close_radius)
