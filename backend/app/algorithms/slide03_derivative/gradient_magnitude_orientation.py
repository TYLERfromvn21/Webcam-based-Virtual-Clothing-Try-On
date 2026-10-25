"""Gradient magnitude, orientation and double-threshold edge map.

Source: Slide Chap03 "Image gradient", "Get Orientation at Each Pixel":
    magnitude = sqrt(gx^2 + gy^2),  theta = atan2(-gy, gx)   (y axis pointing up)
Used to find garment boundaries when extracting clothes from an uploaded photo.
"""
from __future__ import annotations

import cv2
import numpy as np


def gradient_magnitude(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Edge strength."""
    return np.hypot(gx, gy)


def gradient_orientation(gx: np.ndarray, gy: np.ndarray, y_up: bool = True) -> np.ndarray:
    """Gradient direction in radians. y_up=True follows the slide (theta = atan2(-gy, gx))."""
    return np.arctan2(-gy if y_up else gy, gx)


def double_threshold_edges(magnitude: np.ndarray, low: float, high: float) -> np.ndarray:
    """Keep weak edges (>= low) only if they connect to a strong edge (>= high).
    Returns a uint8 mask with values 0 or 255."""
    strong = (magnitude >= high).astype(np.uint8)
    weak = (magnitude >= low).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.unique(labels[strong > 0])
    keep = keep[keep != 0]
    return (np.isin(labels, keep).astype(np.uint8)) * 255
