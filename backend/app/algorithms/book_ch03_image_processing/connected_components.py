"""Connected components analysis.

Source: Szeliski Book, Section 3.3.3 "Connected components".
Keeps only the largest blob of a binary mask (the garment) and fills internal holes.
"""
from __future__ import annotations

import cv2
import numpy as np


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a 0/255 mask containing only the biggest 8-connected foreground blob."""
    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == largest).astype(np.uint8)) * 255


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop foreground blobs smaller than `min_area` pixels."""
    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return (np.isin(labels, keep).astype(np.uint8)) * 255


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that do not touch the image border."""
    inv = (mask == 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(inv, connectivity=4)
    border_labels = np.unique(
        np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    )
    holes = ~np.isin(labels, border_labels) & (inv > 0)
    out = mask.copy()
    out[holes] = 255
    return out
