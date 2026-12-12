"""Distance transform and distance-based soft edges.

Source: Szeliski Book, Section 3.3.3 "Distance transforms".
Each foreground pixel gets its distance to the nearest background pixel. A ramp over the
first few pixels turns a hard mask into an anti-aliased alpha matte.
"""
from __future__ import annotations

import cv2
import numpy as np


def distance_transform(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance from every foreground pixel to the nearest background pixel."""
    return cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)


def feather_from_mask(mask: np.ndarray, width_px: float = 3.0) -> np.ndarray:
    """Soft alpha in [0, 1]: 0 outside, ramping to 1 at `width_px` inside the boundary."""
    dist = distance_transform(mask)
    return np.clip(dist / max(width_px, 1e-6), 0.0, 1.0).astype(np.float32)


def extend_colors(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid texels with the color of the nearest valid pixel."""
    _, labels = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5,
        labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((int(labels.max()) + 1, image.shape[2]), np.uint8)
    colors[labels[valid]] = image[valid]
    return colors[labels]
