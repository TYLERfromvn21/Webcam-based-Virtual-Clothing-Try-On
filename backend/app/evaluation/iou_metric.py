"""Intersection over Union for masks (used to score garment extraction)."""
from __future__ import annotations

import numpy as np


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """IoU = |A and B| / |A or B| for boolean-like masks. Empty vs empty returns 1.0."""
    a, b = pred > 0, truth > 0
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)
