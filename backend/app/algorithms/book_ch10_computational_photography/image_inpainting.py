"""Hole filling by inpainting.

Source: Szeliski Book, Section 10.5 "Texture analysis and synthesis" (inpainting as
constrained texture synthesis) and Slide Chap01 "Context-aware Fill / Smart Erase".
When the person's arm covers part of the shirt in the source photo, those pixels are
unknown; they are filled from surrounding garment colours.
"""
from __future__ import annotations

import cv2
import numpy as np


def inpaint_missing(
    image_bgr: np.ndarray, missing_mask: np.ndarray, radius: int = 5, method: str = "telea"
) -> np.ndarray:
    """Fill pixels where `missing_mask` > 0. method: 'telea' (fast marching) or 'ns'."""
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(image_bgr, (missing_mask > 0).astype(np.uint8) * 255, radius, flag)
