"""Region proposals and skin detection used to seed garment extraction.

Source: Slide Chap01 (colour image = R, G, B planes; colour spaces) and Szeliski Book 2.3.2
(colour). Skin is detected by thresholding Cr/Cb in YCrCb, where skin chroma is compact.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.morphological_operations import clean_mask
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import legs_polygon, torso_seed_polygon


def skin_mask_ycrcb(image_bgr: np.ndarray) -> np.ndarray:
    """0/255 mask of skin-coloured pixels (classic Cr in [133,173], Cb in [77,127])."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    return clean_mask(mask, open_radius=2, close_radius=4)


def propose_region(pose: PoseResult, category: str) -> np.ndarray | None:
    """Polygon where the garment is expected, derived from keypoints.

    Tops use torso_seed_polygon (rises over the collar, reaches the hem); torso_polygon
    stays unchanged because the live pipeline's forearm occlusion depends on it.
    """
    return torso_seed_polygon(pose) if category == "top" else legs_polygon(pose)