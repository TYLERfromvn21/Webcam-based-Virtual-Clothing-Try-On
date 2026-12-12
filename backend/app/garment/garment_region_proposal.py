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


def exposed_skin(image: np.ndarray, pose: PoseResult) -> np.ndarray:
    """Limit skin-color evidence to the neck, forearms and hands."""
    region = np.zeros(image.shape[:2], np.uint8)
    if not pose.has(["left_shoulder", "right_shoulder"], 0.3):
        return region
    left, right = (pose.points[f"{side}_shoulder"] for side in ("left", "right"))
    center = (left + right) * 0.5
    width = np.linalg.norm(left - right)
    neck = tuple(np.rint(center - [0, 0.24*width]).astype(int))
    cv2.ellipse(region, neck, (max(1, round(0.26*width)), max(1, round(0.35*width))),
                0, 0, 360, 255, -1)
    for side in ("left", "right"):
        names = [f"{side}_{joint}" for joint in ("shoulder", "elbow", "wrist")]
        if not pose.has(names, 0.3):
            continue
        shoulder, elbow, wrist = (pose.points[n] for n in names)
        cuff = shoulder + 0.67 * (elbow - shoulder)
        tip = wrist + 0.25 * (wrist - elbow)
        a, b, c = (tuple(np.rint(point).astype(int)) for point in (cuff, elbow, tip))
        thickness = max(3, round(0.25*width))
        cv2.line(region, a, b, 255, thickness)
        cv2.line(region, b, c, 255, thickness)
    return cv2.bitwise_and(skin_mask_ycrcb(image), region)


def propose_region(pose: PoseResult, category: str) -> np.ndarray | None:
    """Polygon where the garment is expected, derived from keypoints.

    The shirt seed extends over the collar and reaches the hem.
    """
    return torso_seed_polygon(pose) if category == "top" else legs_polygon(pose)
