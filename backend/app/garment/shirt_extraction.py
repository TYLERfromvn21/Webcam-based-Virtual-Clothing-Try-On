"""Pose-relative seeds and quality checks for extracting a single front-view short-sleeve top."""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.morphological_operations import dilate, erode
from ..algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import build_init_mask
from ..algorithms.book_ch06_recognition.clothes_parsing import CLOTHES, FACE_SKIN, HAIR
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult


class GarmentExtractionError(RuntimeError):
    """Expected input error. The REST endpoint reports this as HTTP 422."""


def shirt_seeds(shape: tuple[int, int], pose: PoseResult, polygon: np.ndarray,
                skin: np.ndarray, labels: np.ndarray | None) -> np.ndarray:
    p = pose.points
    shoulders = (p["left_shoulder"] + p["right_shoulder"]) * .5
    hips = (p["left_hip"] + p["right_hip"]) * .5
    length = float(np.linalg.norm(hips - shoulders))
    width = float(np.linalg.norm(p["left_shoulder"] - p["right_shoulder"]))
    if width < 55 or length < 72:
        raise GarmentExtractionError("Move closer. Both shoulders, sleeves and the hem must be clear.")
    if hips[1] <= shoulders[1] or abs(pose.yaw()) > .82 or width < .38 * length:
        raise GarmentExtractionError("Use an upright, front-facing photo with both shoulders visible.")
    if hips[1] > shape[0] * 1.03 or min(p["left_shoulder"][1], p["right_shoulder"][1]) < .08 * length:
        raise GarmentExtractionError("Include the neckline and the complete shirt down to the hips.")
    # u = transverse offset in shoulder widths, v = distance down the torso in torso lengths.
    dx, dy = np.float32((hips - shoulders) / length)
    y, x = np.ogrid[:shape[0], :shape[1]]
    x = x.astype(np.float32) - np.float32(shoulders[0])
    y = y.astype(np.float32) - np.float32(shoulders[1])
    u = np.abs(x * dy - y * dx) / width
    v = (x * dx + y * dy) / length
    seeds = build_init_mask(shape, polygon, outer_dilate_px=max(6, round(.22 * width)))
    # The old "sure" polygon included the armpit gaps, neck and trousers. Hard labels
    # cannot be corrected by GrabCut, so only fix an interior region to foreground.
    seeds[seeds == cv2.GC_FGD] = cv2.GC_PR_FGD
    core = (u < .30) & (v > .12) & (v < .70)
    seeds[(v > .86) & (u < .72)] = cv2.GC_PR_BGD
    seeds[((u > .72) & (v > .55)) | (v > 1.24) | (v < -.34)] = cv2.GC_BGD
    if labels is not None:
        clothes = (labels == CLOTHES).astype(np.uint8)
        if np.mean(clothes[core]) < .52:
            raise GarmentExtractionError("The chest is obscured. Keep hands, bags and hair off the shirt.")
        margin = max(2, round(width * .027))
        # Leave a small undecided boundary band for full-resolution edge recovery.
        seeds[dilate(clothes, margin) == 0] = cv2.GC_BGD
        seeds[(clothes == 0) & (seeds == cv2.GC_PR_FGD)] = cv2.GC_PR_BGD
        seeds[(clothes == 1) & (seeds != cv2.GC_BGD) & (v < .88)] = cv2.GC_PR_FGD
        seeds[(labels == FACE_SKIN) | (labels == HAIR)] = cv2.GC_BGD
        core &= clothes == 1
        # Preserve small contrasting sleeve bands and logos. Trousers are also labelled
        # CLOTHES by this model, hence the height limit for hard positives.
        core |= (erode(clothes, max(2, round(.024 * width))) > 0) & (v < .73) & (seeds != cv2.GC_BGD)
    else:
        # A warm shirt may satisfy the colour test. It is only a weak prior outside the core.
        seeds[(skin > 0) & (seeds != cv2.GC_BGD)] = cv2.GC_PR_BGD
    seeds[core] = cv2.GC_FGD
    return seeds


def check_shirt_mask(mask: np.ndarray, pose: PoseResult) -> None:
    x, y, w, h = cv2.boundingRect(mask)
    height, width = mask.shape
    if min(x, y, width - x - w, height - y - h) < 2:
        raise GarmentExtractionError("Part of the shirt touches the frame. Leave space around both sleeves and hem.")
    p = pose.points
    span = np.linalg.norm(p["left_shoulder"] - p["right_shoulder"])
    length = np.linalg.norm(p["left_shoulder"] + p["right_shoulder"] -
                            p["left_hip"] - p["right_hip"]) * .5
    if w < .83 * span or h < .77 * length or w > 2.6 * span or h > 1.75 * length:
        raise GarmentExtractionError("Unclear shirt outline. Try a front view with contrasting trousers and background.")


def transparent_edges(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extrude the nearest interior colour by a few pixels to avoid pale warp fringes."""
    core = erode(mask, 2)
    if not core.any():
        return image
    distance, indices = cv2.distanceTransformWithLabels(
        (core == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    rim = (distance > 0) & (distance < 7)
    out = image.copy()
    out[rim] = image[core > 0][indices[rim] - 1]
    return out
