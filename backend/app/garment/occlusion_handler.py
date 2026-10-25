"""Draw forearms over the garment when they cross the torso.

Source: Szeliski Book 10.4 (compositing order / layering) and 6.4 (segmentation masks).
The garment is pasted on top of the person, so an arm held in front of the chest would be
hidden. We rebuild a forearm mask from elbow->wrist capsules and re-paste the ORIGINAL pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult


def forearm_mask(shape: tuple[int, int], pose: PoseResult, torso_poly: np.ndarray | None,
                 thickness_ratio: float = 0.28) -> np.ndarray:
    """Float mask (H, W) in [0, 1]: 1 where a forearm in front of the torso should be shown."""
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    if torso_poly is None:
        return mask.astype(np.float32)
    shoulder_w = np.linalg.norm(
        pose.points["left_shoulder"] - pose.points["right_shoulder"]) if pose.has(
        ["left_shoulder", "right_shoulder"], 0.3) else 80.0
    thickness = max(4, int(shoulder_w * thickness_ratio))
    torso = np.zeros((h, w), np.uint8)
    cv2.fillPoly(torso, [torso_poly.astype(np.int32)], 255)
    torso = cv2.dilate(torso, np.ones((thickness, thickness), np.uint8))
    for side in ("left", "right"):
        if not pose.has([f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"], 0.5):
            continue
        arm = np.zeros((h, w), np.uint8)
        shoulder = pose.points[f"{side}_shoulder"].astype(int)
        elbow = pose.points[f"{side}_elbow"].astype(int)
        wrist = pose.points[f"{side}_wrist"].astype(int)
        cv2.line(arm, tuple(shoulder), tuple(elbow), 255, thickness)
        cv2.line(arm, tuple(elbow), tuple(wrist), 255, thickness)
        # Only restore arm pixels that overlap the torso/garment area. Restoring the
        # complete arm capsule can cover a sleeve even when the arm is beside the body.
        mask |= cv2.bitwise_and(arm, torso)
    return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 2.0)
