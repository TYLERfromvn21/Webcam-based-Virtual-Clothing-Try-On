"""Restore skin in front of the shirt without painting old sleeves back over it."""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult


def forearm_mask(shape: tuple[int, int], pose: PoseResult, torso_poly: np.ndarray | None,
                 thickness_ratio: float = .185) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if torso_poly is None or not pose.has(["left_shoulder", "right_shoulder"], .4):
        return mask.astype(np.float32)
    p = pose.points
    width = float(np.linalg.norm(p["left_shoulder"] - p["right_shoulder"]))
    thickness = max(4, round(width * thickness_ratio))
    for side in ("left", "right"):
        start, end = side+"_elbow", side+"_wrist"
        if not pose.has([start, end], .52):
            continue
        # Reject a far wrist that actually passes behind the body.
        shoulder = side+"_shoulder"
        if shoulder in pose.world and end in pose.world:
            if pose.world[end][2] - pose.world[shoulder][2] > .16:
                continue
        elbow, wrist = p[start], p[end]
        if not .08*width < np.linalg.norm(wrist-elbow) < 1.6*width:
            continue
        # No shoulder-to-elbow stroke. That area belongs to the new sleeve.
        a = elbow + .025*(wrist-elbow)
        cv2.line(mask, tuple(np.rint(a).astype(int)), tuple(np.rint(wrist).astype(int)),
                 255, thickness, cv2.LINE_AA)
        fingers = [p[key] for key in (side+"_index", side+"_pinky", side+"_thumb")
                   if pose.has([key], .50) and np.linalg.norm(p[key]-wrist) < .48*width]
        if fingers:
            palm = np.mean(fingers, axis=0)
            cv2.line(mask, tuple(np.rint(wrist).astype(int)), tuple(np.rint(palm).astype(int)),
                     255, thickness, cv2.LINE_AA)
    # Leaning towards the lens can bring the chin in front of the collar.
    if pose.has(["nose", "mouth_left", "mouth_right"], .55):
        nose = p["nose"]
        mouth = (p["mouth_left"] + p["mouth_right"])*.5
        chin = mouth + 1.1*(mouth-nose)
        height = np.clip(np.linalg.norm(chin-nose), .10*width, .31*width)
        if chin[1] > min(p["left_shoulder"][1], p["right_shoulder"][1]) - .42*width:
            cv2.ellipse(mask, tuple(np.rint(nose).astype(int)), (round(.165*width), round(height)),
                        0, 0, 360, 255, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(mask.astype(np.float32)/255., (0, 0), 1.25)


def needs_detail(pose: PoseResult) -> bool:
    """Reserve a slower semantic pass for bends and hands over the shirt."""
    p = pose.points
    centre = (p["left_shoulder"] + p["right_shoulder"])*.5
    width = float(np.linalg.norm(p["left_shoulder"]-p["right_shoulder"]))
    if pose.has(["nose"], .5) and p["nose"][1] > centre[1] - .47*width:
        return True
    for hand in ("left_wrist", "right_wrist"):
        if pose.has([hand], .55) and abs(p[hand][0]-centre[0]) < .60*width:
            return True
    return False


def semantic_occlusion(labels: np.ndarray, pose: PoseResult, arms: np.ndarray) -> np.ndarray:
    """Use actual skin and hair contours near a crossing arm or the face.

    Keep the test local. For instance, skin-coloured trousers elsewhere should
    never punch a hole in the shirt. The binary mask remains the fallback.
    """
    from ..algorithms.book_ch06_recognition.clothes_parsing import BODY_SKIN, FACE_SKIN, HAIR
    if labels is None or not np.any(labels):
        return arms
    h, w = labels.shape
    p = pose.points
    sw = np.linalg.norm(p["left_shoulder"]-p["right_shoulder"])
    y, x = np.ogrid[:h, :w]
    centre = (p["left_shoulder"] + p["right_shoulder"])*.5
    window = (np.abs(x-centre[0]) < .72*sw) & (y < centre[1]+.67*sw)
    face = ((labels == FACE_SKIN) | (labels == HAIR)) & window
    radius = int(np.clip(.07*sw, 2, 20))
    arm_area = cv2.dilate((arms > .1).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
    skin = (labels == BODY_SKIN) & (arm_area > 0)
    mask = face | skin
    if not np.any(mask):
        return arms
    # If the parser missed the hand, keep the geometric fallback for that part.
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8))
    result = np.where(near > 0, mask, arms).astype(np.float32)
    return cv2.GaussianBlur(result, (0, 0), 1.3)
