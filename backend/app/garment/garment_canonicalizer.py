"""Rectify an extracted garment into the canonical layout.

Short-sleeved shirts use a similarity transform (uniform scale, rotation and
translation). Trousers retain the original inverse TPS mapping.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.mesh_warping import warp_with_control_points
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import bottom_anchor_points, top_anchor_points
from .canonical_layout import ANCHORS, CANVAS


def canonicalize(
    bgra: np.ndarray, pose: PoseResult, category: str
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    """Warp the photo-space BGRA garment into the canonical canvas for `category`."""
    body = top_anchor_points(pose) if category == "top" else bottom_anchor_points(pose)
    if body is None:
        raise ValueError("Required body keypoints are not visible in the photo.")
    if category == "top":
        return align_shirt(bgra, pose, body)
    template = ANCHORS[category]
    names = [n for n in template if n in body]
    # Forward direction: photo anchors (source) -> canonical anchors (destination).
    src = np.array([body[n] for n in names], dtype=np.float64)
    dst = np.array([template[n] for n in names], dtype=np.float64)
    w, h = CANVAS[category]
    canonical = warp_with_control_points(bgra, src, dst, (h, w), grid_step=8)
    return canonical, {n: tuple(map(float, template[n])) for n in template}


def align_shirt(bgra: np.ndarray, pose: PoseResult, body: dict) -> tuple[np.ndarray, dict]:
    """Level shoulders and scale uniformly. Do not stretch the logo twice via two TPS fits.

    Fit the whole opaque extent, including cuffs, to the saved PNG. Store its real
    anchors (the old catalog and built-ins are also readable by the shirt renderer).
    """
    left, right = sorted((pose.points["left_shoulder"], pose.points["right_shoulder"]),
                         key=lambda point: point[0])
    axis = right - left
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
    matrix = cv2.getRotationMatrix2D((0., 0.), angle, 1.)
    xy = cv2.findNonZero((bgra[..., 3] > 8).astype(np.uint8))
    projected = xy.reshape(-1, 2).astype(np.float32) @ matrix[:, :2].T
    low, high = projected.min(axis=0), projected.max(axis=0)
    canvas = CANVAS["top"]
    scale = float(np.min((np.array(canvas) - 20) / np.maximum(high - low, 1.)))
    matrix[:, :2] *= scale
    matrix[:, 2] = (np.array(canvas) - scale * (low + high)) / 2
    out = cv2.warpAffine(bgra, matrix, canvas, flags=cv2.INTER_LINEAR)
    out[out[..., 3] == 0] = 0
    # The old virtual cuff points can lie outside the image. Project each
    # landmark onto the closest solid pixel for consumers of catalog.json.
    xy = cv2.findNonZero((out[..., 3] >= 128).astype(np.uint8)).reshape(-1, 2)
    anchors = {}
    for name, point in body.items():
        delta = xy - (matrix @ np.r_[point, 1.])
        nearest = np.argmin(np.einsum("ij,ij->i", delta, delta))
        anchors[name] = tuple(map(float, xy[nearest]))
    return out, anchors
