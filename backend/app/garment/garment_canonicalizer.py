"""Rectify an extracted garment into the canonical layout.

Source: Szeliski Book 3.6 (inverse warping) and 4.1 (TPS). The person's pose defines source
anchor points in the photo; the canonical template defines where those anchors must land.
After this step the garment is a flat, front-facing RGBA image with known anchors, so it can
be fitted onto ANY other person with the same code path as the built-in wardrobe.
"""
from __future__ import annotations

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
    template = ANCHORS[category]
    names = [n for n in template if n in body]
    # Forward direction: photo anchors (source) -> canonical anchors (destination).
    src = np.array([body[n] for n in names], dtype=np.float64)
    dst = np.array([template[n] for n in names], dtype=np.float64)
    w, h = CANVAS[category]
    canonical = warp_with_control_points(bgra, src, dst, (h, w), grid_step=8)
    return canonical, {n: tuple(map(float, template[n])) for n in template}
