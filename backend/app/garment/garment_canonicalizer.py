"""Rectify an extracted garment into the canonical layout.

Source: Szeliski Book 3.6 (inverse warping) and 4.1 (TPS). The person's pose defines source
anchor points in the photo; the canonical template defines where those anchors must land.
After this step the garment is a flat, front-facing RGBA image with known anchors, so it can
be fitted onto ANY other person with the same code path as the built-in wardrobe.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.connected_components import largest_component
from ..algorithms.book_ch03_image_processing.mesh_warping import warp_with_control_points
from ..algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import border_background, grabcut_from_mask
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from ..algorithms.book_ch10_computational_photography.alpha_matting_compositing import refine_alpha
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


def canonicalize_product(image: np.ndarray, category: str) -> tuple[np.ndarray, np.ndarray]:
    """Use a product PNG's alpha, or separate a centered garment with GrabCut."""
    if image.shape[2] == 4 and np.any(image[..., 3] < 32):
        alpha = image[..., 3]
        mask = (alpha > 95).astype(np.uint8) * 255
        bgra = image
    else:
        bgr = np.ascontiguousarray(image[..., :3])
        h, w = bgr.shape[:2]
        init = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
        background, _ = border_background(bgr)
        init[background] = cv2.GC_PR_BGD
        init[[0, -1], :] = cv2.GC_BGD
        init[:, [0, -1]] = cv2.GC_BGD
        mask = largest_component(grabcut_from_mask(bgr, init))
        alpha = (255 * refine_alpha(mask, band_px=4, sigma=1.3)).astype(np.uint8)
        bgra = np.dstack((bgr, alpha))
    if np.count_nonzero(mask) < 0.02 * mask.size:
        raise ValueError("Product mask is too small.")
    return normalize_cutout(bgra, mask, category), mask


def normalize_cutout(bgra: np.ndarray, mask: np.ndarray, category: str) -> np.ndarray:
    """Place a front-view cutout in the texture canvas without nonrigid distortion."""
    x, y, width, height = cv2.boundingRect(mask)
    canvas_w, canvas_h = CANVAS[category]
    # Match the canonical sample bounds for texture mapping.
    x0, y0, x1, y1 = (27, 82, 485, 571) if category == "top" else (126, 40, 386, 741)
    canonical = np.zeros((canvas_h, canvas_w, 4), np.uint8)
    crop = bgra[y:y+height, x:x+width].astype(np.float32)
    crop[..., :3] *= crop[..., 3:4] / 255.
    scaled = cv2.resize(crop, (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
    scaled[..., :3] *= 255. / np.maximum(scaled[..., 3:4], 1.)
    canonical[y0:y1, x0:x1] = np.rint(scaled).clip(0, 255).astype(np.uint8)
    return canonical
