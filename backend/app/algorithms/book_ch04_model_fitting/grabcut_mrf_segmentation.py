"""GrabCut: MRF / graph-cut foreground extraction.

Source: Szeliski Book, Section 4.3 "Markov random fields" (graph cuts, binary labelling) and
Section 7.5 "Segmentation" (GrabCut). The segmentation minimises a Gibbs energy
    E(labels) = sum_p D_p(label_p)  +  lambda * sum_{p,q} V_pq(label_p, label_q)
where the data term D comes from Gaussian mixture colour models of foreground/background and
the smoothness term V penalises label changes across low-gradient pixels. The minimum is
found with a min-cut/max-flow. OpenCV provides the optimiser; we provide the seeding.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..book_ch03_image_processing.morphological_operations import dilate, erode


def border_background(image_bgr: np.ndarray, tolerance: float = 15.) -> tuple[np.ndarray, np.ndarray]:
    """Return border-connected background and distance to a border color in Lab."""
    h, w = image_bgr.shape[:2]
    border = max(2, round(min(h, w) * 0.05))
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    sides = (lab[:border], lab[-border:], lab[:, :border], lab[:, -border:])
    distance = np.full((h, w), np.inf, np.float32)
    for side in sides:
        color = np.median(side.reshape(-1, 3), axis=0)
        distance = np.minimum(distance, np.linalg.norm(lab - color, axis=2))
    _, labels = cv2.connectedComponents((distance < tolerance).astype(np.uint8))
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return np.isin(labels, edge[edge > 0]), distance


def build_init_mask(
    shape: tuple[int, int],
    region_polygon: np.ndarray,
    skin_mask: np.ndarray | None = None,
    core_erode_px: int = 12,
    outer_dilate_px: int = 20,
) -> np.ndarray:
    """Create a GrabCut label mask from a region polygon (e.g. torso from pose keypoints).

    - eroded polygon core        -> definitely foreground
    - rest of polygon            -> probably foreground
    - ring around the polygon    -> probably background
    - outside the dilated ring   -> definitely background
    - skin pixels in the polygon -> probably background (skin is not clothing)
    """
    h, w = shape
    poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(poly, [region_polygon.astype(np.int32)], 255)
    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[dilate(poly, outer_dilate_px) > 0] = cv2.GC_PR_BGD
    mask[poly > 0] = cv2.GC_PR_FGD
    mask[erode(poly, core_erode_px) > 0] = cv2.GC_FGD
    if skin_mask is not None:
        mask[(skin_mask > 0) & (poly > 0)] = cv2.GC_PR_BGD
    return mask


def grabcut_from_mask(image_bgr: np.ndarray, init_mask: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Run GrabCut seeded by `init_mask`. Returns a 0/255 foreground mask."""
    fg = (init_mask == cv2.GC_FGD) | (init_mask == cv2.GC_PR_FGD)
    if np.count_nonzero(fg) < 5 or np.count_nonzero(~fg) < 5:
        raise ValueError("GrabCut requires foreground and background samples.")
    # Any pixel outside the proposed region is already fixed to background.
    # Include a margin of definite background for the GMM fit.
    x, y, w, h = cv2.boundingRect((init_mask != cv2.GC_BGD).astype(np.uint8))
    height, width = init_mask.shape
    pad = max(12, round(0.06 * min(height, width)))
    roi = np.s_[max(y - pad, 0):min(y + h + pad, height),
                max(x - pad, 0):min(x + w + pad, width)]
    mask = init_mask[roi].copy()
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr[roi], mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    result = np.zeros_like(init_mask)
    result[roi] = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0)
    return result
