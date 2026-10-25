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
    mask = init_mask.copy()
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
