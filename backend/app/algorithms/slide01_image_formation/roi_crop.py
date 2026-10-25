"""Region of interest (ROI) handling.

Source: Slide Chap01 - "ROI = region of interest, used to reduce the amount of data".
Used to restrict heavy processing (template matching, GrabCut) to the torso/leg area.
"""
from __future__ import annotations

import numpy as np

Box = tuple[int, int, int, int]  # (x0, y0, x1, y1); x1 and y1 are exclusive


def clamp_box(box: Box, width: int, height: int) -> Box:
    """Clamp a box so it lies fully inside an image of size (width, height)."""
    x0, y0, x1, y1 = box
    x0 = int(np.clip(x0, 0, width))
    x1 = int(np.clip(x1, 0, width))
    y0 = int(np.clip(y0, 0, height))
    y1 = int(np.clip(y1, 0, height))
    return x0, y0, max(x0, x1), max(y0, y1)


def expand_box(box: Box, margin_ratio: float) -> Box:
    """Grow a box by a fraction of its own width/height on every side."""
    x0, y0, x1, y1 = box
    mx = int(round((x1 - x0) * margin_ratio))
    my = int(round((y1 - y0) * margin_ratio))
    return x0 - mx, y0 - my, x1 + mx, y1 + my


def points_to_box(points: np.ndarray, margin_ratio: float = 0.0) -> Box:
    """Return the axis-aligned bounding box of an (N, 2) array of points."""
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    return expand_box((int(x0), int(y0), int(x1), int(y1)), margin_ratio)


def crop_roi(image: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    """Crop the ROI from `image`. Returns the crop and the clamped box actually used."""
    h, w = image.shape[:2]
    cbox = clamp_box(box, w, h)
    x0, y0, x1, y1 = cbox
    return image[y0:y1, x0:x1], cbox


def paste_roi(canvas: np.ndarray, patch: np.ndarray, box: Box) -> np.ndarray:
    """Write `patch` back into `canvas` at `box` (in place) and return the canvas."""
    x0, y0, x1, y1 = box
    canvas[y0:y1, x0:x1] = patch
    return canvas
