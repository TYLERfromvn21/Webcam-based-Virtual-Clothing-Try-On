"""Lucas-Kanade optical flow for keypoint tracking.

Source: Szeliski Book, Section 9.1 "Translational alignment" and 9.3 "Optical flow".
For a window W around a point, brightness constancy gives  Ix*u + Iy*v + It = 0.
Least squares over the window yields the 2x2 normal equations
    [sum Ix^2   sum IxIy] [u]     [sum IxIt]
    [sum IxIy   sum Iy^2] [v] = - [sum IyIt]
which are well-posed only when both eigenvalues are large (a corner, not an edge).
Used as a fallback when the pose detector misses a frame.
"""
from __future__ import annotations

import cv2
import numpy as np


def lucas_kanade_single_window(
    prev_gray: np.ndarray, next_gray: np.ndarray, point: tuple[float, float], half_window: int = 7
) -> tuple[np.ndarray, float]:
    """Solve for the flow (u, v) of one window. Returns (flow, min_eigenvalue)."""
    x, y = int(round(point[0])), int(round(point[1]))
    h, w = prev_gray.shape
    x0, x1 = max(x - half_window, 1), min(x + half_window + 1, w - 1)
    y0, y1 = max(y - half_window, 1), min(y + half_window + 1, h - 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return np.zeros(2), 0.0
    prev = prev_gray.astype(np.float32)
    nxt = next_gray.astype(np.float32)
    iy, ix = np.gradient(prev)
    it = nxt - prev
    ix, iy, it = ix[y0:y1, x0:x1].ravel(), iy[y0:y1, x0:x1].ravel(), it[y0:y1, x0:x1].ravel()
    a = np.array([[ix @ ix, ix @ iy], [ix @ iy, iy @ iy]], dtype=np.float64)
    b = -np.array([ix @ it, iy @ it], dtype=np.float64)
    min_eig = float(np.linalg.eigvalsh(a)[0])
    if min_eig < 1e-3:
        return np.zeros(2), min_eig
    return np.linalg.solve(a, b), min_eig


class KeypointFlowTracker:
    """Pyramidal Lucas-Kanade (coarse-to-fine) tracking of many points via OpenCV."""

    def __init__(self, window: int = 21, levels: int = 3) -> None:
        self._params = dict(
            winSize=(window, window), maxLevel=levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def track(
        self, prev_gray: np.ndarray, next_gray: np.ndarray, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (new_points (N, 2), ok_flags (N,))."""
        pts = points.astype(np.float32).reshape(-1, 1, 2)
        new, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, pts, None, **self._params)
        return new.reshape(-1, 2), status.reshape(-1).astype(bool)
