"""Thin-plate spline (TPS) scattered data interpolation.

Source: Szeliski Book, Section 4.1 "Scattered data interpolation" (radial basis functions,
thin-plate splines) and Section 4.2 regularisation (the lambda * I term trades exactness
for smoothness). The mapping is
    f(p) = a0 + a1*x + a2*y + sum_i w_i * U(|p - p_i|),    U(r) = r^2 * log(r^2)
and is solved from the linear system
    [K + lambda*I   P] [w]   [target]
    [P^T            0] [a] = [  0   ]
Used to warp a flat garment so its anchor points match the body's keypoints.
"""
from __future__ import annotations

import numpy as np


def _kernel(r2: np.ndarray) -> np.ndarray:
    """U(r) = r^2 log r^2, defined as 0 at r = 0."""
    return np.where(r2 > 0, r2 * np.log(r2 + 1e-12), 0.0)


class ThinPlateSpline:
    """Fit a 2D -> 2D TPS mapping control points `source` onto `target`."""

    def __init__(self, regularization: float = 0.0) -> None:
        self.regularization = regularization
        self._control: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._affine: np.ndarray | None = None
        self._shift = np.zeros(2)
        self._scale = 1.0

    def fit(self, source: np.ndarray, target: np.ndarray) -> "ThinPlateSpline":
        src = np.asarray(source, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 2:
            raise ValueError("source and target must both have shape (N, 2)")
        n = src.shape[0]
        if n < 3:
            raise ValueError("TPS needs at least 3 control points")
        # Work in normalised coordinates for numerical stability.
        self._shift = src.mean(axis=0)
        self._scale = float(max(np.ptp(src, axis=0).max(), 1e-9))
        s = (src - self._shift) / self._scale
        t = (tgt - self._shift) / self._scale
        r2 = ((s[:, None, :] - s[None, :, :]) ** 2).sum(-1)
        k = _kernel(r2) + self.regularization * np.eye(n)
        p = np.hstack([np.ones((n, 1)), s])
        lhs = np.zeros((n + 3, n + 3))
        lhs[:n, :n], lhs[:n, n:], lhs[n:, :n] = k, p, p.T
        rhs = np.zeros((n + 3, 2))
        rhs[:n] = t
        params = np.linalg.solve(lhs, rhs)
        self._control, self._weights, self._affine = s, params[:n], params[n:]
        return self

    def transform(self, points: np.ndarray) -> np.ndarray:
        """Map (M, 2) points through the fitted spline."""
        if self._control is None:
            raise RuntimeError("Call fit() first")
        q = (np.asarray(points, dtype=np.float64) - self._shift) / self._scale
        r2 = ((q[:, None, :] - self._control[None, :, :]) ** 2).sum(-1)
        out = _kernel(r2) @ self._weights + np.hstack([np.ones((q.shape[0], 1)), q]) @ self._affine
        return out * self._scale + self._shift
