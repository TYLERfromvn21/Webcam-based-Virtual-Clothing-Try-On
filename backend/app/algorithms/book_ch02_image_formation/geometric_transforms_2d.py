"""2D geometric transformations and their estimation from point pairs.

Source: Szeliski Book, Section 2.1 "Geometric primitives and transformations"
(translation, similarity, affine, projective/homography) and Section 8.1 least squares.
All matrices are 3x3 acting on homogeneous coordinates [x, y, 1]^T.
"""
from __future__ import annotations

import numpy as np


def to_homogeneous(points: np.ndarray) -> np.ndarray:
    """(N, 2) -> (N, 3)."""
    return np.hstack([points, np.ones((points.shape[0], 1))])


def apply_transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix to (N, 2) points with the perspective divide."""
    ph = to_homogeneous(points.astype(np.float64)) @ matrix.T
    return ph[:, :2] / ph[:, 2:3]


def translation_matrix(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def estimate_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares affine transform (6 DOF) with src, dst of shape (N>=3, 2)."""
    a = to_homogeneous(src.astype(np.float64))
    sol, *_ = np.linalg.lstsq(a, dst.astype(np.float64), rcond=None)  # (3, 2)
    m = np.eye(3)
    m[:2, :] = sol.T
    return m


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Umeyama closed-form similarity (rotation + uniform scale + translation, 4 DOF)."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / src.shape[0]
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[1, 1] = -1
    r = u @ s @ vt
    var_s = (xs**2).sum() / src.shape[0]
    scale = np.trace(np.diag(d) @ s) / max(var_s, 1e-12)
    t = mu_d - scale * r @ mu_s
    m = np.eye(3)
    m[:2, :2] = scale * r
    m[:2, 2] = t
    return m


def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: zero mean, mean distance sqrt(2)."""
    c = points.mean(0)
    mean_dist = np.sqrt(((points - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / max(mean_dist, 1e-12)
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return apply_transform(t, points), t


def estimate_homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform homography (8 DOF) from N>=4 correspondences."""
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    ns, ts = _normalise(src)
    nd, td = _normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(ns, nd):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(td) @ hn @ ts
    return h / h[2, 2]
