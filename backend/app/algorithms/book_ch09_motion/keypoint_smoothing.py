"""Temporal smoothing of keypoints: exponential moving average and Kalman filter.

Source: Szeliski Book, Chapter 9 (temporal filtering / tracking) and Slide Chap02 "Moving
Average" (a weighted moving average is a linear filter along the time axis).
- EMA:    s_t = alpha * x_t + (1 - alpha) * s_{t-1}
- Kalman: constant-velocity model per axis, state [position, velocity].
Removes the jitter of per-frame pose estimates so the garment does not shake.
"""
from __future__ import annotations

import numpy as np


def adaptive_ema(
    previous: dict[str, np.ndarray], current: dict[str, np.ndarray],
    dt: float, motion_scale: float,
) -> dict[str, np.ndarray]:
    """Smooth small changes while following large movements with less delay."""
    result = {}
    for name, measurement in current.items():
        old = previous.get(name)
        if old is None or not np.isfinite(old).all():
            result[name] = measurement
            continue
        movement = np.linalg.norm(measurement - old) / motion_scale
        tau = 0.085 / (1. + 2. * movement)
        alpha = -np.expm1(-dt / tau)
        result[name] = old + alpha * (measurement - old)
    return result


class ExponentialFilter:
    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def update(self, x: np.ndarray, dt: float = 1.0) -> np.ndarray:
        self._state = x.copy() if self._state is None else self.alpha * x + (1 - self.alpha) * self._state
        return self._state


class ConstantVelocityKalman:
    """Independent 2-state Kalman filters for each coordinate of a point."""

    def __init__(self, process_noise: float = 50.0, measurement_noise: float = 4.0) -> None:
        self.q, self.r = process_noise, measurement_noise
        self._x: np.ndarray | None = None  # (2 axes, 2 states)
        self._p: np.ndarray | None = None  # (2 axes, 2, 2)

    def update(self, z: np.ndarray, dt: float = 1.0 / 30.0) -> np.ndarray:
        f = np.array([[1.0, dt], [0.0, 1.0]])
        qm = self.q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        if self._x is None:
            self._x = np.stack([z, np.zeros(2)], axis=1)
            self._p = np.tile(np.eye(2) * 100.0, (2, 1, 1))
            return z.copy()
        out = np.empty(2)
        for a in range(2):
            x = f @ self._x[a]
            p = f @ self._p[a] @ f.T + qm
            s = p[0, 0] + self.r
            k = p[:, 0] / s
            x = x + k * (z[a] - x[0])
            p = p - np.outer(k, p[0])
            self._x[a], self._p[a], out[a] = x, p, x[0]
        return out


class KeypointSmoother:
    """Smooths a dict of named 2D keypoints; one filter per name."""

    def __init__(self, method: str = "kalman") -> None:
        if method not in ("kalman", "ema"):
            raise ValueError("method must be 'kalman' or 'ema'")
        self.method = method
        self._filters: dict[str, ExponentialFilter | ConstantVelocityKalman] = {}

    def update(self, points: dict[str, np.ndarray], dt: float = 1.0 / 30.0) -> dict[str, np.ndarray]:
        for stale in set(self._filters) - set(points):
            del self._filters[stale]
        out = {}
        for name, p in points.items():
            if name not in self._filters:
                self._filters[name] = ExponentialFilter() if self.method == "ema" else ConstantVelocityKalman()
            out[name] = self._filters[name].update(np.asarray(p, dtype=np.float64), dt)
        return out

    def reset(self) -> None:
        self._filters.clear()
