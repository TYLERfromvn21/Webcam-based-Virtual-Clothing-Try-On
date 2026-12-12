"""Fit camera-space joints and anatomical axes to monocular pose landmarks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..algorithms.book_ch02_image_formation.pinhole_projection import camera_rays, project_points
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import silhouette_side_ratios

SHOULDERS = ("right_shoulder", "left_shoulder")
HIPS = ("right_hip", "left_hip")
SIDES = ("right", "left")
DOWN = np.array([0., 1., 0.])
NEAR_Z = 0.08


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-8)


@dataclass
class BodyGeometry:
    points: dict[str, np.ndarray]
    visibility: dict[str, float]
    shoulder: np.ndarray
    hip: np.ndarray
    across: np.ndarray
    down: np.ndarray
    front: np.ndarray
    shoulder_width: float
    hip_width: float
    torso_length: float
    hips_visible: bool
    torso_half_width: float = 0.

    def visible(self, *names: str, threshold: float = 0.45) -> bool:
        return all(name in self.points and self.visibility.get(name, 0.0) >= threshold
                   for name in names)


def fit_body(pose: PoseResult, k: np.ndarray) -> BodyGeometry | None:
    """Estimate camera distance, then place joints on their observed image rays.

    Section 2.1.4: (X + tx) = rx (Z + tz), and likewise for y. Taking
    differences removes the image-plane translation. A weighted scalar
    least-squares solve gives tz while retaining MediaPipe's relative depths.
    """
    names = [n for n in pose.world if n in pose.points
             and np.isfinite(pose.world[n]).all() and np.isfinite(pose.points[n]).all()]
    weights = {n: pose.visibility.get(n, 0.0) for n in names}
    shoulder_conf = [weights.get(n, 0.0) for n in SHOULDERS]
    if not all(n in weights for n in SHOULDERS) or max(shoulder_conf) < 0.5:
        return None

    world = np.array([pose.world[n] for n in names])
    rays = camera_rays(np.array([pose.points[n] for n in names]), k)
    confidence = np.array([weights[n] for n in names])
    # Torso landmarks are less sensitive to imprecise limb depth estimates.
    fit_weights = confidence**4 * np.array([3. if n in SHOULDERS + HIPS else 0.35 for n in names])
    rhs = world[:, :2] - rays[:, :2] * world[:, 2:3]
    lhs = rays[:, :2] - np.average(rays[:, :2], axis=0, weights=fit_weights)
    rhs -= np.average(rhs, axis=0, weights=fit_weights)
    denom = np.sum(fit_weights[:, None] * lhs**2)
    if denom < 1e-8:
        return None
    distance = np.sum(fit_weights[:, None] * lhs * rhs) / denom
    if not np.isfinite(distance) or not 0.25 <= distance <= 15.:
        return None
    depths = distance + world[:, 2]
    points = {n: r * z for n, r, z in zip(names, rays, depths) if z > NEAR_Z}
    if not all(n in points for n in SHOULDERS):
        return None

    if min(shoulder_conf) < 0.45:
        weak, strong = sorted(SHOULDERS, key=weights.__getitem__)
        offset = pose.world[weak] - pose.world[strong]
        if 0.16 < np.linalg.norm(offset) < 0.65:
            estimate = points[strong] + offset
            blend = np.clip((0.45 - weights[weak]) / 0.38, 0., 1.)
            points[weak] = (1. - blend) * points[weak] + blend * estimate

    rs, ls = (points[n] for n in SHOULDERS)
    shoulder = (rs + ls) * 0.5
    across = unit(ls - rs)
    shoulder_width = np.linalg.norm(ls - rs)
    if not 0.12 <= shoulder_width <= 0.85:
        return None
    default_down = unit(DOWN - across * np.dot(DOWN, across))
    if np.linalg.norm(default_down) < 0.1:
        return None
    hips_visible = all(n in points and weights[n] >= 0.35 for n in HIPS)
    hip, hip_width = shoulder + default_down * (1.32 * shoulder_width), 0.78 * shoulder_width
    if hips_visible:
        rh, lh = (points[n] for n in HIPS)
        measured_hip = (rh + lh) * 0.5
        length = np.linalg.norm(measured_hip - shoulder)
        if 0.65 * shoulder_width <= length <= 2.3 * shoulder_width:
            hip = measured_hip
            hip_width = float(np.clip(np.linalg.norm(lh - rh), 0.53 * shoulder_width,
                                      1.1 * shoulder_width))
        else:
            hips_visible = False
    torso = hip - shoulder
    down = unit(torso - across * np.dot(torso, across))
    if np.linalg.norm(down) < 0.1:
        down = default_down
    front = unit(np.cross(down, across))
    half_width = 0.
    if pose.person_mask is not None and abs(front[2]) > 0.65:
        # Sample several sections. The narrower side limits the effect of an arm
        # connected to the silhouette, and the median rejects isolated bad rows.
        nominal = 0.49 * shoulder_width
        observed = []
        for fraction in (0.48, 0.65, 0.80):
            center = shoulder + fraction * torso
            left, right = project_points(np.array([center - nominal*across, center + nominal*across]), k)
            ratios = silhouette_side_ratios(
                {"left_mid_side": left, "right_mid_side": right}, pose.person_mask,
                clamp=(1., 1.23), pad=1.01)
            if ratios is not None:
                observed.append(nominal * min(ratios))
        if observed:
            half_width = float(np.median(observed))
    return BodyGeometry(points, weights, shoulder, hip, across, down, front,
                        shoulder_width, hip_width, np.linalg.norm(torso), hips_visible, half_width)
