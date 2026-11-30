"""Compute garment anchor positions from body keypoints.

Maps pose keypoints to the named anchors of canonical_layout.py. Used in two directions:
- try-on: destination points in the live frame  (garment anchors -> these points)
- extraction: source points in the uploaded photo (these points -> canonical anchors)
Pairs (shoulders, hips, ...) are sorted by x so mirrored video never swaps sides.
"""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult

TOP_REQUIRED = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
BOTTOM_REQUIRED = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


def _order_pair(pose: PoseResult, a: str, b: str) -> tuple[str, str]:
    """Return (image_left_name, image_right_name) for a landmark pair."""
    return (a, b) if pose.points[a][0] <= pose.points[b][0] else (b, a)


def top_anchor_points(
    pose: PoseResult,
    shoulder_margin: float = 0.08,
    hip_margin: float = 0.14,
    hem_drop: float = 0.12,
    neck_lift: float = 0.22,
) -> dict[str, np.ndarray] | None:
    """Body-space positions for every anchor in TOP_ANCHORS (None if keypoints missing)."""
    if not pose.has(TOP_REQUIRED, 0.3):
        return None
    p = pose.points
    sl, sr = _order_pair(pose, "left_shoulder", "right_shoulder")
    hl, hr = _order_pair(pose, "left_hip", "right_hip")
    s_vec = p[sr] - p[sl]
    h_vec = p[hr] - p[hl]
    shoulder_mid = (p[sl] + p[sr]) / 2
    hip_mid = (p[hl] + p[hr]) / 2
    torso = hip_mid - shoulder_mid
    torso_length = max(float(np.linalg.norm(torso)), 1.0)
    torso_axis = torso / torso_length
    # Estimate the garment's left/right axis from the torso direction. In a profile
    # view, the two shoulder landmarks can differ mostly in y, which would make a
    # TPS stretch the shirt vertically if their raw vector were used as shirt width.
    lateral_axis = np.array([torso_axis[1], -torso_axis[0]], dtype=np.float64)
    if lateral_axis[0] < 0:
        lateral_axis = -lateral_axis
    shoulder_width = max(abs(float(np.dot(s_vec, lateral_axis))), torso_length * 0.28)
    hip_width = max(abs(float(np.dot(h_vec, lateral_axis))), torso_length * 0.22)
    shoulder_left = shoulder_mid - lateral_axis * shoulder_width * 0.5
    shoulder_right = shoulder_mid + lateral_axis * shoulder_width * 0.5
    hip_left = hip_mid - lateral_axis * hip_width * 0.5
    hip_right = hip_mid + lateral_axis * hip_width * 0.5
    nose = p.get("nose")
    neck_distance = torso_length * 0.04
    if nose is not None:
        nose_offset = float(np.dot(shoulder_mid - nose, torso_axis))
        neck_distance = float(np.clip(nose_offset * neck_lift, torso_length * 0.02,
                                      torso_length * 0.12))
    anchors = {
        "left_shoulder": shoulder_left - lateral_axis * shoulder_width * shoulder_margin,
        "right_shoulder": shoulder_right + lateral_axis * shoulder_width * shoulder_margin,
        "left_hem": hip_left - lateral_axis * hip_width * hip_margin + torso * hem_drop,
        "right_hem": hip_right + lateral_axis * hip_width * hip_margin + torso * hem_drop,
        "neck_center": shoulder_mid - torso_axis * neck_distance,
    }
    # Keep sleeve anchors tied to the torso: elbows move with raised arms and would
    # otherwise pull the whole shirt into a long, unstable shape.
    sleeve_length = shoulder_width * 0.36
    sleeve_drop = torso_axis * torso_length * 0.33
    anchors["left_sleeve_end"] = shoulder_left - lateral_axis * sleeve_length + sleeve_drop
    anchors["right_sleeve_end"] = shoulder_right + lateral_axis * sleeve_length + sleeve_drop
    anchors["left_mid_side"] = anchors["left_shoulder"] + (
        anchors["left_hem"] - anchors["left_shoulder"]
    ) * 0.52
    anchors["right_mid_side"] = anchors["right_shoulder"] + (
        anchors["right_hem"] - anchors["right_shoulder"]
    ) * 0.52
    return anchors


def bottom_anchor_points(
    pose: PoseResult, waist_margin: float = 0.25, waist_lift: float = 0.10, hem_extend: float = 0.05
) -> dict[str, np.ndarray] | None:
    """Body-space positions for every anchor in BOTTOM_ANCHORS (None if keypoints missing)."""
    if not pose.has(BOTTOM_REQUIRED, 0.3):
        return None
    p = pose.points
    hl, hr = _order_pair(pose, "left_hip", "right_hip")
    kl, kr = _order_pair(pose, "left_knee", "right_knee")
    al, ar = _order_pair(pose, "left_ankle", "right_ankle")
    h_vec = p[hr] - p[hl]
    leg_l = p[al] - p[hl]
    leg_r = p[ar] - p[hr]
    up = -(leg_l + leg_r) / 2 * waist_lift
    return {
        "left_waist": p[hl] - h_vec * waist_margin + up,
        "right_waist": p[hr] + h_vec * waist_margin + up,
        "left_knee": p[kl],
        "right_knee": p[kr],
        "left_hem": p[al] + leg_l * hem_extend,
        "right_hem": p[ar] + leg_r * hem_extend,
    }


def torso_polygon(pose: PoseResult, margin: float = 0.15) -> np.ndarray | None:
    """Quadrilateral around shoulders+hips (and upper arms) used to seed segmentation."""
    pts = top_anchor_points(pose, shoulder_margin=margin, hip_margin=margin, hem_drop=0.05)
    if pts is None:
        return None
    order = ["left_sleeve_end", "left_shoulder", "right_shoulder", "right_sleeve_end", "right_hem", "left_hem"]
    return np.array([pts[k] for k in order])


def legs_polygon(pose: PoseResult, margin: float = 0.2) -> np.ndarray | None:
    """Polygon around hips, knees and ankles used to seed segmentation of trousers."""
    pts = bottom_anchor_points(pose, waist_margin=margin)
    if pts is None:
        return None
    half = np.array([np.linalg.norm(pts["right_waist"] - pts["left_waist"]) * 0.30, 0.0])
    knee_mid = (pts["left_knee"] + pts["right_knee"]) / 2
    waist_mid = (pts["left_waist"] + pts["right_waist"]) / 2
    crotch = waist_mid + (knee_mid - waist_mid) * 0.3
    return np.array([
        pts["left_waist"], pts["right_waist"],
        pts["right_knee"] + half, pts["right_hem"] + half * 0.8,
        pts["right_hem"] - half * 0.8, crotch,
        pts["left_hem"] + half * 0.8, pts["left_hem"] - half * 0.8,
        pts["left_knee"] - half,
    ])


def silhouette_side_ratios(
    anchors: dict[str, np.ndarray], person: np.ndarray,
    clamp: tuple[float, float] = (0.9, 1.35), pad: float = 1.04,
) -> tuple[float, float] | None:
    """Ratio of person-mask half-width to pose half-width at mid-torso, per side."""
    lm, rm = anchors["left_mid_side"], anchors["right_mid_side"]
    center = (lm + rm) / 2
    half = float(np.linalg.norm(rm - lm)) / 2
    if half < 4.0:
        return None
    axis = (rm - lm) / (2 * half)
    h, w = person.shape[:2]
    cx, cy = int(round(center[0])), int(round(center[1]))
    if not (0 <= cx < w and 0 <= cy < h) or person[cy, cx] < 0.5:
        return None
    reach = int(half * 2)
    t = np.arange(reach)

    def edge(direction: np.ndarray) -> float:
        xs = np.clip(np.round(center[0] + direction[0] * t).astype(int), 0, w - 1)
        ys = np.clip(np.round(center[1] + direction[1] * t).astype(int), 0, h - 1)
        outside = np.flatnonzero(person[ys, xs] < 0.5)
        return float(outside[0]) if outside.size else float(reach)

    lo, hi = clamp
    return (float(np.clip(edge(-axis) * pad / half, lo, hi)),
            float(np.clip(edge(axis) * pad / half, lo, hi)))


def apply_side_ratios(
    anchors: dict[str, np.ndarray], ratios: tuple[float, float]
) -> dict[str, np.ndarray]:
    lm, rm = anchors["left_mid_side"], anchors["right_mid_side"]
    center = (lm + rm) / 2
    out = dict(anchors)
    out["left_mid_side"] = center + (lm - center) * ratios[0]
    out["right_mid_side"] = center + (rm - center) * ratios[1]
    return out


def torso_seed_polygon(
    pose: PoseResult, margin: float = 0.15, hem_drop: float = 0.15,
    collar_lift: float = 0.25, collar_half: float = 0.30,
) -> np.ndarray | None:
    """Extraction seed: like torso_polygon, but rises over the collar and reaches the hem."""
    pts = top_anchor_points(pose, shoulder_margin=margin, hip_margin=margin, hem_drop=hem_drop)
    if pts is None:
        return None
    shoulders = pts["right_shoulder"] - pts["left_shoulder"]
    width = max(float(np.linalg.norm(shoulders)), 1.0)
    lateral = shoulders / width
    neck_up = pts["neck_center"] - (pts["left_shoulder"] + pts["right_shoulder"]) / 2
    up_norm = float(np.linalg.norm(neck_up))
    up = neck_up / up_norm if up_norm > 1e-6 else np.array([0.0, -1.0])
    neck = pts["neck_center"]
    top = neck + up * width * collar_lift
    left_collar = neck - lateral * width * collar_half + up * width * collar_lift * 0.8
    right_collar = neck + lateral * width * collar_half + up * width * collar_lift * 0.8
    return np.array([
        pts["left_sleeve_end"], pts["left_shoulder"], left_collar, top, right_collar,
        pts["right_shoulder"], pts["right_sleeve_end"], pts["right_hem"], pts["left_hem"],
    ])