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
