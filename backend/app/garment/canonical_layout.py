"""Canonical garment templates shared by extraction (source) and fitting (destination).

Every garment image is stored in a fixed canvas with named ANCHOR points at known pixel
positions. Anchors with the same name on the body (see anchor_geometry.py) and on the
garment are the control points of the TPS warp (Book 4.1, 3.6.2).
"left"/"right" always mean image-left/image-right.
"""
from __future__ import annotations

TOP_CANVAS = (512, 640)  # (width, height)
TOP_ANCHORS: dict[str, tuple[float, float]] = {
    "neck_center": (256.0, 95.0),
    "left_shoulder": (130.0, 110.0),
    "right_shoulder": (382.0, 110.0),
    "left_sleeve_end": (40.0, 260.0),
    "right_sleeve_end": (472.0, 260.0),
    "left_mid_side": (140.0, 350.0),
    "right_mid_side": (372.0, 350.0),
    "left_hem": (140.0, 560.0),
    "right_hem": (372.0, 560.0),
}

BOTTOM_CANVAS = (512, 768)
BOTTOM_ANCHORS: dict[str, tuple[float, float]] = {
    "left_waist": (150.0, 40.0),
    "right_waist": (362.0, 40.0),
    "left_knee": (185.0, 400.0),
    "right_knee": (327.0, 400.0),
    "left_hem": (185.0, 730.0),
    "right_hem": (327.0, 730.0),
}

CANVAS = {"top": TOP_CANVAS, "bottom": BOTTOM_CANVAS}
ANCHORS = {"top": TOP_ANCHORS, "bottom": BOTTOM_ANCHORS}
