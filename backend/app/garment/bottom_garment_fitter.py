"""Phase 3: fitting of bottoms (trousers, skirts). Starts as a TPS warp over hip/knee/ankle
anchors; extend prepare_texture() with a two-cylinder leg model for the 3D upgrade
(see algorithms/book_ch02_image_formation/pinhole_projection.py)."""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import bottom_anchor_points
from .garment_fitter_base import GarmentFitter


class BottomGarmentFitter(GarmentFitter):
    category = "bottom"

    def body_anchors(self, pose: PoseResult) -> dict[str, np.ndarray] | None:
        return bottom_anchor_points(pose)
