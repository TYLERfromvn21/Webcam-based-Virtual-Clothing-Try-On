"""Phase 1: 2.5D fitting of tops (shirts, jackets)."""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import top_anchor_points
from .cylinder_pseudo3d import apply_cylinder_effect
from .garment_catalog import Garment
from .garment_fitter_base import GarmentFitter


class TopGarmentFitter(GarmentFitter):
    category = "top"

    def __init__(self, enable_cylinder: bool = True) -> None:
        self.enable_cylinder = enable_cylinder

    def body_anchors(self, pose: PoseResult) -> dict[str, np.ndarray] | None:
        return top_anchor_points(pose)

    def prepare_texture(self, garment: Garment, pose: PoseResult) -> np.ndarray:
        if not self.enable_cylinder:
            return garment.rgba
        return apply_cylinder_effect(garment.rgba, yaw=pose.yaw())
