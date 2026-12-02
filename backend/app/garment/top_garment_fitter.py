"""Phase 1: 2.5D fitting of tops (shirts, jackets)."""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import apply_side_ratios, silhouette_side_ratios, top_anchor_points
from .cylinder_pseudo3d import apply_cylinder_effect
from .garment_catalog import Garment
from .garment_fitter_base import GarmentFitter
from .cylinder_pseudo3d import shade_wrapped, wrap_columns

YAW_STEP = 0.05

class TopGarmentFitter(GarmentFitter):
    category = "top"

    def __init__(self, enable_cylinder: bool = True, enable_silhouette: bool = True) -> None:
        self.enable_cylinder = enable_cylinder
        self.enable_silhouette = enable_silhouette
        # EMA-smoothed (left, right) ratio of person-mask half-width to pose half-width.
        self._ratios: tuple[float, float] | None = None
        self._wrapped: dict = {}
        self._shaded: dict = {}

    def body_anchors(
        self, pose: PoseResult, person: np.ndarray | None = None
    ) -> dict[str, np.ndarray] | None:
        anchors = top_anchor_points(pose)
        if anchors is None or person is None or not self.enable_silhouette:
            return anchors
        target = silhouette_side_ratios(anchors, person)
        if target is not None:
            if self._ratios is None:
                self._ratios = target
            else:
                # Mask edges jitter frame to frame, so smooth the ratio (alpha = 0.3).
                self._ratios = tuple(p + 0.3 * (t - p) for p, t in zip(self._ratios, target))
        if self._ratios is None:
            return anchors
        return apply_side_ratios(anchors, self._ratios)

    def prepare_texture(self, garment, pose):
        if not self.enable_cylinder:
            return garment.rgba
        key = getattr(garment, "id", id(garment.rgba))
        bucket = int(round(pose.yaw() / YAW_STEP))
        tex = self._shaded.get((key, bucket))
        if tex is None:
            wrapped = self._wrapped.get(key)
            if wrapped is None:
                wrapped = self._wrapped[key] = wrap_columns(garment.rgba)
            if len(self._shaded) > 32:
                self._shaded.clear()
            tex = self._shaded[(key, bucket)] = shade_wrapped(wrapped, bucket * YAW_STEP)
        return tex