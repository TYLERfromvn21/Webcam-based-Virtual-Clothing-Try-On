"""Generic garment fitting: warp a BGRA garment onto body anchor points with a TPS."""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch03_image_processing.mesh_warping import warp_with_control_points
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .garment_catalog import Garment
from .canonical_layout import TOP_ANCHORS


class GarmentFitter:
    """Subclasses define the category and how body anchors are computed."""

    category: str = ""

    def body_anchors(
        self, pose: PoseResult, person: np.ndarray | None = None
    ) -> dict[str, np.ndarray] | None:
        """Destination anchors in frame pixels. `person` is the optional soft person mask
        (float, 0..1, frame-sized); subclasses may use it to follow the body silhouette."""
        raise NotImplementedError

    def prepare_texture(self, garment: Garment, pose: PoseResult) -> np.ndarray:
        """Hook for 2.5D/3D effects applied before warping. Default: unchanged texture."""
        return garment.rgba

    def fit(
        self,
        frame_shape: tuple[int, int],
        garment: Garment,
        pose: PoseResult,
        person: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Return a BGRA float32 layer the size of the frame (alpha in 0..255), or None."""
        dst_anchors = self.body_anchors(pose, person)
        if dst_anchors is None:
            return None
        source_anchors = dict(garment.anchors)
        if self.category == "top":
            # Older catalog entries do not include torso-side stabilizing anchors.
            for name, point in TOP_ANCHORS.items():
                source_anchors.setdefault(name, point)
        names = [n for n in source_anchors if n in dst_anchors]
        if len(names) < 4:
            return None
        src = np.array([source_anchors[n] for n in names], dtype=np.float64)
        dst = np.array([dst_anchors[n] for n in names], dtype=np.float64)
        texture = self.prepare_texture(garment, pose)
        return warp_with_control_points(texture, src, dst, frame_shape, grid_step=12).astype(np.float32)