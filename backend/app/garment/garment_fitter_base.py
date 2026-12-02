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
        roi = self._roi(frame_shape, garment.rgba.shape, src, dst)
        if roi is None:
            return None
        texture = self.prepare_texture(garment, pose)
        return warp_with_control_points(texture, src, dst, frame_shape, grid_step=12, roi=roi).astype(np.float32)

    @staticmethod
    def _roi(frame_shape, texture_shape, src, dst, margin=0.2):
        h, w = frame_shape
        th, tw = texture_shape[:2]
        A, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)
        corners = np.array([[0, 0], [tw, 0], [0, th], [tw, th]], dtype=np.float64)
        mapped = np.c_[corners, np.ones(4)] @ A
        (x0, y0), (x1, y1) = mapped.min(axis=0), mapped.max(axis=0)
        mx, my = (x1 - x0) * margin + 8, (y1 - y0) * margin + 8
        x0, y0 = int(max(x0 - mx, 0)), int(max(y0 - my, 0))
        x1, y1 = int(min(x1 + mx, w)), int(min(y1 + my, h))
        return None if (x1 - x0 < 8 or y1 - y0 < 8) else (x0, y0, x1, y1)