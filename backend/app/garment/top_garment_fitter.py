"""Pose-driven textured 3D surfaces for short-sleeved shirts."""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from .anchor_geometry import apply_side_ratios, silhouette_side_ratios, top_anchor_points
from .torso_view import orientation, estimated_back
from .shirt_surface import ShirtPanels, render_shirt, shoulder_yaw
from .garment_catalog import Garment
from .garment_fitter_base import GarmentFitter


class TopGarmentFitter(GarmentFitter):
    category = "top"

    def __init__(self, enable_cylinder: bool = True, enable_silhouette: bool = True,
                 mirror_texture: bool = False) -> None:
        self.enable_cylinder = enable_cylinder
        self.enable_silhouette = enable_silhouette
        # EMA-smoothed (left, right) ratio of person-mask half-width to pose half-width.
        self._ratios: tuple[float, float] | None = None
        self.mirror_texture = mirror_texture
        self._garment = None
        self._panels = None
        self._yaw = None
        self._turn = None
        self._profile = False
        self._scale = None
        self.depth = self.anchors = None
        self.angles = {}

    def reset(self):
        self._ratios = None
        self._yaw = None
        self._turn = None
        self._profile = False
        self._scale = None
        self.depth = self.anchors = None
        self.angles = {}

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

    def fit(self, frame_shape: tuple[int, int], garment: Garment, pose: PoseResult,
            person: np.ndarray | None = None) -> np.ndarray | None:
        self.depth = self.anchors = None
        self.angles = {"view": "uncertain"}
        obs = orientation(pose)
        if obs is None:
            return None
        raw, pitch, roll, length = obs
        p = pose.points
        span = float(np.linalg.norm(p["left_shoulder"]-p["right_shoulder"]))
        if not np.isfinite(raw) or max(pose.visibility.get(s+"_shoulder",0) for s in ("left","right")) < .52:
            return None
        # Hysteresis near the frontal boundary. Avoid averaging +179 and -179 to zero.
        turn = abs(raw) > np.deg2rad(32 if self._profile else 42)
        if turn and self._turn is not None:
            delta = np.arctan2(np.sin(raw-self._turn),np.cos(raw-self._turn))
            raw = self._turn + .78*delta if abs(delta)<1.2 else raw
            raw = float(np.arctan2(np.sin(raw),np.cos(raw)))
        self._turn = raw if turn else None
        self._profile = turn
        view = ("back" if abs(raw)>np.deg2rad(125) else "side") if turn else "front"
        self.angles = dict(view=view,yaw_deg=float(np.degrees(raw)),pitch_deg=float(np.degrees(pitch)),
                           roll_deg=float(np.degrees(roll)))
        # Retain real positions for a partly hidden far shoulder/hip. A lone
        # missing near-side pair is too ambiguous to construct a stable trunk.
        if turn:
            if max(pose.visibility.get(s+"_hip",0) for s in ("left","right"))<.30:
                return None
            vis = dict(pose.visibility)
            for part in ("shoulder","hip"):
                for side in ("left","right"):
                    vis[side+"_"+part] = max(.31,vis.get(side+"_"+part,0))
            pose = PoseResult(p,vis,pose.world,pose.image_size)
        self.anchors = self.body_anchors(pose, None if turn else person)
        if self.anchors is None:
            return None
        sides = sorted(("left", "right"), key=lambda side: p[side+"_shoulder"][0])
        yaw = shoulder_yaw(pose, sides)
        lean = abs(roll) > .19 or abs(pitch) > .40
        if not turn:
            if not np.isfinite(yaw) or span<16:
                return None
            yaw = float(np.sign(yaw) * max(0., abs(yaw)-.085))
            self._yaw = yaw if self._yaw is None else .6*yaw + .4*self._yaw
            yaw = self._yaw
            if abs(raw)<.42 and not lean:
                self._scale = float(np.clip(span/length,.48,.98))
        else:
            self._yaw = None
            yaw = raw
        if self._garment is not garment:
            self._panels = ShirtPanels.build(garment.rgba)
            self._back = None
            self._garment = garment
        if turn and self._back is None:
            self._back = estimated_back(self._panels.front)
        context = dict(turn=turn, lean=lean, scale=self._scale or .716, pitch=pitch,
                       back=self._back if turn else None, person=person)
        result = render_shirt(frame_shape, self._panels, pose, self.anchors, yaw,
                              self.enable_cylinder, self.mirror_texture, context)
        self.depth = context.get("depth")
        return result
