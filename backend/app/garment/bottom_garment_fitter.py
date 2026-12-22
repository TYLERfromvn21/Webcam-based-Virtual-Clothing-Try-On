"""Articulated trousers. Legacy textures without two usable panels retain TPS."""
from .anchor_geometry import bottom_anchor_points
from .garment_fitter_base import GarmentFitter
from .trousers import draw_legs, panels, leg_keys, SIDES


class BottomGarmentFitter(GarmentFitter):
    category = "bottom"

    def __init__(self):
        self._garment = self._panels = self.depth = self.anchors = None

    def body_anchors(self, pose, person=None):
        anchors = bottom_anchor_points(pose)
        if anchors is not None:
            for key,side in zip(SIDES,leg_keys(pose)):
                hip,knee,ankle = [pose.points[side+"_"+j] for j in ("hip","knee","ankle")]
                anchors[key+"_knee"] = knee
                anchors[key+"_hem"] = ankle+.05*(ankle-hip)
        return anchors

    def fit(self, frame_shape, garment, pose, person=None):
        self.depth = None
        self.anchors = self.body_anchors(pose,person)
        if self.anchors is None:
            return None
        if garment is not self._garment:
            self._panels = panels(garment.rgba)
            self._garment = garment
        if self._panels is None:
            return super().fit(frame_shape,garment,pose,person)
        layer,self.depth = draw_legs(frame_shape,pose,self._panels,self.anchors)
        return layer
