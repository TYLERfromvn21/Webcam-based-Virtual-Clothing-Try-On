"""Project and composite fitted 3D tops and trousers onto a camera frame."""
from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from ..algorithms.book_ch02_image_formation.pinhole_projection import intrinsics_from_fov
from ..algorithms.book_ch06_recognition.pose_estimation import PoseResult
from ..algorithms.book_ch13_3d_reconstruction.mesh_rasterization import MeshRasterizer
from ..config import SETTINGS
from .body_geometry import fit_body
from .garment_catalog import Garment
from .garment_mesh import arm_occluders, bottom_surfaces, top_surfaces
from .garment_texture import TILE_SIZE, build_atlas


class GarmentRenderer:
    def __init__(self) -> None:
        self._textures: OrderedDict[str, tuple[Garment, np.ndarray | None]] = OrderedDict()

    def _atlas(self, garment: Garment) -> np.ndarray | None:
        cached = self._textures.get(garment.id)
        if cached is None or cached[0] is not garment:
            cached = garment, build_atlas(garment)
            self._textures[garment.id] = cached
        self._textures.move_to_end(garment.id)
        if len(self._textures) > 8:
            self._textures.popitem(last=False)
        return cached[1]

    def render(self, frame: np.ndarray, pose: PoseResult, top: Garment | None,
               bottom: Garment | None, *, wireframe: bool = False) -> np.ndarray:
        h, w = frame.shape[:2]
        k = intrinsics_from_fov(w, h, np.deg2rad(SETTINGS.camera_horizontal_fov))
        body = fit_body(pose, k)
        if body is None or (top is None and bottom is None):
            return frame

        raster = MeshRasterizer((h, w), textured=True, wireframe=wireframe)
        atlases = []
        for garment, build_surfaces in ((top, top_surfaces), (bottom, bottom_surfaces)):
            if garment is None:
                continue
            atlas = self._atlas(garment)
            if atlas is None:
                continue
            v_start = len(atlases) * TILE_SIZE
            atlases.append(atlas)
            for tile, surface in build_surfaces(body):
                raster.draw(surface, k, (tile * TILE_SIZE, v_start), TILE_SIZE - 1)
        visible = raster.inverse_depth > 0.
        if not visible.any():
            return frame
        occluders = arm_occluders(body, wearing_top=top is not None)
        if occluders:
            arms = MeshRasterizer((h, w), textured=False)
            for arm in occluders:
                arms.draw(arm, k)
            # A small offset favors the garment where depth estimates nearly tie.
            hidden = arms.inverse_depth > raster.inverse_depth * 1.008
            if pose.person_mask is not None:
                hidden &= pose.person_mask > 0.40
            visible &= ~hidden

        x, y, width, height = cv2.boundingRect(visible.astype(np.uint8))
        if not width or not height:
            return frame
        region = np.s_[max(y-1, 0):min(y+height+1, h), max(x-1, 0):min(x+width+1, w)]
        visible = visible[region]
        atlas_image = np.vstack(atlases) if len(atlases) > 1 else atlases[0]
        bgr = cv2.remap(atlas_image, raster.uv[region], None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        shaded = np.minimum(bgr.astype(np.float32) * raster.light[region][..., None], 255.)
        if raster.wire is not None:
            shaded[raster.wire[region] & visible] = (255, 240, 40)
        # Feather premultiplied color and alpha together to avoid dark halos.
        alpha = visible.astype(np.float32)
        matte = cv2.GaussianBlur(alpha, (3, 3), 0.65)
        premultiplied = shaded * alpha[..., None]
        edge = (matte > 0.) & (matte < 0.999)
        softened = cv2.GaussianBlur(premultiplied, (3, 3), 0.65)
        premultiplied[edge] = softened[edge]
        output = frame.copy()
        output[region] = np.rint(premultiplied + frame[region] * (1. - matte[..., None])).astype(np.uint8)
        return output
