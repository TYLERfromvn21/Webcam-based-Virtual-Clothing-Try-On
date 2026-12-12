"""Convert a canonical front photo into UV tiles for the 3D garment."""
from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.distance_transform import extend_colors
from .canonical_layout import ANCHORS
from .garment_catalog import Garment

TILE_SIZE = 128
_COORD = np.linspace(0, 1, TILE_SIZE, dtype=np.float32)
_U, _V = np.meshgrid(_COORD, _COORD)
_THETA = 2. * np.pi * (_U - 0.5)
_FRONT_U = 0.5 + 0.5 * np.sin(_THETA)


def _fill_transparency(bgra: np.ndarray) -> np.ndarray | None:
    """Extend garment colors using nearest opaque texels (Szeliski 3.3.3)."""
    valid = bgra[..., 3] >= 160
    if not valid.any():
        valid = bgra[..., 3] > 0
    if not valid.any():
        return None
    return extend_colors(bgra[..., :3], valid)


def _tile(source: np.ndarray, left: np.ndarray, right: np.ndarray,
          levels: tuple[float, ...]) -> np.ndarray:
    y = np.empty((2, TILE_SIZE, 2), np.float32)
    for edge, controls in zip(y, (left, right)):
        for dimension in range(2):
            edge[:, dimension] = np.interp(_COORD, levels, controls[:, dimension])
    near, far = y[:, :, None, :]
    xy = near + _FRONT_U[..., None] * (far - near)
    # Keep the front print on the visible half. The back blends colors from
    # both side seams and is continuous across the UV seam at u = 0/1.
    tile = cv2.remap(source, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    back = np.abs(_U - 0.5) > 0.25
    mix = _FRONT_U[..., None]
    rear = tile[:, 32:33] * (1. - mix) + tile[:, 95:96] * mix
    tile[back] = rear[back].astype(np.uint8)
    return tile


def build_atlas(garment: Garment) -> np.ndarray | None:
    try:
        bgra = garment.rgba
    except ValueError:
        return None
    source = _fill_transparency(bgra)
    if source is None:
        return None
    anchors = ANCHORS[garment.category] | garment.anchors
    p = {name: np.asarray(value, dtype=float) for name, value in anchors.items()}
    if garment.category == "top":
        ls, rs = p["left_shoulder"], p["right_shoulder"]
        lh, rh = p["left_hem"], p["right_hem"]
        width = max(rs[0] - ls[0], 1.)
        drop = max(ls[1], rs[1], p["neck_center"][1]) + 0.065 * (lh[1] - ls[1])
        offset = 0.047 * width
        torso = _tile(source, np.array([ls + [offset, drop - ls[1]], lh]),
                      np.array([rs + [-offset, drop - rs[1]], rh]), (0., 1.))
        sleeves = []
        for side, start, sign in (("left", ls, -1), ("right", rs, 1)):
            end = p[f"{side}_sleeve_end"] + [-sign * 0.095*width, -0.14*width]
            near = np.array([start + [sign*0.05*width, 0.09*width],
                             end + [sign*0.11*width, -0.09*width]])
            far = np.array([start + [-sign*0.08*width, 0.39*width],
                            end + [-sign*0.055*width, 0.10*width]])
            if sign == 1:
                near, far = far, near
            sleeves.append(_tile(source, near, far, (0., 1.)))
        tiles = [torso, *sleeves]
    else:
        lw, rw = p["left_waist"], p["right_waist"]
        width = max(rw[0] - lw[0], 1.)
        rise = 0.31 * (p["left_hem"][1] - lw[1])
        pelvis = _tile(source, np.array([lw, lw + [-0.06*width, rise]]),
                       np.array([rw, rw + [0.06*width, rise]]), (0., 1.))
        legs = []
        for side, waist, sign in (("left", lw, -1), ("right", rw, 1)):
            knee, hem = p[f"{side}_knee"], p[f"{side}_hem"]
            thigh = waist + [-sign * 0.22*width, 0.72*rise]
            centers = np.array([thigh, knee, hem])
            half = np.array([[0.25*width, 0.], [0.24*width, 0.], [0.21*width, 0.]])
            legs.append(_tile(source, centers - half, centers + half, (0., 0.52, 1.)))
        tiles = [pelvis, *legs]
    return np.hstack(tiles)
