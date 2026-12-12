"""Pinhole projection and visibility of textured triangle meshes.

Based on Szeliski 2.1.4, 3.6.2, 13.3 and 13.7. At each pixel, screen
barycentric weights interpolate reciprocal camera depth. Dividing the
interpolated (u/z, v/z) by interpolated 1/z gives perspective-correct UVs.
"""
from __future__ import annotations

import numpy as np

from ..book_ch02_image_formation.pinhole_projection import project_points
from .surface_mesh import SurfaceMesh

LIGHT = np.array([-0.32, -0.50, -0.80], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)


class MeshRasterizer:
    def __init__(self, shape: tuple[int, int], *, textured: bool, wireframe: bool = False):
        self.inverse_depth = np.zeros(shape, np.float32)
        self.uv = np.zeros((*shape, 2), np.float32) if textured else None
        self.light = np.zeros(shape, np.float32) if textured else None
        self.wire = np.zeros(shape, bool) if wireframe else None
        self._x = np.arange(shape[1], dtype=np.float32)[None, :]
        self._y = np.arange(shape[0], dtype=np.float32)[:, None]

    def draw(self, mesh: SurfaceMesh, k: np.ndarray,
             texture_origin: tuple[int, int] = (0, 0), texture_span: int = 1) -> None:
        depth = mesh.vertices[:, 2]
        # The body fit rejects frames with unreliable camera distance. At the
        # near plane, suppress intersecting triangles to avoid singular bounds.
        valid = (depth[mesh.faces] > 0.08).all(axis=1)
        faces = mesh.faces[valid]
        if not len(faces):
            return
        xyz = mesh.vertices[faces]
        normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        faces = faces[np.sum(normals * xyz[:, 0], axis=1) < 0.]
        safe_depth = np.maximum(depth, 0.08)
        vertices = mesh.vertices.copy()
        vertices[:, 2] = safe_depth
        xy = project_points(vertices, k).astype(np.float32)
        reciprocal = (1. / safe_depth).astype(np.float32)
        h, w = self.inverse_depth.shape
        triangles = xy[faces]
        low = np.maximum(np.ceil(triangles.min(axis=1)), 0).astype(int)
        high = np.minimum(np.floor(triangles.max(axis=1)) + 1, (w, h)).astype(int)
        ab = triangles[:, 1] - triangles[:, 0]
        ac = triangles[:, 2] - triangles[:, 0]
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        active = (low < high).all(axis=1) & (np.abs(area) > 1e-4)
        if self.uv is not None:
            uv = mesh.uv * texture_span + texture_origin
            # Section 2.2.2: ambient light and Lambertian diffuse reflectance.
            light = 0.70 + 0.36 * np.maximum(mesh.normals @ LIGHT, 0.)
            attributes = (np.column_stack((uv, light)) * reciprocal[:, None]).astype(np.float32)
        for i in np.flatnonzero(active):
            face = faces[i]
            x0, y0 = low[i]
            x1, y1 = high[i]
            a, b, c = triangles[i]
            dx = self._x[:, x0:x1] - a[0]
            dy = self._y[y0:y1] - a[1]
            wb = (dx * ac[i, 1] - dy * ac[i, 0]) / area[i]
            wc = (ab[i, 0] * dy - ab[i, 1] * dx) / area[i]
            wa = 1. - wb - wc
            za, zb, zc = reciprocal[face]
            inv_z = wa * za + wb * zb + wc * zc
            region = np.s_[y0:y1, x0:x1]
            old_z = self.inverse_depth[region]
            write = (wa >= -1e-5) & (wb >= -1e-5) & (wc >= -1e-5) & (inv_z > old_z)
            if not write.any():
                continue
            old_z[write] = inv_z[write]
            if self.uv is not None:
                attrs = ((wa[write, None] * attributes[face[0]]
                          + wb[write, None] * attributes[face[1]]
                          + wc[write, None] * attributes[face[2]]) / inv_z[write, None])
                self.uv[region][write] = attrs[:, :2]
                self.light[region][write] = attrs[:, 2]
            if self.wire is not None:
                edge_lengths = np.array([np.linalg.norm(c - b), np.linalg.norm(ac[i]),
                                         np.linalg.norm(ab[i])])
                edge_scale = 0.85 * edge_lengths / abs(area[i])
                self.wire[region][write] = ((wa[write] < edge_scale[0])
                                            | (wb[write] < edge_scale[1])
                                            | (wc[write] < edge_scale[2]))
