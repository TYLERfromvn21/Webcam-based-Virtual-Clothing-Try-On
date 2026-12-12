"""Pose-driven 3D surfaces for a short-sleeve top and trousers."""
from __future__ import annotations

import numpy as np

from ..algorithms.book_ch13_3d_reconstruction.surface_mesh import SurfaceMesh, elliptical_surface
from .body_geometry import HIPS, SHOULDERS, SIDES, BodyGeometry, unit


def _limb_surface(joints: np.ndarray, radii: np.ndarray, front: np.ndarray,
                  v: tuple[float, ...], sides: int = 12) -> SurfaceMesh | None:
    segments = np.diff(joints, axis=0)
    if np.any(np.linalg.norm(segments, axis=1) < 0.015):
        return None
    axes = np.array([unit(d) for d in segments])
    directions = np.vstack((axes[0], axes[:-1] + axes[1:], axes[-1]))
    across, facing = [], []
    # Transport the cross-section axes along the limb so the texture stays
    # continuous across the knee, including when it points toward the camera.
    previous = front
    for direction, axis in zip(directions, np.vstack((axes, axes[-1]))):
        down = unit(direction) if np.linalg.norm(direction) > 0.15 else axis
        projected = previous - down * np.dot(previous, down)
        if np.linalg.norm(projected) < 0.1:
            candidate = np.eye(3)[np.argmin(np.abs(down))]
            projected = candidate - down * np.dot(candidate, down)
        normal = unit(projected)
        across.append(unit(np.cross(normal, down)))
        facing.append(normal)
        previous = normal
    return elliptical_surface(joints, np.array(across), np.array(facing),
                              radii, np.array(v), sides)


def _trunk(body: BodyGeometry, levels: tuple[float, ...], widths: tuple[float, ...],
           depths: tuple[float, ...], *, collar: bool = False) -> SurfaceMesh:
    t = np.array(levels)[:, None]
    centers = body.shoulder + t * (body.hip - body.shoulder)
    across = np.tile(body.across, (len(t), 1))
    front = np.tile(body.front, (len(t), 1))
    radii = np.column_stack((widths, depths))
    offset = None
    if collar:
        cos = np.cos(np.linspace(-np.pi, np.pi, 17))
        dip = 0.055 * np.maximum(cos, 0.)**4 + 0.018 * np.maximum(-cos, 0.)**4
        offset = dip[:, None] * body.torso_length * body.down
    return elliptical_surface(centers, across, front, radii,
                              (t[:, 0] - t[0, 0]) / (t[-1, 0] - t[0, 0]),
                              ring_offset=offset)


def top_surfaces(body: BodyGeometry) -> list[tuple[int, SurfaceMesh]]:
    w, h = body.shoulder_width, body.hip_width
    waist = max(0.48*w, 0.64*h, body.torso_half_width)
    hem = max(0.49*w, 0.70*h, body.torso_half_width)
    # The narrow first ring is the neck opening; the second reaches the shoulders.
    trunk = _trunk(body, (-0.135, -0.045, 0.20, 0.50, 0.80, 1.12),
                   (0.22*w, 0.55*w, 0.54*w, max(0.51*w, waist), waist, hem),
                   (0.19*w, 0.25*w, 0.32*w, 0.31*w, 0.30*w, 0.31*w), collar=True)
    parts = [(0, trunk)]
    for tile, (side, shoulder_name, sign) in enumerate(zip(SIDES, SHOULDERS, (-1, 1)), 1):
        shoulder = body.points[shoulder_name]
        elbow_name = f"{side}_elbow"
        delta = body.points[elbow_name] - shoulder if body.visible(elbow_name, threshold=0.34) \
            else w * (0.66 * body.down + 0.26 * sign * body.across)
        if np.linalg.norm(delta) < 0.15*w:
            delta = 0.52*w * body.down
        # Start with a narrow ring inside the torso and widen over the deltoid.
        # The sleeve then tapers along the observed upper arm toward the cuff.
        root = shoulder - 0.24*w*sign*body.across - 0.10*w*body.down
        cap = shoulder + 0.045*w*sign*body.across - 0.035*w*body.down
        middle = shoulder + 0.32*delta
        cuff = shoulder + 0.65*delta
        centers = np.array([root, cap, middle, cuff])
        radii = w * np.array([[0.105, 0.14], [0.23, 0.22], [0.175, 0.18], [0.137, 0.151]])
        sleeve = _limb_surface(centers, radii, body.front, (0., 0.26, 0.62, 1.))
        if sleeve is not None:
            parts.append((tile, sleeve))
    return parts


def bottom_surfaces(body: BodyGeometry) -> list[tuple[int, SurfaceMesh]]:
    if not body.hips_visible:
        return []
    w = body.hip_width
    waist = max(0.60*w, 0.46*body.shoulder_width, body.torso_half_width)
    pelvis = _trunk(body, (0.82, 1.0, 1.24),
                    (waist, max(waist, 0.72*w), max(0.59*w, 0.83*waist)),
                    (0.36*w, 0.40*w, 0.34*w))
    parts = [(0, pelvis)]
    for tile, (side, hip_name) in enumerate(zip(SIDES, HIPS), 1):
        knee_name, ankle_name = f"{side}_knee", f"{side}_ankle"
        if not body.visible(hip_name, knee_name, threshold=0.30):
            continue
        hip, knee = (body.points[n] for n in (hip_name, knee_name))
        thigh = knee - hip
        if np.linalg.norm(thigh) < 0.12:
            continue
        ankle = (body.points[ankle_name] if body.visible(ankle_name, threshold=0.30)
                 else knee + 0.78 * np.linalg.norm(thigh) * body.down)
        shin = ankle - knee
        centers = np.array([hip + 0.12 * thigh, hip + 0.35 * thigh, knee,
                            knee + 0.55 * shin, ankle + 0.035 * shin])
        radii = w * np.array([[0.32, 0.37], [0.31, 0.34], [0.24, 0.27],
                              [0.22, 0.225], [0.18, 0.19]])
        leg = _limb_surface(centers, radii, body.front, (0., 0.25, 0.52, 0.78, 1.))
        if leg is not None:
            parts.append((tile, leg))
    return parts


def arm_occluders(body: BodyGeometry, wearing_top: bool) -> list[SurfaceMesh]:
    """Depth proxy for bare arms and hands, clipped to the observed person mask."""
    result = []
    w = body.shoulder_width
    for side, shoulder_name in zip(SIDES, SHOULDERS):
        elbow_name, wrist_name = f"{side}_elbow", f"{side}_wrist"
        if not body.visible(shoulder_name, elbow_name, wrist_name):
            continue
        shoulder, elbow, wrist = (body.points[n] for n in (shoulder_name, elbow_name, wrist_name))
        start = shoulder + (0.66 if wearing_top else 0.10) * (elbow - shoulder)
        centers = [start, elbow, wrist]
        radii = [[0.118, 0.125], [0.102, 0.108], [0.067, 0.072]]
        fingers = [body.points[n] for n in (f"{side}_index", f"{side}_pinky")
                   if body.visible(n)]
        if fingers:
            tip = np.mean(fingers, axis=0)
            if 0.03 < np.linalg.norm(tip - wrist) < 0.24:
                centers.extend((wrist + 0.52*(tip - wrist), tip))
                radii.extend(([0.087, 0.079], [0.05, 0.045]))
        arm = _limb_surface(np.array(centers), w * np.array(radii), body.front,
                            tuple(np.linspace(0., 1., len(centers))), sides=10)
        if arm is not None:
            result.append(arm)
    return result
