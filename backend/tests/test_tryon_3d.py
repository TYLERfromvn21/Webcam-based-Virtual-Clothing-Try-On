"""3D fitting regressions using calibrated synthetic landmarks."""
import cv2
import numpy as np

from app.algorithms.book_ch02_image_formation.pinhole_projection import (
    intrinsics_from_fov,
    project_points,
    rotation_y,
)
from app.algorithms.book_ch06_recognition.pose_estimation import PoseResult
from app.garment.body_geometry import fit_body
from app.garment.garment_canonicalizer import canonicalize_product
from app.garment.garment_catalog import Garment, GarmentCatalog
from app.garment.garment_mesh import top_surfaces
from app.garment.garment_renderer import GarmentRenderer

SHAPE = (640, 480)
K = intrinsics_from_fov(*SHAPE, np.pi / 3.)
CAMERA_OFFSET = np.array([0., -0.04, 2.05])
FRAME = np.full((SHAPE[1], SHAPE[0], 3), 70, np.uint8)


def make_pose(yaw: float = 0., arm_depth: float | None = None) -> PoseResult:
    world = {
        "right_shoulder": (-0.19, -0.47, 0.), "left_shoulder": (0.19, -0.47, 0.),
        "right_elbow": (-0.31, -0.24, 0.), "left_elbow": (0.31, -0.24, 0.),
        "right_wrist": (-0.34, -0.04, 0.), "left_wrist": (0.34, -0.04, 0.),
        "right_hip": (-0.14, 0., 0.), "left_hip": (0.14, 0., 0.),
        "right_knee": (-0.14, 0.35, 0.), "left_knee": (0.14, 0.35, 0.),
        "right_ankle": (-0.16, 0.70, 0.), "left_ankle": (0.16, 0.70, 0.),
    }
    if arm_depth is not None:
        world["right_elbow"] = (-0.11, -0.27, arm_depth)
        world["right_wrist"] = (0.15, -0.27, arm_depth)
    xyz = np.array(list(world.values())) @ rotation_y(yaw).T
    pixels = project_points(xyz, K, translation=CAMERA_OFFSET)
    return PoseResult(dict(zip(world, pixels)), dict.fromkeys(world, 1.),
                      dict(zip(world, xyz)), SHAPE)


def test_camera_fit_recovers_turn_and_projects_to_observations():
    for yaw in (0., 0.9, np.pi):
        pose = make_pose(yaw)
        body = fit_body(pose, K)
        assert body is not None and body.hips_visible
        np.testing.assert_allclose(body.front, rotation_y(yaw) @ [0., 0., -1.], atol=1e-8)
        for name, point in pose.points.items():
            np.testing.assert_allclose(project_points(body.points[name][None], K)[0], point)
        assert abs(body.shoulder_width - 0.38) < 1e-6


def test_texture_wraps_with_turn_and_uses_a_separate_back():
    base = GarmentCatalog().get("top_tee_red")
    rgba = base.rgba.copy()
    rgba[190:300, 208:303, :3] = (20, 245, 20)
    top = Garment("print", base.name, base.category, base.image_path, base.anchors, _rgba=rgba)
    renderer = GarmentRenderer()
    front = renderer.render(FRAME, make_pose(), top, None)
    rear = renderer.render(FRAME, make_pose(np.pi), top, None)
    assert np.count_nonzero(front[..., 1] > 135) > 300
    assert np.count_nonzero(rear[..., 1] > 135) == 0
    assert np.count_nonzero(rear[..., 2] > 120) > 2500


def test_crossed_forearm_only_occludes_the_closer_surface():
    top = GarmentCatalog().get("top_tee_red")
    renderer = GarmentRenderer()
    for depth, expected_occlusion in ((-0.35, True), (0.29, False)):
        pose = make_pose(arm_depth=depth)
        midpoint = (pose.world["right_elbow"] + pose.world["right_wrist"]) * 0.5
        x, y = np.round(project_points(midpoint[None], K, translation=CAMERA_OFFSET)[0]).astype(int)
        out = renderer.render(FRAME, pose, top, None)
        assert np.array_equal(out[y, x], FRAME[y, x]) == expected_occlusion


def test_product_import_accepts_existing_alpha_and_plain_background():
    garment = GarmentCatalog().get("top_tee_blue").rgba
    opaque = np.where(garment[..., 3:] > 127, garment[..., :3], 245).astype(np.uint8)
    for image in (garment, opaque):
        canonical, mask = canonicalize_product(image, "top")
        assert canonical.shape == (640, 512, 4)
        assert 0.25 < cv2.countNonZero(mask) / mask.size < 0.65
        assert canonical[350, 240, 3] > 240


def test_trouser_product_keeps_the_gap_between_legs_on_colored_background():
    pants = GarmentCatalog().get("bottom_jeans").rgba
    foreground = pants[..., 3] > 127
    background = np.full(pants.shape[:2] + (3,), (63, 167, 56), np.uint8)
    background[:, background.shape[1] // 2:] = (135, 207, 80)
    image = np.where(foreground[..., None], pants[..., :3], background)
    canonical, mask = canonicalize_product(image, "bottom")
    iou = np.count_nonzero((mask > 0) & foreground) / np.count_nonzero((mask > 0) | foreground)
    assert iou > 0.95
    assert canonical[680, 256, 3] < 10


def test_collar_and_waist_follow_shoulder_and_silhouette():
    pose = make_pose()
    pose.person_mask = np.zeros(FRAME.shape[:2], np.float32)
    pose.person_mask[:, 258:383] = 1.
    pose.visibility["left_shoulder"] = 0.15
    body = fit_body(pose, K)
    assert body is not None
    assert body.torso_half_width > 0.49 * body.shoulder_width
    trunk = top_surfaces(body)[0][1].vertices.reshape(-1, 17, 3)
    collar_front = trunk[0, 8]
    assert np.dot(collar_front - body.shoulder, body.down) < 0.
    assert np.ptp(trunk[-1] @ body.across) >= 0.98 * body.shoulder_width - 1e-6


def test_sleeves_cover_shoulders_and_follow_upper_arms():
    pose = make_pose()
    pose.world["left_elbow"] = np.array([0.47, -0.58, 0.])
    pose.points["left_elbow"] = project_points(
        pose.world["left_elbow"][None], K, translation=CAMERA_OFFSET)[0]
    body = fit_body(pose, K)
    sleeves = top_surfaces(body)[1:]
    for (_, mesh), side in zip(sleeves, ("right", "left")):
        rings = mesh.vertices.reshape(4, 13, 3)[:, :-1]
        shoulder = body.points[f"{side}_shoulder"]
        elbow = body.points[f"{side}_elbow"]
        assert np.linalg.norm(rings[1].mean(axis=0) - shoulder) < 0.08 * body.shoulder_width
        np.testing.assert_allclose(rings[-1].mean(axis=0), shoulder + 0.65 * (elbow - shoulder))
        assert np.max(np.linalg.norm(rings[1] - rings[1].mean(axis=0), axis=1)) > 0.21 * body.shoulder_width
