"""Regression tests for shirt extraction and fitting. All fixtures are local."""
import cv2
import numpy as np
import pytest

from app.algorithms.book_ch06_recognition.clothes_parsing import CLOTHES, FACE_SKIN
from app.garment.anchor_geometry import torso_polygon, torso_seed_polygon
from app.garment.garment_catalog import GarmentCatalog
from app.garment.garment_canonicalizer import canonicalize
from app.garment.occlusion_handler import forearm_mask, semantic_occlusion
from app.garment.shirt_extraction import GarmentExtractionError, shirt_seeds, check_shirt_mask
from app.garment.shirt_surface import ellipse_section
from app.garment.top_garment_fitter import TopGarmentFitter
from app.pipeline.realtime_tryon_pipeline import RealtimeTryOnPipeline
from .test_garment_fitting import fake_pose

SHAPE = (640, 640)


def test_occlusion_preserves_both_sleeves_and_restores_crossing_arm():
    pose = fake_pose()
    pose.points["left_wrist"] = np.array([337., 257.])
    mask = forearm_mask(SHAPE, pose, torso_polygon(pose))
    assert mask[220, 254] < .05 and mask[220, 386] < .05
    assert mask[269, 290] > .95


def test_forearm_behind_body_is_not_restored():
    pose = fake_pose()
    pose.points["left_wrist"] = np.array([337., 257.])
    pose.world = {"left_shoulder": np.zeros(3), "left_wrist": np.array([0., 0., .26])}
    assert forearm_mask(SHAPE, pose, torso_polygon(pose))[269, 290] < .05


def test_semantic_chin_occlusion_does_not_include_sleeves():
    pose = fake_pose()
    labels = np.full(SHAPE, CLOTHES, np.uint8)
    labels[130:210, 302:338] = FACE_SKIN
    mask = semantic_occlusion(labels, pose, np.zeros(SHAPE, np.float32))
    assert mask[199, 319] > .95 and mask[210, 260] < .05


def test_shirt_follows_raised_elbow_without_moving_chest():
    pose = fake_pose()
    shirt = GarmentCatalog().get("top_tee_blue")
    fitter = TopGarmentFitter()
    initial = fitter.fit(SHAPE, shirt, pose)
    pose.points["left_elbow"] = np.array([166., 177.])
    raised = fitter.fit(SHAPE, shirt, pose)
    assert initial[181, 190, 3] == 0
    assert raised[181, 190, 3] == 255
    np.testing.assert_array_equal(initial[240:320, 288:352], raised[240:320, 288:352])


def test_yaw_changes_texture_sample_and_depth():
    s = np.array([-.8, 0., .8], np.float32)
    u, depth, light = ellipse_section(s, 0.)
    np.testing.assert_allclose(u, s)
    assert depth[1] > depth[0] and light[1] > light[0]
    u, depth, light = ellipse_section(s, .56)
    assert u[1] < -.1 and depth[0] > depth[2]
    assert np.all((light >= 0) & (light <= 1))


def test_mirroring_only_changes_texture_orientation():
    pose = fake_pose()
    shirt = GarmentCatalog().get("mu_red_demo")
    if shirt is None:
        pytest.skip("Optional demonstration shirt was removed")
    direct = TopGarmentFitter().fit(SHAPE, shirt, pose)
    mirrored = TopGarmentFitter(mirror_texture=True).fit(SHAPE, shirt, pose)
    expected = direct[236:301, 270:371, :3][:, ::-1]
    assert np.mean(np.abs(expected - mirrored[236:301, 270:371, :3])) < .2
    assert np.mean(np.abs(expected - direct[236:301, 270:371, :3])) > 5.


def test_partial_pose_is_for_top_only():
    pose = fake_pose()
    for side in ("left", "right"):
        pose.visibility[side+"_hip"] = 0.
    partial = RealtimeTryOnPipeline._upper_body_pose(pose, 315)
    assert partial.has(["left_hip", "right_hip"], .3)
    assert not pose.has(["left_hip", "right_hip"], .3)
    assert RealtimeTryOnPipeline._upper_body_pose(pose, 640) is pose


def test_extract_seeds_exclude_background_and_trousers_from_hard_foreground():
    pose = fake_pose()
    labels = np.zeros(SHAPE, np.uint8)
    labels[176:432, 257:383] = CLOTHES
    labels[176:197, 305:336] = FACE_SKIN
    seeds = shirt_seeds(SHAPE, pose, torso_seed_polygon(pose), labels*0, labels)
    assert seeds[241, 320] == cv2.GC_FGD
    assert seeds[188, 320] == cv2.GC_BGD
    assert seeds[310, 246] == cv2.GC_BGD
    assert seeds[398, 320] != cv2.GC_FGD


def test_warm_shirt_core_survives_colour_fallback():
    pose = fake_pose()
    seeds = shirt_seeds(SHAPE, pose, torso_seed_polygon(pose), np.full(SHAPE, 255, np.uint8), None)
    assert seeds[241, 320] == cv2.GC_FGD


def test_reject_frame_edge_and_heavily_occluded_photo():
    mask = np.zeros(SHAPE, np.uint8)
    mask[150:400, :340] = 255
    pose = fake_pose()
    with pytest.raises(GarmentExtractionError):
        check_shirt_mask(mask, pose)
    with pytest.raises(GarmentExtractionError):
        shirt_seeds(SHAPE, pose, torso_seed_polygon(pose), mask, np.zeros_like(mask))


def test_alignment_preserves_aspect_and_anchors_are_inside_alpha():
    im = np.zeros((*SHAPE, 4), np.uint8)
    im[179:402, 230:410] = [22, 55, 184, 255]
    aligned, anchors = canonicalize(im, fake_pose(), "top")
    assert aligned.shape == (640, 512, 4)
    x, y, w, h = cv2.boundingRect((aligned[..., 3] >= 128).astype(np.uint8))
    assert min(x, y) > 4 and abs(w/h - 180/223) < .01
    assert all(aligned[int(y), int(x), 3] >= 128 for x, y in anchors.values())
