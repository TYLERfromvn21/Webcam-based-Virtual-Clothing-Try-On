"""End-to-end check of anchor geometry + TPS fitting + compositing with a synthetic pose
(no MediaPipe needed)."""
from contextlib import contextmanager

import numpy as np

from app.algorithms.book_ch06_recognition.pose_estimation import PoseResult
from app.garment.anchor_geometry import (
    bottom_anchor_points,
    top_anchor_points,
    torso_polygon,
    torso_seed_polygon,
)
from app.garment.bottom_garment_fitter import BottomGarmentFitter
from app.garment.garment_catalog import GarmentCatalog
from app.garment.garment_region_proposal import propose_region
from app.garment.top_garment_fitter import TopGarmentFitter
from app.pipeline.realtime_tryon_pipeline import RealtimeTryOnPipeline


def fake_pose(mirrored: bool = False) -> PoseResult:
    pts = {"nose": (320, 120), "left_shoulder": (260, 200), "right_shoulder": (380, 200),
           "left_elbow": (235, 280), "right_elbow": (405, 280), "left_wrist": (225, 350),
           "right_wrist": (415, 350), "left_hip": (285, 380), "right_hip": (355, 380),
           "left_knee": (280, 480), "right_knee": (360, 480), "left_ankle": (278, 590),
           "right_ankle": (362, 590)}
    if mirrored:  # image mirrored: person's "left" is now on the right of the image
        pts = {k: (640 - x, y) for k, (x, y) in pts.items()}
    p = {k: np.array(v, float) for k, v in pts.items()}
    return PoseResult(p, {k: 1.0 for k in p}, {}, (640, 640))


def test_anchor_sides_are_image_based_even_when_mirrored():
    for mirrored in (False, True):
        a = top_anchor_points(fake_pose(mirrored))
        assert a["left_shoulder"][0] < a["right_shoulder"][0]
        assert a["left_hem"][0] < a["right_hem"][0]
        b = bottom_anchor_points(fake_pose(mirrored))
        assert b["left_knee"][0] < b["right_knee"][0]


def test_top_and_bottom_layers_land_on_the_body():
    cat = GarmentCatalog()
    top, bottom = cat.get("top_tee_blue"), cat.get("bottom_jeans")
    assert top is not None and bottom is not None, "run scripts/generate_sample_garments.py first"
    pose = fake_pose()
    layer = TopGarmentFitter().fit((640, 640), top, pose)
    alpha = layer[..., 3] > 128
    ys, xs = np.nonzero(alpha)
    assert alpha.sum() > 5000
    assert 150 < ys.min() < 230 and 380 < ys.max() < 470       # shoulders .. below hips
    assert 200 < xs.min() < 280 and 360 < xs.max() < 450       # roughly shoulder width + sleeves
    legs = BottomGarmentFitter().fit((640, 640), bottom, pose)[..., 3] > 128
    ys, _ = np.nonzero(legs)
    assert ys.min() < 400 and ys.max() > 560


def test_top_fitter_uses_person_silhouette_and_accepts_person_mask():
    cat = GarmentCatalog()
    top = cat.get("top_tee_blue")
    assert top is not None, "run scripts/generate_sample_garments.py first"

    pose = fake_pose()
    person = np.zeros((640, 640), dtype=np.float32)
    person[100:450, 275:421] = 1.0
    fitter = TopGarmentFitter(enable_cylinder=False)
    base_anchors = top_anchor_points(pose)
    fitted_anchors = fitter.body_anchors(pose, person)

    assert base_anchors is not None and fitted_anchors is not None
    assert not np.array_equal(fitted_anchors["left_mid_side"], base_anchors["left_mid_side"])
    assert not np.array_equal(fitted_anchors["right_mid_side"], base_anchors["right_mid_side"])
    assert fitter.fit((640, 640), top, pose, person) is not None


def test_top_extraction_uses_collar_seed_polygon():
    pose = fake_pose()
    actual = propose_region(pose, "top")
    expected = torso_seed_polygon(pose)
    previous = torso_polygon(pose)

    assert actual is not None and expected is not None and previous is not None
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, previous)


def test_realtime_pipeline_passes_raw_person_mask_to_fitter():
    class Timer:
        @contextmanager
        def measure(self, _stage):
            yield

    class Fitter:
        received_person = None

        def fit(self, _shape, _garment, _pose, person=None):
            self.received_person = person
            return None

    pipeline = RealtimeTryOnPipeline.__new__(RealtimeTryOnPipeline)
    pipeline.timer = Timer()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    current = np.zeros((32, 32, 3), dtype=np.float32)
    person = np.full((32, 32), 0.75, dtype=np.float32)
    person_zone = (person > 0.3).astype(np.float32)
    fitter = Fitter()

    result = pipeline._render_layer(current, frame, person, person_zone, fitter, None, fake_pose())

    assert result is current
    assert fitter.received_person is person
