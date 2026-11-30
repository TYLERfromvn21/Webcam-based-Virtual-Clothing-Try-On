"""Phase 2: extract a garment from a photo (which may contain many objects and people).

Stages:
 1. Pick the largest person                              Book 6.3
 2. Region proposal from keypoints + skin exclusion      Slide Chap01 colour, Book 2.3
 2b. Person segmentation as a hard background constraint Book 6.4
 3. GrabCut (MRF / graph cut)                            Book 4.3, 7.5
 4. Morphology + largest connected component + holes     Book 3.3
 5. Soft alpha via trimap / distance transform           Book 10.4, 3.3.3
 6. Inpaint occluded pixels (arms over the shirt)        Book 10.5
 7. Canonical rectification (TPS inverse warp)           Book 3.6, 4.1
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.connected_components import fill_holes, largest_component
from ..algorithms.book_ch03_image_processing.morphological_operations import clean_mask, dilate
from ..algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import build_init_mask, grabcut_from_mask
from ..algorithms.book_ch06_recognition.person_segmentation import PersonSegmenter
from ..algorithms.book_ch06_recognition.pose_estimation import PoseEstimator
from ..algorithms.book_ch10_computational_photography.alpha_matting_compositing import refine_alpha
from ..algorithms.book_ch10_computational_photography.image_inpainting import inpaint_missing
from ..algorithms.slide02_point_processing_filtering.antialiased_downsampling import resize_to_width
from ..config import POSE_MODEL_PATH, SEGMENTER_MODEL_PATH
from ..garment.garment_canonicalizer import canonicalize
from ..garment.garment_catalog import Garment, GarmentCatalog
from ..garment.garment_region_proposal import propose_region, skin_mask_ycrcb
from ..evaluation.fps_meter import StageTimer

log = logging.getLogger("tryon.performance")
log.setLevel(logging.INFO)


class GarmentExtractionError(RuntimeError):
    """Raised with a user-friendly message when extraction cannot proceed."""


class GarmentExtractionPipeline:
    def __init__(self, catalog: GarmentCatalog) -> None:
        self.catalog = catalog
        self._pose = PoseEstimator(POSE_MODEL_PATH, "image", num_poses=4) if POSE_MODEL_PATH.exists() else None
        self._segmenter = PersonSegmenter(SEGMENTER_MODEL_PATH)
        self.timer = StageTimer()

    def run(self, image_bgr: np.ndarray, category: str, name: str, max_width: int = 800,
            return_debug: bool = False):
        if category not in ("top", "bottom"):
            raise GarmentExtractionError("category must be 'top' or 'bottom'")
        if self._pose is None:
            raise GarmentExtractionError("Pose model missing. Run: python scripts/download_models.py")
        self.timer = StageTimer()  # report a fresh set of measurements for each uploaded photo
        with self.timer.measure("resize_photo"):
            image = resize_to_width(image_bgr, max_width)
        with self.timer.measure("pose_estimation_largest_person"):
            people = self._pose.detect(image)
        if not people:
            raise GarmentExtractionError("No person found in the photo.")
        pose = people[0]  # largest person
        with self.timer.measure("body_region_proposal"):
            polygon = propose_region(pose, category)
        if polygon is None:
            raise GarmentExtractionError(
                "Could not see the required body parts. Use a photo showing the whole garment area.")

        with self.timer.measure("skin_detection_ycrcb"):
            skin = skin_mask_ycrcb(image)
        with self.timer.measure("grabcut_initial_mask"):
            init = build_init_mask(image.shape[:2], polygon, skin)
        with self.timer.measure("person_segmentation_constraint"):
            person = self._segmenter.segment(image)
            if self._segmenter.available:
                # Anything clearly outside the person (backdrop, props) can never be garment.
                # The segmenter is low-resolution, so grow its mask a little before using it.
                grow = max(3, int(0.012 * image.shape[1]))
                person_zone = dilate((person > 0.4).astype(np.uint8), grow) > 0
                if person_zone.mean() > 0.02:  # ignore a failed/empty segmentation
                    init[~person_zone] = cv2.GC_BGD
        with self.timer.measure("grabcut_mrf_segmentation"):
            mask = grabcut_from_mask(image, init, iterations=5)
        with self.timer.measure("morphology_components_hole_filling"):
            mask = fill_holes(largest_component(clean_mask(mask)))
        if mask.sum() < 0.01 * 255 * mask.size:
            raise GarmentExtractionError("Segmentation failed: garment region is too small.")

        # Pixels inside the region but classified as skin are occluders (hands, arms): inpaint them.
        occluded = ((skin > 0) & (mask > 0)).astype(np.uint8) * 255
        with self.timer.measure("occlusion_inpainting"):
            filled = inpaint_missing(image, occluded, radius=5) if occluded.any() else image
        with self.timer.measure("soft_alpha_refinement"):
            alpha = refine_alpha(mask, band_px=4, sigma=1.5)
        bgra = np.dstack([filled, (alpha * 255).astype(np.uint8)])

        with self.timer.measure("canonical_tps_warp"):
            canonical, anchors = canonicalize(bgra, pose, category)
        garment = self.catalog.add_user_garment(name or f"My {category}", category, canonical, anchors)
        timings = self.timer.report()
        log.info("Photo extraction timings: %s", " | ".join(
            f"{stage}={ms:.2f} ms" for stage, ms in timings.items()))
        if return_debug:
            return garment, {"mask": mask, "init": init, "skin": skin, "person": person,
                             "canonical": canonical}
        return garment