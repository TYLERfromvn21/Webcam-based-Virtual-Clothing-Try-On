"""Phase 2: extract a garment from a photo (which may contain many objects and people).

Stages:
 1. Pick the largest person                              Book 6.3
 2. Region proposal from keypoints (collar-aware)        Slide Chap01 colour, Book 2.3
 2b. Person segmentation as a hard background constraint Book 6.4
 2c. Multi-class parsing: hair/skin occluders, hard bg   Book 6.4
 3. GrabCut (MRF / graph cut)                            Book 4.3, 7.5
 4. Morphology + largest connected component + holes     Book 3.3
 5. Soft alpha via trimap / distance transform           Book 10.4, 3.3.3
 6. Inpaint occluded pixels (arms/hair over the shirt)   Book 10.5
 7. Canonical rectification (TPS inverse warp)           Book 3.6, 4.1

`extract_mask` runs stages 1-6 without touching the catalog; its flags switch the optional
stages on and off so that scripts/eval_extraction.py can run an ablation for the report.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.connected_components import fill_holes, largest_component
from ..algorithms.book_ch03_image_processing.morphological_operations import clean_mask, dilate
from ..algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import build_init_mask, grabcut_from_mask
from ..algorithms.book_ch06_recognition.clothes_parsing import (
    BACKGROUND, BODY_SKIN, FACE_SKIN, HAIR, OTHERS, ClothesParser)
from ..algorithms.book_ch06_recognition.person_segmentation import PersonSegmenter
from ..algorithms.book_ch06_recognition.pose_estimation import PoseEstimator
from ..algorithms.book_ch10_computational_photography.alpha_matting_compositing import refine_alpha
from ..algorithms.book_ch10_computational_photography.image_inpainting import inpaint_missing
from ..algorithms.slide02_point_processing_filtering.antialiased_downsampling import resize_to_width
from ..config import CLOTHES_MODEL_PATH, POSE_MODEL_PATH, SEGMENTER_MODEL_PATH
from ..garment.anchor_geometry import legs_polygon, torso_polygon
from ..garment.garment_canonicalizer import canonicalize
from ..garment.garment_catalog import Garment, GarmentCatalog
from ..garment.garment_region_proposal import propose_region, skin_mask_ycrcb
from ..evaluation.fps_meter import StageTimer

log = logging.getLogger("tryon.performance")
log.setLevel(logging.INFO)

# Classes that occlude the garment (excluded from it, then inpainted if enclosed by it).
OCCLUDER_LABELS = (HAIR, BODY_SKIN, FACE_SKIN)
# Classes that can never be garment (forced to background, except inside the sure core).
HARD_BACKGROUND_LABELS = (HAIR, FACE_SKIN, OTHERS)
# After GrabCut, occluder pixels lying inside a morphological closing of the garment mask
# (hair on a shoulder, a hand in a pocket) are added back and inpainted, avoiding notches.
REPAIR_OCCLUDERS = True


class GarmentExtractionError(RuntimeError):
    """Raised with a user-friendly message when extraction cannot proceed."""


class GarmentExtractionPipeline:
    def __init__(self, catalog: GarmentCatalog | None = None) -> None:
        self.catalog = catalog
        self._pose = PoseEstimator(POSE_MODEL_PATH, "image", num_poses=4) if POSE_MODEL_PATH.exists() else None
        self._segmenter = PersonSegmenter(SEGMENTER_MODEL_PATH)
        self._parser = ClothesParser(CLOTHES_MODEL_PATH)
        self.timer = StageTimer()

    # ------------------------------------------------------------ stages 1-6
    def extract_mask(self, image_bgr: np.ndarray, category: str, max_width: int = 800, *,
                     collar: bool = True, person: bool = True, parser: bool = True) -> dict:
        """Run stages 1-6 and return the intermediate results (no catalog access).

        collar: use the collar-aware seed polygon (False = the original torso polygon).
        person: forced background outside the (grown) person mask.
        parser: multi-class parsing replaces the colour skin test and adds hard background.
        """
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
        pose = people[0]  # largest person (PoseEstimator sorts by area)
        with self.timer.measure("body_region_proposal"):
            if collar:
                polygon = propose_region(pose, category)
            else:
                polygon = torso_polygon(pose) if category == "top" else legs_polygon(pose)
        if polygon is None:
            raise GarmentExtractionError(
                "Could not see the required body parts. Use a photo showing the whole garment area.")

        labels = None
        with self.timer.measure("skin_detection"):
            skin = skin_mask_ycrcb(image)
            if parser:
                labels = self._parser.parse(image)
                if labels is not None and (labels != BACKGROUND).mean() < 0.02:
                    labels = None  # implausible parse: fall back to the colour test
                if labels is not None:
                    occluders = np.isin(labels, OCCLUDER_LABELS).astype(np.uint8) * 255
                    skin = clean_mask(occluders, open_radius=1, close_radius=3)
        with self.timer.measure("grabcut_initial_mask"):
            init = build_init_mask(image.shape[:2], polygon, skin)
            if labels is not None:
                hard = dilate(np.isin(labels, HARD_BACKGROUND_LABELS).astype(np.uint8), 1) > 0
                init[hard & (init != cv2.GC_FGD)] = cv2.GC_BGD
        person_mask = None
        if person:
            with self.timer.measure("person_segmentation_constraint"):
                person_mask = self._segmenter.segment(image)
                if self._segmenter.available:
                    # Anything clearly outside the person (backdrop, props) can never be garment.
                    # The segmenter is low-resolution, so grow its mask a little before using it.
                    grow = max(3, int(0.012 * image.shape[1]))
                    person_zone = dilate((person_mask > 0.4).astype(np.uint8), grow) > 0
                    if person_zone.mean() > 0.02:  # ignore a failed/empty segmentation
                        init[~person_zone] = cv2.GC_BGD
        with self.timer.measure("grabcut_mrf_segmentation"):
            mask = grabcut_from_mask(image, init, iterations=5)
        with self.timer.measure("morphology_components_hole_filling"):
            mask = fill_holes(largest_component(clean_mask(mask)))
            if labels is not None and REPAIR_OCCLUDERS:
                r = max(5, int(0.015 * image.shape[1]))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                mask = np.where((closed > 0) & (skin > 0), 255, mask).astype(np.uint8)
        if mask.sum() < 0.01 * 255 * mask.size:
            raise GarmentExtractionError("Segmentation failed: garment region is too small.")

        # Pixels inside the region but classified as skin/hair are occluders: inpaint them.
        occluded = ((skin > 0) & (mask > 0)).astype(np.uint8) * 255
        with self.timer.measure("occlusion_inpainting"):
            filled = inpaint_missing(image, occluded, radius=5) if occluded.any() else image
        with self.timer.measure("soft_alpha_refinement"):
            alpha = refine_alpha(mask, band_px=4, sigma=1.5)
        return {"image": image, "pose": pose, "polygon": polygon, "skin": skin, "init": init,
                "mask": mask, "person": person_mask, "labels": labels, "filled": filled,
                "alpha": alpha, "timings": self.timer.report()}

    # ------------------------------------------------------------- full run
    def run(self, image_bgr: np.ndarray, category: str, name: str, max_width: int = 800,
            return_debug: bool = False):
        if self.catalog is None:
            raise GarmentExtractionError("No garment catalog attached to the extraction pipeline.")
        data = self.extract_mask(image_bgr, category, max_width)
        bgra = np.dstack([data["filled"], (data["alpha"] * 255).astype(np.uint8)])
        with self.timer.measure("canonical_tps_warp"):
            canonical, anchors = canonicalize(bgra, data["pose"], category)
        garment = self.catalog.add_user_garment(name or f"My {category}", category, canonical, anchors)
        timings = self.timer.report()
        log.info("Photo extraction timings: %s", " | ".join(
            f"{stage}={ms:.2f} ms" for stage, ms in timings.items()))
        if return_debug:
            return garment, {"mask": data["mask"], "init": data["init"], "skin": data["skin"],
                             "person": data["person"], "labels": data["labels"],
                             "canonical": canonical}
        return garment