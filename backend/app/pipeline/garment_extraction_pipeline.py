"""Extract a canonical garment texture from a wearer or product photo.

Stages:
 1. Pick the largest person                              Book 6.4.5
 2. Region proposal from keypoints + skin exclusion      Slide Chap01 colour, Book 2.3
 2b. Person segmentation as a hard background constraint Book 6.4
 3. GrabCut (MRF / graph cut)                            Book 4.3, 7.5
 4. Morphology + largest connected component + holes     Book 3.3
 5. Soft alpha via trimap / distance transform           Book 10.4, 3.3.3
 6. Inpaint occluded pixels (arms over the shirt)        Book 10.5.1
 7. Canonical rectification (TPS inverse warp)           Book 3.6, 4.1
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.connected_components import fill_holes, largest_component
from ..algorithms.book_ch03_image_processing.distance_transform import extend_colors, feather_from_mask
from ..algorithms.book_ch03_image_processing.morphological_operations import clean_mask, dilate, erode
from ..algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import (
    border_background, build_init_mask, grabcut_from_mask,
)
from ..algorithms.book_ch06_recognition.person_segmentation import PersonSegmenter
from ..algorithms.book_ch06_recognition.pose_estimation import POSE_CONNECTIONS, PoseEstimator
from ..algorithms.book_ch10_computational_photography.image_inpainting import inpaint_missing
from ..algorithms.slide02_point_processing_filtering.antialiased_downsampling import resize_to_width
from ..config import POSE_MODEL_PATH, SEGMENTER_MODEL_PATH
from ..garment.canonical_layout import ANCHORS
from ..garment.garment_canonicalizer import canonicalize, canonicalize_product, normalize_cutout
from ..garment.garment_catalog import Garment, GarmentCatalog
from ..garment.garment_region_proposal import exposed_skin, propose_region
from ..evaluation.fps_meter import StageTimer

log = logging.getLogger("tryon.performance")
log.setLevel(logging.INFO)


class GarmentExtractionError(RuntimeError):
    """Raised with a user-friendly message when extraction cannot proceed."""


class GarmentExtractionPipeline:
    def __init__(self, catalog: GarmentCatalog | None = None) -> None:
        self.catalog = catalog
        self._pose = (PoseEstimator(POSE_MODEL_PATH, "image", num_poses=4, segmentation=True)
                      if POSE_MODEL_PATH.exists() else None)
        self._segmenter = PersonSegmenter(SEGMENTER_MODEL_PATH)
        self.timer = StageTimer()

    def run(self, image_bgr: np.ndarray, category: str, name: str, max_width: int = 800,
            return_debug: bool = False, *, source: str = "person"):
        if self.catalog is None:
            raise RuntimeError("A garment catalog is required to save an extraction.")
        debug = {} if return_debug else None
        canonical, anchors = self.extract(image_bgr, category, max_width, source=source, debug=debug)
        garment = self.catalog.add_user_garment(name or f"My {category}", category, canonical, anchors)
        log.info("Photo extraction timings: %s", " | ".join(
            f"{stage}={ms:.2f} ms" for stage, ms in self.timer.report().items()))
        return (garment, debug) if return_debug else garment

    def extract(
        self, image_bgr: np.ndarray, category: str, max_width: int = 800, *,
        source: str = "person", debug: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
        """Return a canonical texture and optionally collect completed stages."""
        self.timer = StageTimer()
        if category not in ("top", "bottom"):
            raise GarmentExtractionError("category must be 'top' or 'bottom'")
        if source not in ("person", "product"):
            raise GarmentExtractionError("Choose a photo of a person or of the garment by itself.")
        if min(image_bgr.shape[:2]) < 24:
            raise GarmentExtractionError("The photo is too small. Use a larger image.")
        if image_bgr.dtype == np.uint16:
            image_bgr = (image_bgr / 257).astype(np.uint8)
        with self.timer.measure("resize_photo"):
            image = resize_to_width(image_bgr, max_width)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if debug is not None:
            debug["input"] = image
        if source == "product":
            opaque = image.shape[2] != 4 or not np.any(image[..., 3] < 32)
            if opaque and self._pose is not None:
                people = self._pose.detect(np.ascontiguousarray(image[..., :3]))
                if any(p.has(["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"], 0.60)
                       for p in people):
                    raise GarmentExtractionError("This photo shows a wearer. Select On a person.")
            try:
                with self.timer.measure("canonical_product"):
                    canonical, mask = canonicalize_product(image, category)
            except (ValueError, cv2.error) as exc:
                raise GarmentExtractionError(
                    "Use a centered garment on a plain background or a transparent PNG.") from exc
            if debug is not None:
                debug.update(mask=mask, canonical=canonical)
            return canonical, ANCHORS[category]
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if self._pose is None:
            raise GarmentExtractionError("Pose model missing. Run: python scripts/download_models.py")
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
        if debug is not None:
            region = image.copy()
            for start, end in POSE_CONNECTIONS:
                if pose.has([start, end], 0.5):
                    a, b = (tuple(np.rint(pose.points[n]).astype(int)) for n in (start, end))
                    cv2.line(region, a, b, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.polylines(region, [polygon.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
            debug["region"] = region

        with self.timer.measure("skin_detection_ycrcb"):
            skin = exposed_skin(image, pose)
        with self.timer.measure("grabcut_initial_mask"):
            scale = min(image.shape[:2])
            init = build_init_mask(image.shape[:2], polygon, skin,
                                   max(3, round(0.024*scale)), max(5, round(0.045*scale)))
            if category == "top":
                hip_y = min(pose.points["left_hip"][1], pose.points["right_hip"][1])
                shoulder_y = min(pose.points["left_shoulder"][1], pose.points["right_shoulder"][1])
                uncertain_hem = max(0, round(hip_y - 0.15 * (hip_y - shoulder_y)))
                hem = init[uncertain_hem:]
                hem[hem == cv2.GC_FGD] = cv2.GC_PR_FGD
        with self.timer.measure("person_segmentation_constraint"):
            person = pose.person_mask
            if person is None:
                person = self._segmenter.segment(image)
            # Grow the foreground a little to allow for uncertainty at the silhouette.
            grow = max(3, int(0.012 * image.shape[1]))
            person_zone = dilate((person > 0.4).astype(np.uint8), grow) > 0
            if person_zone.mean() > 0.02:  # ignore a failed/empty segmentation
                init[~person_zone] = cv2.GC_BGD
            connected_background, border_distance = border_background(image, tolerance=9.)
            # Apply the color cue only if most of the confident garment core
            # contrasts with the background.
            core = init == cv2.GC_FGD
            if core.any() and connected_background[core].mean() < 0.20:
                if category == "top":
                    shoulders = np.array([pose.points[f"{side}_shoulder"] for side in ("left", "right")])
                    hips = np.array([pose.points[f"{side}_hip"] for side in ("left", "right")])
                    upper, lower = shoulders.mean(axis=0), hips.mean(axis=0)
                    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
                    level = (y - upper[1]) / max(lower[1] - upper[1], 1.)
                    axis_x = upper[0] + np.clip(level, 0., 1.) * (lower[0] - upper[0])
                    side = np.abs(x - axis_x) > 0.33 * abs(shoulders[0, 0] - shoulders[1, 0])
                    # A hand against the hip can enclose background under the
                    # sleeve. Protect the chest print from this color-only cue.
                    gaps = ((border_distance < 7.) & side & (level > 0.42)).astype(np.uint8)
                    _, labels, stats, _ = cv2.connectedComponentsWithStats(gaps)
                    broad_gaps = stats[:, cv2.CC_STAT_AREA] > 0.00045 * scale**2
                    broad_gaps[0] = False
                    connected_background |= broad_gaps[labels]
                init[connected_background] = cv2.GC_BGD
            else:
                connected_background = None
        if debug is not None:
            debug.update(init=init, skin=skin, person=person)
        with self.timer.measure("grabcut_mrf_segmentation"):
            try:
                raw_mask = grabcut_from_mask(image, init, iterations=5)
            except (ValueError, cv2.error) as exc:
                raise GarmentExtractionError(
                    "Could not separate the garment from the background. Try another photo.") from exc
        with self.timer.measure("morphology_components_hole_filling"):
            mask = fill_holes(largest_component(clean_mask(raw_mask)))
            if connected_background is not None:
                mask[connected_background] = 0
            edge_skin = (skin > 0) & (erode(mask, 5) == 0)
            mask[edge_skin] = 0
            mask = largest_component(mask)
        if debug is not None:
            debug.update(grabcut=raw_mask, mask=mask)
        if mask.sum() < 0.01 * 255 * mask.size:
            raise GarmentExtractionError("Segmentation failed: garment region is too small.")

        occluded = ((skin > 0) & (mask > 0)).astype(np.uint8) * 255
        with self.timer.measure("occlusion_inpainting"):
            filled = image
            valid = (mask > 0) & (occluded == 0)
            if occluded.any() and valid.any():
                extended = extend_colors(image, valid)
                filled = inpaint_missing(extended, occluded, radius=5)
        with self.timer.measure("soft_alpha_refinement"):
            alpha = feather_from_mask(mask, width_px=2.5)
        bgra = np.dstack([filled, (alpha * 255).astype(np.uint8)])
        if debug is not None:
            debug.update(occluded=occluded, filled=filled, alpha=alpha, cutout=bgra)

        with self.timer.measure("canonical_texture"):
            try:
                if category == "top":
                    canonical, anchors = normalize_cutout(bgra, mask, category), ANCHORS[category]
                else:
                    canonical, anchors = canonicalize(bgra, pose, category)
            except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                raise GarmentExtractionError("Use a photo showing the front of the garment.") from exc
        if debug is not None:
            debug["canonical"] = canonical
        if np.count_nonzero(canonical[..., 3] > 127) < 0.02 * canonical[..., 3].size:
            raise GarmentExtractionError("Too little garment detail survived. Use a clear front-facing photo.")
        return canonical, anchors
