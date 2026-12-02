"""Real-time try-on pipeline: BGR frame in -> BGR frame with garments out.

Stages (with the source of each technique):
 1. Anti-aliased resize                      Slide Chap02 (aliasing)
 2. Pose keypoints (+ LK fallback)           Book 6.3, Book 9.3
 3. Keypoint smoothing (Kalman / EMA)        Book 9
 4. Person segmentation                      Book 6.4
 5. Garment fitting: TPS warp + 2.5D shading Book 2.1, 2.2, 3.6, 4.1
 6. Illumination matching (Reinhard)         Slide Chap02
 7. Soft alpha + compositing                 Book 10.4 (optionally Laplacian blend, 3.5.5)
 8. Forearm occlusion                        Book 10.4 / 6.4
"""
from __future__ import annotations

import time
import logging

import cv2
import numpy as np

from ..algorithms.book_ch03_image_processing.laplacian_pyramid_blending import laplacian_blend
from ..algorithms.book_ch03_image_processing.morphological_operations import dilate
from ..algorithms.book_ch06_recognition.person_segmentation import PersonSegmenter
from ..algorithms.book_ch06_recognition.pose_estimation import (
    POSE_CONNECTIONS, PoseEstimator, PoseResult,
)
from ..algorithms.book_ch09_motion.keypoint_smoothing import KeypointSmoother
from ..algorithms.book_ch09_motion.lucas_kanade_tracker import KeypointFlowTracker
from ..algorithms.book_ch10_computational_photography.alpha_matting_compositing import (
    composite_over, feather_alpha)
from ..algorithms.slide01_image_formation.thin_lens_field_of_view import (
    estimate_distance_from_width, focal_length_in_pixels)
from ..algorithms.slide02_point_processing_filtering.antialiased_downsampling import resize_to_width
from ..algorithms.slide02_point_processing_filtering.reinhard_color_transfer import reinhard_transfer
from ..config import POSE_MODEL_PATH, SEGMENTER_MODEL_PATH, SETTINGS
from ..evaluation.fps_meter import FpsMeter, StageTimer
from ..garment.anchor_geometry import top_anchor_points, torso_polygon
from ..garment.bottom_garment_fitter import BottomGarmentFitter
from ..garment.garment_catalog import Garment, GarmentCatalog
from ..garment.occlusion_handler import forearm_mask
from ..garment.top_garment_fitter import TopGarmentFitter

log = logging.getLogger("tryon.performance")
log.setLevel(logging.INFO)
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    log.addHandler(_handler)
log.propagate = False

# Performance switches ------------------------------------------------------------------
# Run the person segmenter every N frames and reuse the last mask in between. Reads
# SETTINGS.segment_every if you add that field to config.py, otherwise defaults to 3.
SEGMENT_EVERY = max(1, int(getattr(SETTINGS, "segment_every", 3)))
# Colour transfer on the garment's bounding box only, in float32, with the target statistics
# taken from every 3rd pixel. Same algorithm, much less data. Set False for the original path.
FAST_REINHARD = True


class RealtimeTryOnPipeline:
    def __init__(self, catalog: GarmentCatalog) -> None:
        self.catalog = catalog
        self.top_id: str | None = None
        self.bottom_id: str | None = None
        self.pose_model_ready = POSE_MODEL_PATH.exists()
        log.info("Pose model selected: %s", POSE_MODEL_PATH.name if self.pose_model_ready else "missing")
        self._pose = PoseEstimator(POSE_MODEL_PATH, "video") if self.pose_model_ready else None
        self._segmenter = PersonSegmenter(SEGMENTER_MODEL_PATH)
        self._smoother = KeypointSmoother(SETTINGS.smoothing_method)
        self._tracker = KeypointFlowTracker()
        self._top_fitter = TopGarmentFitter()
        self._bottom_fitter = BottomGarmentFitter()
        self._prev_gray: np.ndarray | None = None
        self._last_pose: PoseResult | None = None
        self._last_time = time.perf_counter()
        self._person: np.ndarray | None = None  # last person mask, reused between segmentations
        self.fps = FpsMeter()
        self.timer = StageTimer()
        self._timed_frames = 0

    def select(self, top_id: str | None, bottom_id: str | None) -> None:
        self.top_id, self.bottom_id = top_id, bottom_id

    # ------------------------------------------------------------------ pose
    def _estimate_pose(self, frame: np.ndarray, gray: np.ndarray) -> PoseResult | None:
        pose = None
        if self._pose is not None:
            people = self._pose.detect(frame)
            pose = people[0] if people else None
        now = time.perf_counter()
        dt, self._last_time = max(now - self._last_time, 1e-3), now
        if pose is None and self._last_pose is not None and self._prev_gray is not None:
            # Fallback: Lucas-Kanade tracks the previous keypoints (Book 9.3).
            names = list(self._last_pose.points)
            new_pts, ok = self._tracker.track(
                self._prev_gray, gray, np.array([self._last_pose.points[n] for n in names]))
            if ok.mean() > 0.7:
                pose = PoseResult(
                    {n: p for n, p in zip(names, new_pts)}, self._last_pose.visibility,
                    self._last_pose.world, self._last_pose.image_size)
        elif pose is not None and self._last_pose is not None and self._prev_gray is not None:
            # Recover only weak torso anchors from optical flow. Fresh, confident landmarks
            # remain authoritative, so body-size changes are still driven by the pose model.
            torso_names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
            weak_names = [n for n in torso_names if pose.visibility.get(n, 0.0) < 0.45]
            if weak_names:
                names = list(self._last_pose.points)
                tracked, ok = self._tracker.track(
                    self._prev_gray, gray,
                    np.array([self._last_pose.points[n] for n in names]),
                )
                indices = {name: i for i, name in enumerate(names)}
                h, w = gray.shape
                for name in weak_names:
                    i = indices[name]
                    x, y = tracked[i]
                    if ok[i] and 0 <= x < w and 0 <= y < h:
                        pose.points[name] = tracked[i].astype(np.float64)
                        pose.visibility[name] = max(pose.visibility.get(name, 0.0), 0.35)
        if pose is None:
            self._smoother.reset()
            self._last_pose = None
            return None
        pose.points = self._smoother.update(pose.points, dt)
        self._last_pose = pose
        return pose

    # --------------------------------------------------------------- process
    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        self._timed_frames += 1
        with self.timer.measure("resize"):
            frame = resize_to_width(frame_bgr, SETTINGS.process_width)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        with self.timer.measure("pose"):
            pose = self._estimate_pose(frame, gray)
        self._prev_gray = gray
        out = frame.copy()
        if pose is None:
            self._person = None  # do not reuse a stale mask once the person is lost
            self._hud(out, pose, self.fps.tick())
            self._log_timing_window()
            return out

        with self.timer.measure("segment"):
            stale = (self._person is None or self._person.shape != frame.shape[:2]
                     or self._timed_frames % SEGMENT_EVERY == 0)
            if stale:
                self._person = self._segmenter.segment(frame)
            person = self._person
        with self.timer.measure("person_mask_dilation"):
            # Computed once per frame and shared by the bottom and top layers.
            person_zone = dilate((person > 0.3).astype(np.uint8), 6).astype(np.float32)
        base = frame.astype(np.float32)
        result = base.copy()
        layers = [(self._bottom_fitter, self.catalog.get(self.bottom_id)),
                  (self._top_fitter, self.catalog.get(self.top_id))]
        with self.timer.measure("fit_and_blend"):
            for fitter, garment in layers:
                if garment is None:
                    continue
                result = self._render_layer(result, frame, person_zone, fitter, garment, pose)
            with self.timer.measure("forearm_mask_generation"):
                torso = torso_polygon(pose)
                arms = forearm_mask(frame.shape[:2], pose, torso)
            if arms.max() > 0:
                with self.timer.measure("forearm_occlusion_composite"):
                    result = composite_over(base, arms, result)  # re-paste original forearm pixels
        out = np.clip(result, 0, 255).astype(np.uint8)
        self._hud(out, pose, self.fps.tick())
        self._log_timing_window()
        return out

    def _log_timing_window(self) -> None:
        # Print one rolling summary every 10 frames so it appears quickly during testing.
        if self._timed_frames % 10:
            return
        timings = self.timer.report(reset=True)
        summary = " | ".join(f"{stage}={ms:.2f} ms" for stage, ms in timings.items())
        log.info("Pipeline average over 10 frames: %s", summary, stacklevel=2)

    def _adapt_colors(self, rgb: np.ndarray, alpha: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """Photometric adaptation: pull garment colour statistics towards the scene's.

        `rgb` is the warped garment in BGR 0..255 (float32), `alpha` its opacity in [0, 1],
        `frame` the uint8 BGR camera frame. Returns BGR 0..255 with the garment adapted.
        """
        if not FAST_REINHARD:
            g_rgb = rgb[..., ::-1] / 255.0
            s_rgb = frame[..., ::-1] / 255.0
            with self.timer.measure("reinhard_color_transfer"):
                adapted = reinhard_transfer(g_rgb, s_rgb, source_mask=alpha > 0.5,
                                            target_mask=alpha > 0.5,
                                            strength=SETTINGS.illumination_strength)
            return adapted[..., ::-1] * 255.0

        ys, xs = np.nonzero(alpha > 0.5)
        if ys.size == 0:
            return rgb
        pad = 8
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, alpha.shape[0])
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, alpha.shape[1])
        smask = alpha[y0:y1, x0:x1] > 0.5
        tmask = np.zeros_like(smask)
        tmask[::3, ::3] = smask[::3, ::3]  # target statistics from a thinned pixel set
        k = np.float32(1 / 255.0)
        g_rgb = rgb[y0:y1, x0:x1, ::-1] * k
        s_rgb = frame[y0:y1, x0:x1, ::-1].astype(np.float32) * k
        with self.timer.measure("reinhard_color_transfer"):
            adapted = reinhard_transfer(g_rgb, s_rgb, source_mask=smask, target_mask=tmask,
                                        strength=SETTINGS.illumination_strength)
        out = rgb.copy()
        out[y0:y1, x0:x1] = adapted[..., ::-1] * 255.0
        return out

    def _render_layer(self, current, frame, person_zone, fitter, garment: Garment, pose) -> np.ndarray:
        with self.timer.measure("garment_fit_tps_and_2_5d"):
            layer = fitter.fit(frame.shape[:2], garment, pose)
        if layer is None:
            return current
        rgb = layer[..., :3]
        alpha = layer[..., 3] / 255.0
        alpha = alpha * person_zone  # person mask, already dilated once per frame
        with self.timer.measure("alpha_feathering"):
            alpha = feather_alpha(alpha, SETTINGS.alpha_feather_sigma)
        # Photometric adaptation: pull garment colour statistics towards the scene's.
        if SETTINGS.illumination_strength > 0 and alpha.sum() > 50:
            rgb = self._adapt_colors(rgb, alpha, frame)
        if SETTINGS.use_pyramid_blend:
            with self.timer.measure("laplacian_pyramid_blend"):
                return laplacian_blend(rgb.astype(np.float32), current, alpha, levels=4)
        with self.timer.measure("alpha_compositing"):
            return composite_over(rgb, alpha, current)

    def _hud(self, img: np.ndarray, pose: PoseResult | None, fps: float) -> None:
        if not SETTINGS.debug_overlay and not SETTINGS.show_pose_landmarks and pose is not None:
            return
        if SETTINGS.debug_overlay:
            text = f"{fps:.1f} fps"
            if pose is None:
                text += " | no person detected" if self.pose_model_ready else " | pose model missing"
            else:
                sw = abs(pose.points["left_shoulder"][0] - pose.points["right_shoulder"][0])
                f_px = focal_length_in_pixels(img.shape[1], np.deg2rad(60))
                text += f" | ~{estimate_distance_from_width(max(sw, 1), 0.40, f_px):.1f} m"
            cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2, cv2.LINE_AA)
        if pose is None or not SETTINGS.show_pose_landmarks:
            return

        for start, end in POSE_CONNECTIONS:
            if pose.has([start, end], 0.25):
                a = tuple(np.round(pose.points[start]).astype(int))
                b = tuple(np.round(pose.points[end]).astype(int))
                cv2.line(img, a, b, (0, 220, 255), 1, cv2.LINE_AA)

        labels = {
            "nose": "N", "left_shoulder": "LS", "right_shoulder": "RS",
            "left_elbow": "LE", "right_elbow": "RE",
            "left_wrist": "LW", "right_wrist": "RW",
            "left_hip": "LH", "right_hip": "RH",
            "left_knee": "LK", "right_knee": "RK",
            "left_ankle": "LA", "right_ankle": "RA",
        }
        for name, point in pose.points.items():
            x, y = np.round(point).astype(int)
            visibility = pose.visibility.get(name, 0.0)
            color = (0, 255, 0) if visibility >= 0.5 else (0, 0, 255)
            cv2.circle(img, (x, y), 3, color, -1, cv2.LINE_AA)
            if name in labels:
                cv2.putText(img, f"{labels[name]} {visibility:.1f}", (x + 5, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

        anchors = top_anchor_points(pose)
        if anchors:
            anchor_labels = {
                "neck_center": "NC", "left_shoulder": "ALS", "right_shoulder": "ARS",
                "left_sleeve_end": "ALC", "right_sleeve_end": "ARC",
                "left_mid_side": "ALM", "right_mid_side": "ARM",
                "left_hem": "ALH", "right_hem": "ARH",
            }
            for name, point in anchors.items():
                x, y = np.round(point).astype(int)
                cv2.circle(img, (x, y), 5, (255, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(img, anchor_labels.get(name, name), (x + 5, y + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1, cv2.LINE_AA)