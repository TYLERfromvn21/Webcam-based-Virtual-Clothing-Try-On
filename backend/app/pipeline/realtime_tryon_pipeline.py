"""Real-time try-on pipeline: BGR frame in -> BGR frame with garments out.

Stages (with the source of each technique):
 1. Anti-aliased resize                      Slide Chap02 (aliasing)
 2. Pose keypoints (+ LK fallback)           Book 6.3, Book 9.3
 3. Keypoint smoothing (Kalman / EMA)        Book 9
 4. Person segmentation                      Book 6.4
 5. Project shirt surfaces / TPS for trousers Book 2.1, 2.2, 3.6, 4.1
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
from ..evaluation.experiment import landmarks, unit8
from ..evaluation.fps_meter import FpsMeter, StageTimer
from ..garment.anchor_geometry import top_anchor_points, torso_polygon
from ..garment.bottom_garment_fitter import BottomGarmentFitter
from ..garment.garment_catalog import Garment, GarmentCatalog
from ..garment.occlusion_handler import forearm_mask, needs_detail, semantic_occlusion
from ..garment.top_garment_fitter import TopGarmentFitter

log = logging.getLogger("tryon.performance")
log.setLevel(logging.INFO)
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))
    log.addHandler(_handler)
log.propagate = False

# Performance switches ------------------------------------------------------------------
# Run the person segmenter every N frames and reuse the last mask in between.
SEGMENT_EVERY = max(1, int(getattr(SETTINGS, "segment_every", 3)))
# Colour transfer on the garment's bounding box only, in float32, with the target statistics
# taken from every 3rd pixel. Same algorithm, much less data. Set False for the original path.
FAST_REINHARD = True


class RealtimeTryOnPipeline:
    trace = None
    def __init__(self, catalog: GarmentCatalog, parser=None) -> None:
        self._parser = parser
        self.catalog = catalog
        self.top_id: str | None = None
        self.bottom_id: str | None = None
        self.pose_model_ready = POSE_MODEL_PATH.exists()
        log.info("Pose model selected: %s", POSE_MODEL_PATH.name if self.pose_model_ready else "missing")
        # At low frame rates the video graph's own temporal filter can trail
        # the body by an entire frame. Use independent observations + bounded smoothing.
        self._pose = PoseEstimator(POSE_MODEL_PATH, "image") if self.pose_model_ready else None
        self._segmenter = PersonSegmenter(SEGMENTER_MODEL_PATH)
        self._smoother = KeypointSmoother(SETTINGS.smoothing_method)
        self._tracker = KeypointFlowTracker()
        self._top_fitter = TopGarmentFitter(mirror_texture=SETTINGS.mirrored_preview)
        self._misses = 0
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

    def reset_tracking(self) -> None:
        self._smoother.reset()
        self._top_fitter.reset()
        self._prev_gray = self._person = self._last_pose = None
        self._misses = 0

    # ------------------------------------------------------------------ pose
    def _estimate_pose(self, frame: np.ndarray, gray: np.ndarray) -> PoseResult | None:
        pose = None
        if self.trace:
            self.trace[0]["pose_source"] = "none"
        if self._pose is not None:
            with self.timer.measure("pose_detection"):
                people = self._pose.detect(frame)
            pose = people[0] if people else None
            if self.trace and pose:
                self.trace[0]["pose_source"] = "mediapipe"
                self.trace[0]["raw_points"] = landmarks(pose)
        now = time.perf_counter()
        dt, self._last_time = max(now - self._last_time, 1e-3), now
        if self._prev_gray is not None and (self._prev_gray.shape != gray.shape or dt > .85):
            self.reset_tracking()
        self._misses = self._misses + 1 if pose is None else 0
        if (pose is None and self._misses <= 2 and self._last_pose is not None
                and self._prev_gray is not None and dt < .40):
            # Fallback: Lucas-Kanade tracks the previous keypoints (Book 9.3).
            names = list(self._last_pose.points)
            with self.timer.measure("optical_flow"):
                new_pts, ok = self._tracker.track(
                    self._prev_gray, gray, np.array([self._last_pose.points[n] for n in names]))
            if ok.mean() > .70 and all(ok[names.index(n)] for n in ("left_shoulder", "right_shoulder")):
                # Failed flow coordinates are not valid observations.
                new_pts[~ok] = np.array([self._last_pose.points[n] for n in names])[~ok]
                if self.trace:
                    self.trace[0]["pose_source"] = "optical_flow"
                    self.trace[0]["flow_tracked"] = int(ok.sum())
                pose = PoseResult(
                    {n: p for n, p in zip(names, new_pts)}, self._last_pose.visibility,
                    self._last_pose.world, self._last_pose.image_size)
        elif pose is not None and self._last_pose is not None and self._prev_gray is not None:
            # Recover only weak torso anchors from optical flow. Fresh, confident landmarks
            # remain authoritative, so body-size changes are still driven by the pose model.
            torso_names = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
            weak_names = [n for n in torso_names if pose.visibility.get(n, 0.0) < 0.45]
            if weak_names and dt < .16:
                names = list(self._last_pose.points)
                with self.timer.measure("optical_flow"):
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
            self.reset_tracking()
            return None
        # A fixed-velocity filter lags on a sudden lean or a slow webcam. Keep
        # small-movement smoothing, but bound lag to a fraction of shoulder width.
        measured = pose.points
        if dt > .65:
            self._smoother.reset()
        with self.timer.measure("smoothing"):
            filtered = self._smoother.update(measured, dt)
        span = np.linalg.norm(measured["left_shoulder"] - measured["right_shoulder"])
        tolerance = float(np.clip(.018*span, 1.5, 5.0))
        for key, point in measured.items():
            delta = filtered[key] - point
            if delta @ delta > tolerance*tolerance:
                filtered[key] = point + delta*(tolerance / np.linalg.norm(delta))
        pose.points = filtered
        self._last_pose = pose
        return pose

    @staticmethod
    def _upper_body_pose(pose, frame_height):
        """Allow a chest-only preview if the hips are reliably *outside* the image.
        Never supply inferred hips to the trouser fitter or the extraction pipeline.
        """
        if pose.has(["left_hip", "right_hip"], .3) or not pose.has(["left_shoulder", "right_shoulder"], .72):
            return pose
        points = pose.points.copy()
        ls, rs = points["left_shoulder"], points["right_shoulder"]
        centre = (ls + rs)*.5
        span = np.linalg.norm(ls-rs)
        if span < 40 or centre[1] + 1.20*span < frame_height or abs(ls[1]-rs[1]) > .46*span:
            return pose
        if abs(pose.yaw()) > .81:
            return pose
        target = centre + np.array([0., 1.40*span])
        visibility = pose.visibility.copy()
        for side in ("left", "right"):
            key = side+"_hip"
            points[key] = target + .63*(points[side+"_shoulder"] - centre)
            visibility[key] = .31
        return PoseResult(points, visibility, pose.world, pose.image_size)

    # --------------------------------------------------------------- process
    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        self._timed_frames += 1
        if not (self.top_id or self.bottom_id or SETTINGS.debug_overlay or SETTINGS.show_pose_landmarks):
            self.reset_tracking()
            return resize_to_width(frame_bgr, SETTINGS.process_width)
        with self.timer.measure("resize"):
            frame = resize_to_width(frame_bgr, SETTINGS.process_width)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        with self.timer.measure("pose"):
            pose = self._estimate_pose(frame, gray)
        if self.trace:
            meta, arrays = self.trace
            meta.update(points=landmarks(pose),segmenter=self._segmenter.available,
                        input_hw=list(frame_bgr.shape[:2]), processed_hw=list(frame.shape[:2]))
            arrays["processed"] = frame
        self._prev_gray = gray
        out = frame.copy()
        if pose is None or (not self.top_id and not self.bottom_id):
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
            binary = (person > .28).astype(np.uint8)
            # Closing keeps small false negatives in front of a dark graphic or
            # the space between arm and torso from punching holes in the shirt.
            span = np.linalg.norm(pose.points["left_shoulder"] - pose.points["right_shoulder"])
            r = int(np.clip(span*.072, 4, 22))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (2*r+1, 2*r+1)))
            person_zone = dilate(binary, max(3, r//2)).astype(np.float32)
        top_pose = self._upper_body_pose(pose, frame.shape[0])
        if self.trace:
            arrays["person"] = unit8(person)
            meta.update(segment_fresh=stale, closing_radius=r, person_threshold=.28,
                        inferred_hips=top_pose is not pose)
        base = frame.astype(np.float32)
        result = base
        layers = [(self._bottom_fitter, self.catalog.get(self.bottom_id)),
                  (self._top_fitter, self.catalog.get(self.top_id))]
        with self.timer.measure("fit_and_blend"):
            for fitter, garment in layers:
                if garment is None:
                    continue
                fit_pose = top_pose if fitter is self._top_fitter else pose
                result = self._render_layer(result, frame, person, person_zone, fitter, garment, fit_pose)
            with self.timer.measure("forearm_mask_generation"):
                torso = torso_polygon(top_pose)
                arms = forearm_mask(frame.shape[:2], top_pose, torso)
            if self.top_id and self._top_fitter.angles.get("view")=="side":
                # A profile has very small apparent shoulder separation. Restore
                # a near forearm using trunk scale instead of that separation.
                p = top_pose.points
                l = np.linalg.norm(p["left_shoulder"]+p["right_shoulder"]-p["left_hip"]-p["right_hip"])*.5
                for side in ("left","right"):
                    e,w = side+"_elbow",side+"_wrist"
                    if top_pose.has([e,w],.5) and e in top_pose.world and top_pose.world[e][2]<-.04:
                        region = np.zeros_like(arms)
                        near_elbow = p[e]+.07*(p[w]-p[e])
                        cv2.line(region,tuple(np.rint(near_elbow).astype(int)),tuple(np.rint(p[w]).astype(int)),
                                 1.,max(3,int(l*.215)))
                        arms = np.maximum(arms,cv2.GaussianBlur(region,(0,0),1.25))
            if (self.top_id and self._parser is not None and self._parser.available and
                    (SETTINGS.live_detail == "always" or
                     (SETTINGS.live_detail == "auto" and needs_detail(top_pose)))):
                with self.timer.measure("semantic_occlusion"):
                    arms = semantic_occlusion(self._parser.parse(frame), top_pose, arms)
            if self.trace:
                arrays["arms"] = unit8(arms)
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

    def _render_layer(self, current, frame, person, person_zone, fitter, garment: Garment, pose) -> np.ndarray:
        category = getattr(fitter,"category","unknown")
        with self.timer.measure(category+"_surface"):
            layer = fitter.fit(frame.shape[:2], garment, pose, person)
        if self.trace:
            m,a = self.trace
            m["layers"][category] = False
            if category == "top":
                m["angles"] = fitter.angles
            if layer is not None:
                a[category] = np.clip(layer,0,255).astype(np.uint8)
                a[category+"_depth"] = fitter.depth
                m[category+"_renderer"] = ("elliptical" if category=="top" else
                    "articulated_legs" if fitter.depth is not None else "tps")
                m[category+"_anchors"] = {k:v.tolist() for k,v in (fitter.anchors or {}).items()}
        if layer is None:
            return current
        rgb = layer[..., :3]
        alpha = layer[..., 3] / 255.0
        if isinstance(fitter, TopGarmentFitter):
            # Protect the connected core of a well-detected torso against false
            # negatives in the binary person mask (common with dark backgrounds).
            p = pose.points
            ls, rs = p["left_shoulder"], p["right_shoulder"]
            lh, rh = p["left_hip"], p["right_hip"]
            w = ls-rs
            upper = (ls+rs)*.5
            lower = (lh+rh)*.5
            lower = lower + .18*(lower-upper)
            poly = np.array([upper-.54*w, upper+.54*w, lower+.56*w, lower-.56*w])
            zone = person_zone.copy()
            cv2.fillConvexPoly(zone, np.rint(poly).astype(np.int32), 1.)
            if fitter.angles.get("view")=="side":
                # Fill small holes internal to the rendered trunk only.
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))
                zone = cv2.morphologyEx(zone,cv2.MORPH_CLOSE,kernel)
            alpha = alpha * zone
        else:
            alpha = alpha * person_zone
        with self.timer.measure("alpha_feathering"):
            # Filter premultiplied colour with coverage, not against empty black.
            sigma = SETTINGS.alpha_feather_sigma
            if sigma > 0:
                # Transparent padding covers the Gaussian kernel. Never process
                # the entire camera canvas when the garment occupies a small ROI.
                x,y,w,h = cv2.boundingRect((alpha>0).astype(np.uint8))
                if not w or not h:
                    return current
                region = np.s_[max(y-5,0):y+h+5,max(x-5,0):x+w+5]
                local = alpha[region]
                blurred = cv2.GaussianBlur(rgb[region]*local[...,None], (0,0), min(.75,sigma))
                alpha[region] = feather_alpha(local, min(.75,sigma))
                rgb[region] = blurred/np.maximum(alpha[region][...,None],1.e-5)
        # Photometric adaptation: pull garment colour statistics towards the scene's.
        if SETTINGS.illumination_strength > 0 and alpha.sum() > 50:
            rgb = self._adapt_colors(rgb, alpha, frame)
        if self.trace:
            a[category+"_alpha"] = unit8(alpha)
            m["layers"][category] = bool(np.any(alpha>.5))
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
