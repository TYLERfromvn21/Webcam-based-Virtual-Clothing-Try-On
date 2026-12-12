"""Human pose estimation (deep CNN keypoint detector via MediaPipe Pose Landmarker).

Source: Szeliski Book, Chapter 5.4 "Convolutional neural networks" and Section 6.4.5 "Pose
estimation". This is the DEEP branch of the project; the classical
branch (template matching, Slide Chap03) is used as the baseline to compare against.

Keypoints are returned in pixel coordinates by NAME. Left/right naming follows MediaPipe
(the person's own left), but downstream code orders pairs by x so mirrored video is safe.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LANDMARK_INDEX = {
    "nose": 0,
    "left_eye_inner": 1, "left_eye": 2, "left_eye_outer": 3,
    "right_eye_inner": 4, "right_eye": 5, "right_eye_outer": 6,
    "left_ear": 7, "right_ear": 8,
    "mouth_left": 9, "mouth_right": 10,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

POSE_CONNECTIONS = (
    ("left_eye_inner", "left_eye"), ("left_eye", "left_eye_outer"),
    ("right_eye_inner", "right_eye"), ("right_eye", "right_eye_outer"),
    ("left_eye_outer", "left_ear"), ("right_eye_outer", "right_ear"),
    ("mouth_left", "mouth_right"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_wrist", "left_pinky"), ("left_wrist", "left_index"),
    ("left_wrist", "left_thumb"),
    ("right_wrist", "right_pinky"), ("right_wrist", "right_index"),
    ("right_wrist", "right_thumb"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_foot_index"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"), ("right_heel", "right_foot_index"),
)


@dataclass
class PoseResult:
    """Keypoints of one detected person."""

    points: dict[str, np.ndarray]               # name -> (x, y) pixels
    visibility: dict[str, float]                # name -> [0, 1]
    world: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (x, y, z) metres
    image_size: tuple[int, int] = (0, 0)        # (width, height)
    person_mask: np.ndarray | None = None      # float foreground confidence, when requested

    def has(self, names: list[str], min_visibility: float = 0.5) -> bool:
        return all(n in self.points and self.visibility.get(n, 0.0) >= min_visibility for n in names)

    def area(self) -> float:
        pts = np.array(list(self.points.values()))
        return float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])) if len(pts) else 0.0

    def yaw(self) -> float:
        """Body yaw (radians) from the depth difference between the shoulders in world space.
        0 = facing the camera; the sign tells which shoulder is closer. Returns 0 when world
        landmarks are unavailable."""
        l, r = self.world.get("left_shoulder"), self.world.get("right_shoulder")
        if l is None or r is None:
            return 0.0
        return float(np.arctan2(r[2] - l[2], abs(r[0] - l[0]) + 1e-6))


class PoseEstimator:
    """Thin wrapper around mediapipe.tasks PoseLandmarker (lazy import)."""

    def __init__(self, model_path: Path, running_mode: str = "video", num_poses: int = 1,
                 *, segmentation: bool = False) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Pose model not found at {model_path}. Run: python scripts/download_models.py"
            )
        self._mp = mp
        self._video = running_mode == "video"
        mode = vision.RunningMode.VIDEO if self._video else vision.RunningMode.IMAGE
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=segmentation,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray) -> list[PoseResult]:
        """Return detected people, largest first."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)

        people: list[PoseResult] = []
        for i, lms in enumerate(result.pose_landmarks):
            world = result.pose_world_landmarks[i] if i < len(result.pose_world_landmarks) else None
            pts, vis, wrl = {}, {}, {}
            for name, idx in LANDMARK_INDEX.items():
                lm = lms[idx]
                pts[name] = np.array([lm.x * w, lm.y * h], dtype=np.float64)
                vis[name] = float(lm.visibility if lm.visibility is not None else 1.0)
                if world is not None:
                    wrl[name] = np.array([world[idx].x, world[idx].y, world[idx].z])
            mask = None
            if result.segmentation_masks and i < len(result.segmentation_masks):
                mask = result.segmentation_masks[i].numpy_view().reshape(h, w).copy()
            people.append(PoseResult(pts, vis, wrl, (w, h), mask))
        people.sort(key=lambda p: p.area(), reverse=True)
        return people

    def close(self) -> None:
        self._landmarker.close()
