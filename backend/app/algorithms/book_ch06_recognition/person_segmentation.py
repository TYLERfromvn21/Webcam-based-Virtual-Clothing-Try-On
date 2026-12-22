"""Semantic (person vs background) segmentation.

Source: Szeliski Book, Section 6.4 "Semantic segmentation" (fully convolutional networks).
The soft person mask is used to (1) stop garments spilling onto the background and
(2) estimate scene colour statistics. If the model file is missing the segmenter degrades
to "everyone is foreground" so the app still runs.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class PersonSegmenter:
    def __init__(self, model_path: Path) -> None:
        self.available = False
        self._segmenter = None
        if not Path(model_path).exists():
            return
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self.available = True

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Float mask in [0, 1], shape (H, W); 1 = person."""
        h, w = frame_bgr.shape[:2]
        if not self.available:
            return np.ones((h, w), np.float32)
        rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment(image)
        masks = result.confidence_masks
        # Selfie segmenter: if two masks are returned index 1 is "person", else the single
        # mask is "person". If your output looks inverted, swap this index (see README).
        mask = masks[1] if len(masks) > 1 else masks[0]
        # Depending on MediaPipe, one channel may be (H,W) or (H,W,1).
        scores = np.asarray(mask.numpy_view(), dtype=np.float32)
        if scores.ndim == 3 and scores.shape[-1] == 1:
            scores = scores[..., 0]
        if scores.shape != (h, w):
            scores = cv2.resize(scores, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(scores, 0.0, 1.0)

    def close(self) -> None:
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None
            self.available = False
