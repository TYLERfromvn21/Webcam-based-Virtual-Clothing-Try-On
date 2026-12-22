"""Multi-class person parsing: background / hair / body-skin / face-skin / clothes / others.

Source: Szeliski Book, Section 6.4 "Semantic segmentation". Unlike the two-class selfie
segmenter (person vs background), this model labels every pixel with one of six classes, so
hair, skin and accessories can be separated from clothing. Used for photo extraction and optional live occlusion refinement.

Model: selfie_multiclass_256x256.tflite (see scripts/download_models.py).
If the model file is missing, `available` is False and parse() returns None, so callers
fall back to the colour-based skin test.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Class indices of MediaPipe's multi-class selfie segmentation model.
BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHERS = range(6)
LABEL_NAMES = ("background", "hair", "body-skin", "face-skin", "clothes", "others")


class ClothesParser:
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
            output_category_mask=False,   # the category mask is display-scaled; use scores instead
            output_confidence_masks=True,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self.available = True

    def parse(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """(H, W) uint8 label map with the class indices above, or None if unavailable.

        Uses the per-class confidence masks and takes the arg-max. (MediaPipe's category mask
        is not guaranteed to hold plain class indices: values such as 170 = 4 * 255 / 6 occur.)
        """
        if not self.available:
            return None
        h, w = image_bgr.shape[:2]
        rgb = np.ascontiguousarray(image_bgr[..., ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment(image)
        masks = result.confidence_masks
        if masks is None or len(masks) != len(LABEL_NAMES):
            return None  # not the 6-class model: let the caller fall back
        scores = []
        for mask in masks:
            score = np.asarray(mask.numpy_view(), dtype=np.float32).squeeze()
            if score.ndim != 2:
                return None
            if score.shape != (h, w):
                score = cv2.resize(score, (w, h), interpolation=cv2.INTER_LINEAR)
            scores.append(score)
        return np.argmax(np.stack(scores, axis=-1), axis=-1).astype(np.uint8)

    def close(self) -> None:
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None
            self.available = False
