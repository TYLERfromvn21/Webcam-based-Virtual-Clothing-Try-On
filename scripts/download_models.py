"""Download the MediaPipe model files into backend/models (run once).

If a download fails, open the URL in a browser and save the file into backend/models manually.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

MODELS = {
    "pose_landmarker_full.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "selfie_segmenter.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}
DEST = Path(__file__).resolve().parents[1] / "backend" / "models"

if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        target = DEST / name
        if target.exists():
            print(f"[skip] {name} already present")
            continue
        print(f"[download] {name} ...")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as exc:  # noqa: BLE001
            print(f"[failed] {name}: {exc}\n  Download manually: {url}\n  Save to: {target}")
