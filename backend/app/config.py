"""Central configuration for the backend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = BACKEND_ROOT / "assets"
BUILTIN_GARMENT_DIR = ASSETS_DIR / "garments"
USER_GARMENT_DIR = ASSETS_DIR / "user_garments"
MODELS_DIR = BACKEND_ROOT / "models"

POSE_MODEL_FULL_PATH = MODELS_DIR / "pose_landmarker_full.task"
POSE_MODEL_LITE_PATH = MODELS_DIR / "pose_landmarker_lite.task"
# Prefer the more accurate model when present; keep Lite as a local fallback.
POSE_MODEL_PATH = POSE_MODEL_FULL_PATH if POSE_MODEL_FULL_PATH.exists() else POSE_MODEL_LITE_PATH
# POSE_MODEL_PATH = POSE_MODEL_LITE_PATH
SEGMENTER_MODEL_PATH = MODELS_DIR / "selfie_segmenter.tflite"

CLOTHES_MODEL_PATH = MODELS_DIR / "selfie_multiclass_256x256.tflite"


@dataclass(frozen=True)
class Settings:
    """Runtime tunables. Change here instead of scattering magic numbers."""

    host: str = "127.0.0.1"
    port: int = 8000

    # Slide 02: anti-aliased down-sampling before heavy processing.
    process_width: int = 640

    segment_every: int = 1  # run segmentation every N frames (1 = every frame)

    # The Flutter preview in the supplied recording flips the returned frame.
    # Set TRYON_MIRRORED_PREVIEW=0 for direct JPEG output / non-mirrored clients.
    mirrored_preview: bool = os.getenv("TRYON_MIRRORED_PREVIEW", "1").lower() not in ("0", "false", "off")

    # "auto" runs the clothing parser only for likely occlusions.
    # "off" uses fast landmarks only, "always" favours detailed occlusion.
    live_detail: str = os.getenv("TRYON_DETAIL", "auto").lower()

    # Photometric adaptation strength (0 = off, 1 = full Reinhard transfer).
    illumination_strength: float = 0.0

    # Soft edge width (pixels) for garment alpha (Book 10.4).
    alpha_feather_sigma: float = 0.85

    # Use the slower Laplacian-pyramid blend (Book 3.5.5) instead of plain alpha.
    use_pyramid_blend: bool = False

    # Keypoint smoothing: "kalman" (Book 9) or "ema".
    smoothing_method: str = "kalman"

    # Minimum landmark visibility for a keypoint to be trusted.
    min_visibility: float = 0.5

    # Draw the pose skeleton and garment fitting anchors on the output for debugging.
    show_pose_landmarks: bool = False

    # Draw the FPS and estimated distance HUD.
    debug_overlay: bool = False


SETTINGS = Settings()
