"""python scripts/bench_reinhard.py  ->  cost and fidelity of the Reinhard colour step.

Compares the call pattern currently used in realtime_tryon_pipeline._render_layer with a
cheaper one (crop to the garment box, float32 only, target statistics from every 3rd pixel).
No camera or backend needed.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.algorithms.book_ch03_image_processing.mesh_warping import warp_with_control_points
from app.algorithms.slide02_point_processing_filtering.reinhard_color_transfer import reinhard_transfer
from app.garment.canonical_layout import TOP_ANCHORS

FRAME = (480, 640)
STRENGTH = 0.25  # same as SETTINGS.illumination_strength
N, WARMUP = 20, 2

texture = cv2.imread(str(ROOT / "backend/assets/garments/top_tee_blue.png"), cv2.IMREAD_UNCHANGED)
names = list(TOP_ANCHORS)
src = np.array([TOP_ANCHORS[n] for n in names], dtype=np.float64)
dst = src * 0.65 + np.array([150.0, 40.0])
layer = warp_with_control_points(texture, src, dst, FRAME, grid_step=12).astype(np.float32)
rgb, alpha = layer[..., :3], layer[..., 3] / 255.0
frame = np.random.default_rng(0).integers(0, 256, FRAME + (3,)).astype(np.uint8)  # content irrelevant for timing
print("garment pixels (alpha > 0.5):", int((alpha > 0.5).sum()), "of", FRAME[0] * FRAME[1])


def current():
    g_rgb = rgb[..., ::-1] / 255.0
    s_rgb = frame[..., ::-1] / 255.0
    adapted = reinhard_transfer(g_rgb, s_rgb, source_mask=alpha > 0.5,
                                target_mask=alpha > 0.5, strength=STRENGTH)
    return adapted[..., ::-1] * 255.0


def optimized():
    ys, xs = np.nonzero(alpha > 0.5)
    pad = 8
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, FRAME[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, FRAME[1])
    smask = alpha[y0:y1, x0:x1] > 0.5
    tmask = np.zeros_like(smask)
    tmask[::3, ::3] = smask[::3, ::3]
    k = np.float32(1 / 255.0)
    g_rgb = rgb[y0:y1, x0:x1, ::-1] * k
    s_rgb = frame[y0:y1, x0:x1, ::-1].astype(np.float32) * k
    adapted = reinhard_transfer(g_rgb, s_rgb, source_mask=smask, target_mask=tmask,
                                strength=STRENGTH)
    out = rgb.copy()
    out[y0:y1, x0:x1] = adapted[..., ::-1] * 255.0
    return out


def bench(fn):
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    return (time.perf_counter() - t0) / N * 1000


a, b = current(), optimized()
mask = alpha > 0.5
diff = np.abs(a - b)[mask]
print(f"current:   {bench(current):6.1f} ms")
print(f"optimized: {bench(optimized):6.1f} ms")
print(f"mean abs difference inside the garment: {diff.mean():.2f} / 255 (max {diff.max():.1f})")