"""python scripts/bench_fit.py  ->  mean milliseconds of the garment-fit building blocks.

Run it on each laptop BEFORE and AFTER the optimisation edits. No camera or backend needed.
Works with both the old and the new mesh_warping / cylinder_pseudo3d (it detects the new API).
"""
import inspect
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.algorithms.book_ch03_image_processing import mesh_warping
from app.garment import cylinder_pseudo3d
from app.garment.canonical_layout import TOP_ANCHORS

FRAME = (480, 640)  # (h, w), same as the live pipeline at process_width=640
N, WARMUP = 30, 3


def bench(fn):
    for _ in range(WARMUP):
        fn()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    return (time.perf_counter() - t0) / N * 1000


texture = cv2.imread(str(ROOT / "backend/assets/garments/top_tee_blue.png"), cv2.IMREAD_UNCHANGED)
assert texture is not None and texture.shape[2] == 4, "expected a BGRA garment PNG"
th, tw = texture.shape[:2]

names = list(TOP_ANCHORS)
src = np.array([TOP_ANCHORS[n] for n in names], dtype=np.float64)
dst = src * 0.65 + np.array([150.0, 40.0])  # a plausible torso placement inside the frame

# ROI: the transformed texture corners plus a 20% margin.
corners = np.array([[0, 0], [tw, 0], [0, th], [tw, th]]) * 0.65 + np.array([150.0, 40.0])
(x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
mx, my = (x1 - x0) * 0.2 + 8, (y1 - y0) * 0.2 + 8
roi = (int(max(x0 - mx, 0)), int(max(y0 - my, 0)),
       int(min(x1 + mx, FRAME[1])), int(min(y1 + my, FRAME[0])))
print(f"ROI {roi} covers {(roi[2]-roi[0])*(roi[3]-roi[1])/(FRAME[0]*FRAME[1]):.0%} of the frame\n")

has_roi = "roi" in inspect.signature(mesh_warping.warp_with_control_points).parameters
for step in (12, 16, 24, 32):
    ms = bench(lambda: mesh_warping.warp_with_control_points(
        texture, src, dst, FRAME, grid_step=step).astype(np.float32))
    print(f"TPS warp, full frame, grid_step={step:<2}: {ms:6.1f} ms")
    if has_roi:
        ms = bench(lambda: mesh_warping.warp_with_control_points(
            texture, src, dst, FRAME, grid_step=step, roi=roi).astype(np.float32))
        print(f"TPS warp, ROI only,   grid_step={step:<2}: {ms:6.1f} ms")

print()
print(f"apply_cylinder_effect (whole, per frame): "
      f"{bench(lambda: cylinder_pseudo3d.apply_cylinder_effect(texture, yaw=0.1)):6.1f} ms")
if hasattr(cylinder_pseudo3d, "wrap_columns"):
    wrapped = cylinder_pseudo3d.wrap_columns(texture)
    print(f"  wrap_columns (cacheable, once):         "
          f"{bench(lambda: cylinder_pseudo3d.wrap_columns(texture)):6.1f} ms")
    print(f"  shade_wrapped (per new yaw):            "
          f"{bench(lambda: cylinder_pseudo3d.shade_wrapped(wrapped, 0.1)):6.1f} ms")