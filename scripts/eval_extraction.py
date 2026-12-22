"""python scripts/eval_extraction.py <folder> [top|bottom]

Ablation of the garment-extraction pipeline for the report.

Folder layout (one pair per photo):
    shirt1.jpg      the photo
    shirt1_gt.png   hand-labelled ground truth: white = garment, black = everything else
                    (any size; it is resized to the processed photo with nearest-neighbour)

Prints the IoU of every variant per photo, the mean IoU and the mean extraction time, and
writes debug_extraction/eval/results.csv plus one overlay image per photo and variant
(dark = outside the extracted mask, green outline = ground truth).
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.iou_metric import iou
from app.pipeline.garment_extraction_pipeline import GarmentExtractionError, GarmentExtractionPipeline

VARIANTS = {
    "A baseline (old polygon, colour skin test)": dict(collar=False, person=False, parser=False),
    "B + collar-aware seed polygon":              dict(collar=True, person=False, parser=False),
    "C + person-mask constraint":                 dict(collar=True, person=True, parser=False),
    "D + multi-class parsing":                    dict(collar=True, person=True, parser=True),
}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

folder = Path(sys.argv[1])
category = sys.argv[2] if len(sys.argv) > 2 else "top"
out = ROOT / "debug_extraction" / "eval"
out.mkdir(parents=True, exist_ok=True)

pipeline = GarmentExtractionPipeline(None)
photos = [p for p in sorted(folder.iterdir())
          if p.suffix.lower() in PHOTO_SUFFIXES and not p.stem.endswith("_gt")]
rows = []
scores = {name: [] for name in VARIANTS}
times = {name: [] for name in VARIANTS}

for photo in photos:
    gt_path = folder / f"{photo.stem}_gt.png"
    if not gt_path.exists():
        print(f"[skip] {photo.name}: no {gt_path.name}")
        continue
    gt_full = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    image_bgr = cv2.imread(str(photo))
    for letter_name, flags in VARIANTS.items():
        letter = letter_name[0]
        try:
            data = pipeline.extract_mask(image_bgr, category, **flags)
        except GarmentExtractionError as exc:
            print(f"[fail] {photo.name} variant {letter}: {exc}")
            scores[letter_name].append(0.0)
            rows.append([photo.name, letter_name, 0.0, ""])
            continue
        image, mask = data["image"], data["mask"]
        gt = cv2.resize(gt_full, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        value = iou(mask, gt)
        ms = sum(data["timings"].values())
        scores[letter_name].append(value)
        times[letter_name].append(ms)
        rows.append([photo.name, letter_name, round(value, 4), round(ms, 1)])
        vis = image.copy()
        vis[mask == 0] = vis[mask == 0] // 4
        contours, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"{photo.stem}_{letter}.png"), vis)
        print(f"{photo.name:<28} {letter_name:<45} IoU={value:.3f}  {ms:7.0f} ms")

print("\nMean over photos")
print(f"{'variant':<46}{'mean IoU':>10}{'mean ms':>10}{'n':>4}")
for name in VARIANTS:
    n = len(scores[name])
    if n:
        mean_time = np.mean(times[name]) if times[name] else float("nan")
        print(f"{name:<46}{np.mean(scores[name]):>10.3f}{mean_time:>10.0f}{n:>4}")

with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["photo", "variant", "iou", "ms"])
    writer.writerows(rows)
print(f"\nSaved {out / 'results.csv'} and overlays in {out}")