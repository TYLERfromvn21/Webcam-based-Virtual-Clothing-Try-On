"""python scripts/debug_extraction.py photo.jpg top|bottom  ->  debug_extraction/<photo>_*.png

Runs the real extraction stages (GarmentExtractionPipeline.extract_mask) without writing to
the garment catalog, and saves the intermediate images:
  _1_polygon  region polygon over the photo      _2_skin    occluders (skin/hair) in red
  _3_init     GrabCut seed labels                 _4_mask    result, dark = outside the mask
  _5_person   person mask (selfie segmenter)      _6_parts   multi-class parsing colours
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

print(f"debug_extraction.py v4 | running file: {Path(__file__).resolve()} | "
      f"output folder: {(ROOT / 'debug_extraction').resolve()}", flush=True)

from app.pipeline.garment_extraction_pipeline import GarmentExtractionPipeline

# BGR colours for background, hair, body-skin, face-skin, clothes, others
PALETTE = np.array([[0, 0, 0], [40, 90, 150], [60, 140, 240], [80, 80, 230],
                    [90, 200, 90], [200, 80, 160]], dtype=np.uint8)

photo, category = sys.argv[1], sys.argv[2]
tag = Path(photo).stem
out = ROOT / "debug_extraction"
out.mkdir(exist_ok=True)

data = GarmentExtractionPipeline(None).extract_mask(cv2.imread(photo), category)
image, mask = data["image"], data["mask"]
print("image size (w x h):", image.shape[1], "x", image.shape[0])
print("multi-class parsing used:", data["labels"] is not None)
print({k: round(v, 1) for k, v in data["timings"].items()})

images = {}
poly_vis = image.copy()
cv2.polylines(poly_vis, [np.round(data["polygon"]).astype(np.int32)], True, (255, 0, 255), 2)
images["1_polygon"] = poly_vis
skin_vis = image.copy()
skin_vis[data["skin"] > 0] = (0, 0, 255)
images["2_skin"] = skin_vis
images["3_init"] = cv2.normalize(data["init"].astype(np.float32), None, 0, 255,
                                 cv2.NORM_MINMAX).astype(np.uint8)
mask_vis = image.copy()
mask_vis[mask == 0] = mask_vis[mask == 0] // 4
images["4_mask"] = mask_vis
if data["person"] is not None:
    images["5_person"] = (np.clip(data["person"], 0, 1) * 255).astype(np.uint8)
if data["labels"] is not None:
    images["6_parts"] = cv2.addWeighted(image, 0.45, PALETTE[np.clip(data["labels"], 0, len(PALETTE) - 1)], 0.55, 0)

def save_png(path: Path, img: np.ndarray) -> bool:
    """Encode in memory and write with numpy, which also works for non-ASCII Windows paths."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return False
    buf.tofile(str(path))
    return path.exists()


print("saving to:", out.resolve(), flush=True)
for name, img in images.items():
    target = out / f"{tag}_{name}.png"
    try:
        print(("saved  " if save_png(target, img) else "FAILED ") + str(target), flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR  {target}: {exc!r}", flush=True)
print("done", flush=True)