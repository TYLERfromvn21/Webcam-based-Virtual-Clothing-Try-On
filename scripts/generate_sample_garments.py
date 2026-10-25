"""Generate two procedural sample garments (T-shirt, trousers) so the app runs out of the box.

Run from the repository root:  python scripts/generate_sample_garments.py
Real garments: save a transparent 4-channel PNG in the canonical canvas
(top 512x640, bottom 512x768) and add its anchors to backend/assets/garments/catalog.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.garment.canonical_layout import ANCHORS, BOTTOM_CANVAS, TOP_CANVAS  # noqa: E402

OUT = ROOT / "backend" / "assets" / "garments"


def draw(canvas_wh, polygon, color_bgr, stripes=False):
    w, h = canvas_wh
    img = np.zeros((h, w, 4), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, np.int32)], 255)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.2)
    img[..., :3] = color_bgr
    if stripes:
        img[::24, :, :3] = (np.array(color_bgr) * 0.8).astype(np.uint8)
    img[..., 3] = mask
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tee_poly = [(195, 82), (130, 108), (28, 200), (78, 268), (152, 232), (140, 570),
                (372, 570), (360, 232), (434, 268), (484, 200), (382, 108), (317, 82), (256, 130)]
    pants_poly = [(150, 40), (362, 40), (385, 740), (275, 740), (256, 260), (237, 740), (127, 740)]
    items = [
        ("top_tee_blue", "Blue T-shirt", "top", draw(TOP_CANVAS, tee_poly, (200, 110, 40))),
        ("top_tee_red", "Red striped T-shirt", "top", draw(TOP_CANVAS, tee_poly, (60, 60, 200), True)),
        ("bottom_jeans", "Dark jeans", "bottom", draw(BOTTOM_CANVAS, pants_poly, (90, 55, 35))),
    ]
    catalog = {"garments": []}
    for gid, name, cat, img in items:
        cv2.imwrite(str(OUT / f"{gid}.png"), img)
        catalog["garments"].append({"id": gid, "name": name, "category": cat, "image": f"{gid}.png",
                                    "anchors": {k: list(v) for k, v in ANCHORS[cat].items()}})
    (OUT / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} garments to {OUT}")


if __name__ == "__main__":
    main()
