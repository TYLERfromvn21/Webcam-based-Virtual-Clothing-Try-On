"""Export intermediate images from the same garment extraction used by the app."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.pipeline.garment_extraction_pipeline import (  # noqa: E402
    GarmentExtractionError,
    GarmentExtractionPipeline,
)
from app.garment.garment_catalog import GarmentCatalog  # noqa: E402

STAGES = {
    "input": "01_input.png",
    "region": "02_pose_region.png",
    "skin": "03_skin_mask.png",
    "person": "04_person_mask.png",
    "init": "05_grabcut_seeds.png",
    "grabcut": "06_grabcut_mask.png",
    "mask": "07_clean_mask.png",
    "occluded": "08_occlusion_mask.png",
    "filled": "09_inpainted.png",
    "alpha": "10_alpha.png",
    "cutout": "11_photo_cutout.png",
    "canonical": "12_canonical.png",
}


def export_stages(directory: Path, stages: dict[str, np.ndarray]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    seed_colors = np.array([(0, 0, 0), (0, 255, 0), (120, 120, 120), (0, 255, 255)],
                           dtype=np.uint8)
    for name, filename in STAGES.items():
        if name not in stages:
            continue
        image = stages[name]
        if name == "init":
            image = seed_colors[image]
        elif name in ("person", "alpha"):
            image = np.rint(np.clip(image, 0., 1.) * 255).astype(np.uint8)
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise OSError(f"Could not encode {filename}.")
        (directory / filename).write_bytes(png.tobytes())


def extract_photo(photo: Path, directory: Path, source: str, category: str,
                  pipeline: GarmentExtractionPipeline, catalog: GarmentCatalog | None) -> None:
    payload = photo.read_bytes()
    flags = (cv2.IMREAD_UNCHANGED if source == "product" and not payload.startswith(b"\xff\xd8")
             else cv2.IMREAD_COLOR)
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), flags) if payload else None
    if image is None:
        raise GarmentExtractionError(f"Could not decode photo: {photo}")

    stages = {}
    try:
        canonical, anchors = pipeline.extract(image, category, source=source, debug=stages)
    finally:
        if stages:
            export_stages(directory, stages)
            print(f"Exported {len(stages)} PNGs to {directory.resolve()}")
        for stage, ms in pipeline.timer.report().items():
            print(f"{stage}: {ms:.1f} ms")
    if catalog is not None:
        item = catalog.add_user_garment(photo.stem, category, canonical, anchors)
        print(f"Added to wardrobe: {item.name} ({item.id})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Input photo or directory of photos.")
    parser.add_argument("--source", choices=("person", "product"), default="person",
                        help="Use person for worn clothing or product for clothing on its own.")
    parser.add_argument("--category", choices=("top", "bottom"), default="top",
                        help="Extract a top or trousers.")
    parser.add_argument("--out", type=Path, help="Directory for the exported PNGs.")
    parser.add_argument("--add-to-wardrobe", action="store_true",
                        help="Save successful extractions to the local wardrobe.")
    args = parser.parse_args()

    batch = args.photo.is_dir()
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    photos = (sorted(p for p in args.photo.iterdir() if p.is_file() and p.suffix.lower() in extensions)
              if batch else [args.photo])
    if not photos:
        parser.exit(1, f"No supported photos found in {args.photo}\n")

    cv2.setNumThreads(1)
    pipeline = GarmentExtractionPipeline()
    catalog = GarmentCatalog() if args.add_to_wardrobe else None
    output = args.out or ROOT / "outputs" / f"extract_{args.category}" / args.source
    succeeded = 0
    for photo in photos:
        directory = output / photo.name if batch else args.out or output / photo.stem
        try:
            extract_photo(photo, directory, args.source, args.category, pipeline, catalog)
        except (OSError, ValueError, cv2.error, GarmentExtractionError) as exc:
            print(f"Extraction failed for {photo}: {exc}", file=sys.stderr)
        else:
            succeeded += 1
    if batch:
        print(f"{succeeded}/{len(photos)} photos processed.")
    return int(succeeded != len(photos))


if __name__ == "__main__":
    raise SystemExit(main())
