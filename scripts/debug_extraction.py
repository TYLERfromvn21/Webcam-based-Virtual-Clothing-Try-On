"""python scripts/debug_extraction.py photo.jpg top|bottom  ->  debug_extraction/*.png

Mirrors the extraction pipeline up to the GrabCut mask (no catalog writes).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import POSE_MODEL_PATH, SEGMENTER_MODEL_PATH
from app.algorithms.book_ch03_image_processing.morphological_operations import dilate
from app.algorithms.book_ch04_model_fitting.grabcut_mrf_segmentation import (
    build_init_mask, grabcut_from_mask)
from app.algorithms.book_ch06_recognition.person_segmentation import PersonSegmenter
from app.algorithms.book_ch06_recognition.pose_estimation import PoseEstimator
from app.algorithms.slide02_point_processing_filtering.antialiased_downsampling import resize_to_width
from app.garment.garment_region_proposal import propose_region, skin_mask_ycrcb

photo, category = sys.argv[1], sys.argv[2]
tag = Path(photo).stem
out = ROOT / "debug_extraction"
out.mkdir(exist_ok=True)

image = resize_to_width(cv2.imread(photo), 800)
print("image size (w x h):", image.shape[1], "x", image.shape[0])
people = PoseEstimator(POSE_MODEL_PATH, "image", num_poses=4).detect(image)
print("people found:", len(people))
pose = people[0]
print({k: round(v, 2) for k, v in pose.visibility.items()})

polygon = propose_region(pose, category)
skin = skin_mask_ycrcb(image)
init = build_init_mask(image.shape[:2], polygon, skin)

segmenter = PersonSegmenter(SEGMENTER_MODEL_PATH)
person = segmenter.segment(image)
print("segmenter available:", segmenter.available)
if segmenter.available:
    grow = max(3, int(0.012 * image.shape[1]))
    person_zone = dilate((person > 0.4).astype(np.uint8), grow) > 0
    print("person zone covers %.1f%% of the image" % (100 * person_zone.mean()))
    if person_zone.mean() > 0.02:
        init[~person_zone] = cv2.GC_BGD

mask = grabcut_from_mask(image, init, iterations=5)

poly_vis = image.copy()
cv2.polylines(poly_vis, [np.round(polygon).astype(np.int32)], True, (255, 0, 255), 2)
skin_vis = image.copy()
skin_vis[skin > 0] = (0, 0, 255)                      # red = treated as skin
init_vis = cv2.normalize(init.astype(np.float32), None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)
person_vis = (np.clip(person, 0, 1) * 255).astype(np.uint8)
mask_vis = image.copy()
mask_vis[mask == 0] = mask_vis[mask == 0] // 4        # dark = outside the mask

for name, img in {"1_polygon": poly_vis, "2_skin": skin_vis, "3_init": init_vis,
                  "4_mask": mask_vis, "5_person": person_vis}.items():
    cv2.imwrite(str(out / f"{tag}_{name}.png"), img)