# Algorithm map: file <-> course material <-> where it is used

Paths are relative to `backend/app/`. "Slide ChapNN" = the three lecture PDFs; "Book x.y" =
Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed. (printed section numbers).

## Slides

| File | Technique | Source | Used in |
|---|---|---|---|
| `algorithms/slide01_image_formation/roi_crop.py` | ROI crop / box helpers | Slide Chap01 (ROI) | extraction, tests |
| `algorithms/slide01_image_formation/thin_lens_field_of_view.py` | Thin lens 1/g+1/b=1/f, FOV, pinhole distance | Slide Chap01 (lens, focus, FOV) | HUD distance estimate |
| `algorithms/slide02_.../power_law_transform.py` | Gamma s = c r^γ, LUT | Slide Chap02 | brightness adjustment |
| `algorithms/slide02_.../log_and_negative_transform.py` | Log, negative | Slide Chap02 | reference |
| `algorithms/slide02_.../contrast_stretching.py` | Linear / percentile / piecewise stretch | Slide Chap02 | preprocessing |
| `algorithms/slide02_.../histogram_equalization.py` | Histogram, CDF, equalization | Slide Chap02 | preprocessing |
| `algorithms/slide02_.../histogram_matching.py` | CDF matching | Slide Chap02 | garment tone matching |
| `algorithms/slide02_.../reinhard_color_transfer.py` | lαβ colour transfer | Slide Chap02 (Reinhard 2001) | illumination matching |
| `algorithms/slide02_.../gaussian_kernel.py` | Gaussian kernel, 3σ rule | Slide Chap02 | all blurring |
| `algorithms/slide02_.../cross_correlation_convolution.py` | Correlation, convolution, separable, border modes | Slide Chap02/03 | DoG, Sobel, tests |
| `algorithms/slide02_.../antialiased_downsampling.py` | Low-pass before subsampling | Slide Chap02 (aliasing) | frame resize |
| `algorithms/slide03_derivative/finite_difference_gradient.py` | Finite differences, Sobel | Slide Chap03 | edge cues |
| `algorithms/slide03_derivative/derivative_of_gaussian.py` | DoG derivative theorem | Slide Chap03 | edge cues |
| `algorithms/slide03_derivative/gradient_magnitude_orientation.py` | Magnitude, θ=atan2(-gy,gx), double threshold | Slide Chap03 | edge cues |
| `algorithms/slide03_derivative/template_matching.py` | SSD, correlation, ZNCC | Slide Chap03 | classical baseline detector |

## Book

| File | Technique | Source | Used in |
|---|---|---|---|
| `algorithms/book_ch02_.../geometric_transforms_2d.py` | Affine, similarity, homography (DLT) | Book 2.1, 8.1 | transform estimation |
| `algorithms/book_ch02_.../lambertian_shading.py` | Lambertian shading on a cylinder | Book 2.2 | 2.5D garment |
| `algorithms/book_ch02_.../pinhole_projection.py` | Pinhole projection K[R|t] | Book 2.1 | phase 3 (3D) |
| `algorithms/book_ch03_.../morphological_operations.py` | Erode, dilate, open, close | Book 3.3.1 | mask cleaning |
| `algorithms/book_ch03_.../connected_components.py` | Components, hole filling | Book 3.3.3 | mask cleaning |
| `algorithms/book_ch03_.../distance_transform.py` | Distance transform, feathering | Book 3.3.3 | soft edges |
| `algorithms/book_ch03_.../laplacian_pyramid_blending.py` | Gaussian/Laplacian pyramids, multi-band blend | Book 3.5, 3.5.5 | high-quality blend |
| `algorithms/book_ch03_.../inverse_warping.py` | Inverse warping, bilinear sampling | Book 3.6 | all warps |
| `algorithms/book_ch03_.../mesh_warping.py` | Mesh / control-point warping (optional ROI) | Book 3.6.2-3.6.3 | garment fitting |
| `algorithms/book_ch04_.../thin_plate_spline.py` | TPS scattered-data interpolation, regularisation | Book 4.1, 4.2 | garment fitting |
| `algorithms/book_ch04_.../grabcut_mrf_segmentation.py` | MRF / graph-cut segmentation | Book 4.3, 7.5 | garment extraction |
| `algorithms/book_ch06_.../pose_estimation.py` | CNN keypoint detection | Book 5.4, 6.3 | keypoints |
| `algorithms/book_ch06_.../person_segmentation.py` | Semantic segmentation (person vs background) | Book 6.4 | person mask (live, extraction constraint) |
| `algorithms/book_ch06_.../clothes_parsing.py` | Multi-class semantic segmentation (hair, skin, clothes, others) | Book 6.4 | extraction: occluders, hard background |
| `algorithms/book_ch09_.../lucas_kanade_tracker.py` | Lucas-Kanade optical flow | Book 9.1, 9.3 | keypoint fallback |
| `algorithms/book_ch09_.../keypoint_smoothing.py` | EMA, Kalman filter | Book 9 | jitter removal |
| `algorithms/book_ch10_.../alpha_matting_compositing.py` | C=αF+(1-α)B, trimap, alpha refinement | Book 10.4 | compositing |
| `algorithms/book_ch10_.../image_inpainting.py` | Inpainting | Book 10.5 | occlusion fill |

## Project logic (glue)

| File | Role |
|---|---|
| `garment/canonical_layout.py` | Canvas sizes and named anchor points shared by extraction and fitting |
| `garment/anchor_geometry.py` | Keypoints -> anchors (image-left/right ordering); collar-aware extraction seed polygon; silhouette side anchors |
| `garment/cylinder_pseudo3d.py` | 2.5D cylinder wrap (cacheable per garment) + yaw shading (phase 1) |
| `garment/top_garment_fitter.py` / `bottom_garment_fitter.py` | Phase 1 tops / phase 3 bottoms |
| `garment/occlusion_handler.py` | Forearm in front of torso |
| `garment/garment_region_proposal.py` | Skin mask (YCrCb) and region polygons |
| `garment/garment_canonicalizer.py` | Photo garment -> canonical flat garment |
| `pipeline/realtime_tryon_pipeline.py` | Phase 1 live pipeline |
| `pipeline/garment_extraction_pipeline.py` | Phase 2 photo-to-garment pipeline (`extract_mask` with switchable stages for ablation) |
| `evaluation/*.py` | IoU, SSIM, FPS / per-stage timing for the report |
| `../../scripts/eval_extraction.py` | Extraction ablation (A-D) with IoU and timing, writes `results.csv` for the report |
| `../../scripts/bench_fit.py`, `bench_reinhard.py` | Benchmarks of the warp, cylinder and colour-transfer stages |