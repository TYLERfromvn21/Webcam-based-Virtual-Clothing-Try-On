# Algorithm map

Paths are relative to `backend/app/`. "Slide ChapNN" = the three lecture PDFs; "Book x.y" =
Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed. (printed section numbers).

## Live 3D try-on

| File | Technique | Book section |
|---|---|---|
| `algorithms/book_ch06_recognition/pose_estimation.py` | MediaPipe Pose Landmarker returns image-space and 3D world joints and a soft person mask | §§5.4, 6.4.5, 6.4 |
| `algorithms/book_ch09_motion/keypoint_smoothing.py` | Adaptive exponential smoothing of image coordinates and metric coordinates | Ch. 9 and Slide Chap02 |
| `algorithms/book_ch02_image_formation/pinhole_projection.py` and `garment/body_geometry.py` | Pinhole camera fit, reprojection and wearer axes | §§2.1.2–2.1.4, 13.6.4 |
| `algorithms/book_ch13_3d_reconstruction/surface_mesh.py` and `garment/garment_mesh.py` | Parametric elliptical sections around anatomical joints, joined into triangle meshes | §§13.3, 13.6.4 |
| `algorithms/book_ch13_3d_reconstruction/mesh_rasterization.py` | Triangle projection, depth test, perspective-correct UV interpolation and Lambertian lighting | §§2.1.4, 2.2.2, 3.6.2, 13.7 |
| `garment/garment_texture.py` | Distance transform extends texture across transparent texels; canonical front image and seam colors provide texture for the mesh | §§3.3.3, 3.6, 13.7 |
| `garment/garment_renderer.py` | Depth-ordered garment rendering and arm occlusion, with soft alpha compositing | §§3.1.3, 10.4, 13.3 |

### Formulas used in the implementation

**Camera fit (§2.1.4).** The centered pinhole camera uses
`f = W / (2 tan(FOVx / 2))`, `u = fx X/Z + cx`, and `v = fy Y/Z + cy`.
For landmark `i`, the image gives ray `r_i = K⁻¹ [u_i, v_i, 1]ᵀ`.
The project estimates distance `tz` by solving `X_i + tx = rx_i (Z_i + tz)` and the corresponding equation for `Y_i` by weighted least squares. Centering the equations removes `tx` and `ty`. The fitted joint is `(Z_i + tz) r_i`.

**Surfaces (§§13.3, 13.6.4).** A ring is sampled at
`P(s, θ) = C(s) + a(s) sin(θ) U(s) + b(s) cos(θ) V(s)`.
`C` follows the estimated skeleton, `U` and `V` span the cross-section, and `a` and `b` set the radii. The tracker supplies the skeleton and the project defines the garment templates and their clearance.

**Visibility and texture (§§2.1.4, 3.6.2, 13.7).** For screen-space triangle weights `λ_i`, depth is `Z = 1 / Σ(λ_i / Z_i)` and texture coordinates are `UV = Σ(λ_i UV_i / Z_i) / Σ(λ_i / Z_i)`. The depth buffer keeps the closest surface at each pixel. The same comparison determines whether a bare forearm covers a garment.

**Shading and matting (§§2.2.2, 10.4).** Lambertian diffuse intensity is proportional to `max(0, n ⋅ l)`. The renderer adds ambient light and combines the shaded texture with the camera image using `C = αF + (1 − α)B`.

### Sources

The textbook supplies the geometry and image-processing formulation. MediaPipe supplies pretrained image, world and segmentation outputs. OpenCV supplies GrabCut, image resampling and morphological operations. The parametric templates, depth renderer, and their integration are implemented in this repository. [Szeliski textbook](https://szeliski.org/Book/) · [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)

## Slides

| File | Technique | Source | Used in |
|---|---|---|---|
| `algorithms/slide01_image_formation/roi_crop.py` | ROI crop / box helpers | Slide Chap01 (ROI) | extraction, tests |
| `algorithms/slide01_image_formation/thin_lens_field_of_view.py` | Thin lens 1/g+1/b=1/f, FOV, pinhole distance | Slide Chap01 (lens, focus, FOV) | reference |
| `algorithms/slide02_.../power_law_transform.py` | Gamma s = c r^γ, LUT | Slide Chap02 | brightness adjustment |
| `algorithms/slide02_.../log_and_negative_transform.py` | Log, negative | Slide Chap02 | reference |
| `algorithms/slide02_.../contrast_stretching.py` | Linear / percentile / piecewise stretch | Slide Chap02 | preprocessing |
| `algorithms/slide02_.../histogram_equalization.py` | Histogram, CDF, equalization | Slide Chap02 | preprocessing |
| `algorithms/slide02_.../histogram_matching.py` | CDF matching | Slide Chap02 | reference |
| `algorithms/slide02_.../reinhard_color_transfer.py` | lαβ colour transfer | Slide Chap02 (Reinhard 2001) | reference |
| `algorithms/slide02_.../gaussian_kernel.py` | Gaussian kernel, 3σ rule | Slide Chap02 | all blurring |
| `algorithms/slide02_.../cross_correlation_convolution.py` | Correlation, convolution, separable, border modes | Slide Chap02/03 | DoG, Sobel, tests |
| `algorithms/slide02_.../antialiased_downsampling.py` | Low-pass before subsampling | Slide Chap02 (aliasing) | frame resize |
| `algorithms/slide03_derivative/finite_difference_gradient.py` | Finite differences, Sobel | Slide Chap03 | edge cues |
| `algorithms/slide03_derivative/derivative_of_gaussian.py` | DoG derivative theorem | Slide Chap03 | edge cues |
| `algorithms/slide03_derivative/gradient_magnitude_orientation.py` | Magnitude, θ=atan2(-gy,gx), double threshold | Slide Chap03 | edge cues |
| `algorithms/slide03_derivative/template_matching.py` | SSD, correlation, ZNCC | Slide Chap03 | classical baseline detector |

## Photo extraction and other book algorithms

| File | Technique | Source | Used in |
|---|---|---|---|
| `algorithms/book_ch02_.../geometric_transforms_2d.py` | Affine, similarity, homography (DLT) | Book 2.1, 8.1 | transform estimation |
| `algorithms/book_ch02_.../lambertian_shading.py` | Lambertian shading on a cylinder | Book 2.2.2 | 2.5D baseline |
| `algorithms/book_ch03_.../morphological_operations.py` | Erode, dilate, open, close | Book 3.3.3 | mask cleaning |
| `algorithms/book_ch03_.../connected_components.py` | Components, hole filling | Book 3.3.3 | mask cleaning |
| `algorithms/book_ch03_.../distance_transform.py` | Distance transform, feathering | Book 3.3.3 | soft edges |
| `algorithms/book_ch03_.../laplacian_pyramid_blending.py` | Gaussian/Laplacian pyramids, multi-band blend | Book 3.5, 3.5.5 | reference |
| `algorithms/book_ch03_.../inverse_warping.py` | Inverse warping, bilinear sampling | Book 3.6 | all warps |
| `algorithms/book_ch03_.../mesh_warping.py` | Mesh / control-point warping | Book 3.6.2-3.6.3 | photo canonicalization and 2.5D baseline |
| `algorithms/book_ch04_.../thin_plate_spline.py` | TPS scattered-data interpolation, regularisation | Book 4.1.1 | worn-trouser canonicalization and 2.5D baseline |
| `algorithms/book_ch04_.../grabcut_mrf_segmentation.py` and `garment/garment_canonicalizer.py` | Lab border colors, connected background regions, GrabCut, and premultiplied resampling | Book 2.3.2, 3.1.3, 3.3.3, 3.6, 4.3 | tops and trousers |
| `algorithms/book_ch04_.../grabcut_mrf_segmentation.py` | MRF / graph-cut segmentation | Book 4.3, 7.5 | garment extraction |
| `algorithms/book_ch06_.../person_segmentation.py` | Semantic segmentation | Book 6.4 | fallback person mask for photos |
| `algorithms/book_ch09_.../lucas_kanade_tracker.py` | Lucas-Kanade optical flow | Book 9.1, 9.3 | reference |
| `algorithms/book_ch10_.../alpha_matting_compositing.py` | C=αF+(1-α)B, trimap, alpha refinement | Book 10.4 | compositing |
| `algorithms/book_ch10_.../image_inpainting.py` | Inpainting | Book 10.5.1 | occlusion fill in photo extraction |

## Project logic (glue)

| File | Role |
|---|---|
| `garment/canonical_layout.py` | Canvas sizes and named anchor points shared by extraction and fitting |
| `garment/anchor_geometry.py` | Keypoints to photo extraction anchors |
| `garment/cylinder_pseudo3d.py`, `garment/top_garment_fitter.py`, `garment/bottom_garment_fitter.py`, `garment/occlusion_handler.py` | 2.5D baseline |
| `garment/garment_region_proposal.py` | Skin mask (YCrCb) and region polygons |
| `garment/garment_canonicalizer.py` | Garment on a person or product photo to canonical front texture |
| `pipeline/realtime_tryon_pipeline.py` | Webcam pose, smoothing and 3D rendering |
| `pipeline/garment_extraction_pipeline.py` | Photo-to-garment pipeline |
| `evaluation/*.py` | IoU, SSIM, FPS / per-stage timing for the report |
