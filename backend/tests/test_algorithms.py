"""Unit tests: each algorithm file is checked against a known-answer or a reference (OpenCV)."""
import cv2
import numpy as np
import pytest

from app.algorithms.book_ch02_image_formation.geometric_transforms_2d import (
    apply_transform, estimate_affine, estimate_homography_dlt, estimate_similarity)
from app.algorithms.book_ch03_image_processing.connected_components import fill_holes, largest_component
from app.algorithms.book_ch03_image_processing.inverse_warping import bilinear_sample, warp_with_maps
from app.algorithms.book_ch03_image_processing.laplacian_pyramid_blending import (
    collapse_pyramid, laplacian_blend, laplacian_pyramid)
from app.algorithms.book_ch03_image_processing.mesh_warping import warp_with_control_points
from app.algorithms.book_ch04_model_fitting.thin_plate_spline import ThinPlateSpline
from app.algorithms.book_ch09_motion.keypoint_smoothing import KeypointSmoother
from app.algorithms.book_ch09_motion.lucas_kanade_tracker import lucas_kanade_single_window
from app.algorithms.book_ch10_computational_photography.alpha_matting_compositing import composite_over
from app.algorithms.slide01_image_formation.thin_lens_field_of_view import field_of_view, image_distance
from app.algorithms.slide02_point_processing_filtering.cross_correlation_convolution import (
    convolve2d, cross_correlate2d, separable_convolve)
from app.algorithms.slide02_point_processing_filtering.gaussian_kernel import gaussian_kernel_1d, gaussian_kernel_2d
from app.algorithms.slide02_point_processing_filtering.histogram_equalization import (
    compute_histogram, equalize_gray)
from app.algorithms.slide02_point_processing_filtering.histogram_matching import match_histogram
from app.algorithms.slide02_point_processing_filtering.power_law_transform import build_gamma_lut, power_law
from app.algorithms.slide02_point_processing_filtering.reinhard_color_transfer import (
    lab_to_rgb, reinhard_transfer, rgb_to_lab)
from app.algorithms.slide03_derivative.derivative_of_gaussian import derivative_of_gaussian_gradient
from app.algorithms.slide03_derivative.finite_difference_gradient import forward_difference_gradient
from app.algorithms.slide03_derivative.template_matching import best_match, match_template
from app.evaluation.iou_metric import iou
from app.evaluation.ssim_metric import ssim

RNG = np.random.default_rng(0)


def test_thin_lens_and_fov():
    assert image_distance(0.05, 1.0) == pytest.approx(1 / (1 / 0.05 - 1))
    assert field_of_view(36.0, 18.0) == pytest.approx(np.pi / 2)


def test_gaussian_kernels_sum_to_one():
    assert gaussian_kernel_1d(2.0).sum() == pytest.approx(1.0, abs=1e-5)
    assert gaussian_kernel_2d(1.5).sum() == pytest.approx(1.0, abs=1e-5)
    assert len(gaussian_kernel_1d(2.0)) == 2 * 6 + 1  # half-width 3 sigma


def test_correlation_matches_opencv_and_convolution_flips():
    img = RNG.random((20, 25)).astype(np.float32)
    k = RNG.random((3, 3)).astype(np.float32)
    ref = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)
    np.testing.assert_allclose(cross_correlate2d(img, k, "reflect"), ref, atol=1e-4)
    np.testing.assert_allclose(convolve2d(img, k), cross_correlate2d(img, k[::-1, ::-1]), atol=1e-6)
    g = gaussian_kernel_1d(1.2)
    sep = separable_convolve(img, g, g)
    full = convolve2d(img, np.outer(g, g))
    np.testing.assert_allclose(sep, full, atol=1e-4)


def test_power_law_and_lut():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(power_law(img, 0.5), build_gamma_lut(0.5)[img])
    assert power_law(img, 1.0)[0, 5] == 5


def test_histogram_equalization_flattens_and_is_monotonic():
    img = (RNG.random((64, 64)) ** 3 * 255).astype(np.uint8)
    eq = equalize_gray(img)
    assert compute_histogram(img).sum() == img.size
    order = np.argsort(img.ravel(), kind="stable")
    assert np.all(np.diff(eq.ravel()[order].astype(int)) >= 0)
    assert eq.std() > img.std()


def test_histogram_matching_moves_mean_towards_reference():
    src = (RNG.random((50, 50)) * 100).astype(np.uint8)
    ref = (150 + RNG.random((50, 50)) * 100).astype(np.uint8)
    assert abs(match_histogram(src, ref).mean() - ref.mean()) < abs(src.mean() - ref.mean())


def test_reinhard_roundtrip_and_transfer():
    rgb = RNG.random((10, 10, 3)).astype(np.float32) * 0.9 + 0.05
    np.testing.assert_allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=2e-2)
    tgt = np.full((10, 10, 3), 0.2, np.float32) + RNG.random((10, 10, 3)).astype(np.float32) * 0.05
    out = reinhard_transfer(rgb, tgt)
    assert abs(out.mean() - tgt.mean()) < abs(rgb.mean() - tgt.mean())
    np.testing.assert_allclose(reinhard_transfer(rgb, tgt, strength=0.0), rgb, atol=2e-2)


def test_gradients_on_a_ramp():
    ramp = np.tile(np.arange(30, dtype=np.float32), (30, 1))
    gx, gy = forward_difference_gradient(ramp)
    assert gx[10, 10] == 1 and gy[10, 10] == 0
    dgx, dgy = derivative_of_gaussian_gradient(ramp, 1.5)
    assert dgx[15, 15] == pytest.approx(1.0, abs=0.05) and abs(dgy[15, 15]) < 1e-3


@pytest.mark.parametrize("method", ["ssd", "zncc"])
def test_template_matching_finds_patch(method):
    img = RNG.random((60, 80))
    tpl = img[20:32, 30:45].copy()
    loc, _ = best_match(match_template(img, tpl, method), method)
    assert loc == (30, 20)


def test_transform_estimation_recovers_ground_truth():
    src = RNG.random((8, 2)) * 100
    a = np.array([[1.1, 0.2, 5], [-0.1, 0.9, -3], [0, 0, 1]])
    np.testing.assert_allclose(estimate_affine(src, apply_transform(a, src)), a, atol=1e-6)
    ang = 0.3
    sim = np.array([[2 * np.cos(ang), -2 * np.sin(ang), 4], [2 * np.sin(ang), 2 * np.cos(ang), 1], [0, 0, 1]])
    np.testing.assert_allclose(estimate_similarity(src, apply_transform(sim, src)), sim, atol=1e-6)
    h = np.array([[1.0, 0.1, 5], [0.05, 1.1, -2], [1e-3, 2e-3, 1]])
    np.testing.assert_allclose(estimate_homography_dlt(src, apply_transform(h, src)), h, atol=1e-5)


def test_tps_interpolates_control_points_and_identity():
    pts = RNG.random((7, 2)) * 200
    tgt = pts + RNG.normal(0, 5, pts.shape)
    tps = ThinPlateSpline(0.0).fit(pts, tgt)
    np.testing.assert_allclose(tps.transform(pts), tgt, atol=1e-6)
    ident = ThinPlateSpline(0.0).fit(pts, pts)
    probe = RNG.random((5, 2)) * 200
    np.testing.assert_allclose(ident.transform(probe), probe, atol=1e-6)


def test_warp_with_control_points_translates_image():
    img = np.zeros((80, 80, 3), np.uint8)
    img[30:40, 30:40] = 255
    src = np.array([[0, 0], [79, 0], [0, 79], [79, 79], [40, 40]], float)
    out = warp_with_control_points(img, src, src + [10, 5], (80, 80), grid_step=8, regularization=0)
    assert out[40:45, 40:50].mean() > 200 and out[30:35, 30:35].mean() < 5


def test_warp_with_control_points_roi_matches_full_warp_inside_roi():
    img = RNG.integers(0, 256, (100, 100, 4), dtype=np.uint8)
    src = np.array([[0, 0], [99, 0], [0, 99], [99, 99], [50, 50], [25, 70]], float)
    dst = src.copy()
    dst[4] += [15, -10]
    dst[5] += [-9, 12]
    roi = (13, 11, 87, 91)

    full = warp_with_control_points(img, src, dst, (100, 100), grid_step=16, regularization=0)
    cropped = warp_with_control_points(
        img, src, dst, (100, 100), grid_step=16, regularization=0, roi=roi)
    x0, y0, x1, y1 = roi

    np.testing.assert_array_equal(cropped[y0:y1, x0:x1], full[y0:y1, x0:x1])
    assert not cropped[:y0].any()
    assert not cropped[y1:].any()
    assert not cropped[:, :x0].any()
    assert not cropped[:, x1:].any()


def test_bilinear_sampler_matches_opencv():
    img = RNG.random((30, 30, 3)).astype(np.float32)
    mx = RNG.random((20, 20)).astype(np.float32) * 28
    my = RNG.random((20, 20)).astype(np.float32) * 28
    # OpenCV interpolates with 1/32-pixel fixed-point weights, hence the looser tolerance.
    np.testing.assert_allclose(bilinear_sample(img, mx, my), warp_with_maps(img, mx, my), atol=2e-2)


def test_laplacian_pyramid_reconstructs_and_blends():
    img = RNG.random((64, 48, 3)).astype(np.float32)
    np.testing.assert_allclose(collapse_pyramid(laplacian_pyramid(img, 3)), img, atol=1e-4)
    a, b = np.ones((64, 64, 3), np.float32), np.zeros((64, 64, 3), np.float32)
    mask = np.zeros((64, 64), np.float32)
    mask[:, :32] = 1
    out = laplacian_blend(a, b, mask, 3)
    assert out[:, 2].mean() > 0.9 and out[:, -3].mean() < 0.1


def test_connected_components_and_fill_holes():
    m = np.zeros((40, 40), np.uint8)
    m[5:25, 5:25] = 255
    m[30:33, 30:33] = 255
    m[10:14, 10:14] = 0
    big = largest_component(m)
    assert big[31, 31] == 0 and big[6, 6] == 255
    assert fill_holes(big)[11, 11] == 255


def test_lucas_kanade_recovers_subpixel_shift():
    xs, ys = np.meshgrid(np.arange(60), np.arange(60))
    f = lambda dx: np.sin((xs - dx) / 6.0) + np.cos(ys / 7.0)
    flow, eig = lucas_kanade_single_window(f(0), f(0.7), (30, 30), half_window=9)
    assert flow[0] == pytest.approx(0.7, abs=0.1) and abs(flow[1]) < 0.1 and eig > 0


def test_kalman_reduces_jitter():
    truth = np.linspace(0, 100, 60)
    noisy = truth + RNG.normal(0, 3, 60)
    sm = KeypointSmoother("kalman")
    out = np.array([sm.update({"p": np.array([x, 0.0])})["p"][0] for x in noisy])
    assert np.abs(out[20:] - truth[20:]).mean() < np.abs(noisy[20:] - truth[20:]).mean()


def test_compositing_extremes_and_metrics():
    f, b = np.full((4, 4, 3), 200.0), np.full((4, 4, 3), 10.0)
    np.testing.assert_allclose(composite_over(f, np.ones((4, 4)), b), f)
    np.testing.assert_allclose(composite_over(f, np.zeros((4, 4)), b), b)
    m = np.zeros((10, 10), np.uint8)
    m[:5] = 255
    assert iou(m, m) == 1.0 and iou(m, 255 - m) == 0.0
    img = (RNG.random((32, 32)) * 255).astype(np.uint8)
    assert ssim(img, img) == pytest.approx(1.0, abs=1e-6)
