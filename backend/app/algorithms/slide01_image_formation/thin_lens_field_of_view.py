"""Thin-lens equation, field of view, and pinhole distance estimation.

Source: Slide Chap01 ("The lens", "Focus", "Field-of-view").
    1/g + 1/b = 1/f          (g: object distance, b: image distance, f: focal length)
    FOV = 2 * atan(d / (2 f))  (d: sensor size)
Used to estimate how far the user stands from the camera so garment scale can be
sanity-checked and shown in the debug HUD.
"""
from __future__ import annotations

import math


def image_distance(focal_length: float, object_distance: float) -> float:
    """Solve 1/g + 1/b = 1/f for b."""
    if object_distance <= focal_length:
        raise ValueError("Object must be farther than the focal length for a real image.")
    return 1.0 / (1.0 / focal_length - 1.0 / object_distance)


def field_of_view(sensor_size: float, focal_length: float) -> float:
    """Field of view in radians for one sensor dimension."""
    return 2.0 * math.atan(sensor_size / (2.0 * focal_length))


def focal_length_in_pixels(image_size_px: float, fov_radians: float) -> float:
    """Convert a field of view into a focal length expressed in pixels."""
    return image_size_px / (2.0 * math.tan(fov_radians / 2.0))


def estimate_distance_from_width(
    observed_width_px: float, real_width_m: float, focal_px: float
) -> float:
    """Similar triangles of the pinhole model: Z = f * W / w."""
    if observed_width_px <= 0:
        raise ValueError("observed_width_px must be positive")
    return focal_px * real_width_m / observed_width_px
