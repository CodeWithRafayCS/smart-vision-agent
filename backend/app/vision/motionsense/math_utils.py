"""Pure vector/geometry math helpers adapted from lizey19/motionsense/utils.py."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def normalized_to_pixel(
    x_norm: float,
    y_norm: float,
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int]:
    """Convert normalized (0..1) landmark coordinates into integer pixel coordinates."""
    return int(x_norm * frame_width), int(y_norm * frame_height)


def calculate_angle(
    point_a: Tuple[float, float],
    point_b: Tuple[float, float],
    point_c: Tuple[float, float],
) -> float:
    """Calculate the angle (degrees) at vertex point_b formed by (b->a) and (b->c)."""
    a = np.asarray(point_a, dtype=np.float64)
    b = np.asarray(point_b, dtype=np.float64)
    c = np.asarray(point_c, dtype=np.float64)

    ba = a - b
    bc = c - b
    mag_ba = float(np.linalg.norm(ba))
    mag_bc = float(np.linalg.norm(bc))
    if mag_ba == 0.0 or mag_bc == 0.0:
        return 0.0

    cosine = float(np.clip(np.dot(ba, bc) / (mag_ba * mag_bc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def is_point_above(
    point_upper: Tuple[float, float],
    point_lower: Tuple[float, float],
    threshold: float = 0.0,
) -> bool:
    """Return True when point_upper sits above point_lower (smaller y in image space)."""
    return (point_lower[1] - point_upper[1]) > threshold
