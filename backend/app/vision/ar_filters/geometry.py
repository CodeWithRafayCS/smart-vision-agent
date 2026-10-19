"""
Face landmark anchors, geometric transform calculations, and jitter smoothing.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

# Key MediaPipe Face Mesh Landmark Indices
ANCHOR_NOSE_TIP = 1
ANCHOR_FOREHEAD_TOP = 10
ANCHOR_CHIN = 152
ANCHOR_PHILTRUM = 164

# Eye landmarks
ANCHOR_LEFT_EYE_OUTER = 33
ANCHOR_LEFT_EYE_INNER = 133
ANCHOR_LEFT_EYE_CENTER = 159

ANCHOR_RIGHT_EYE_OUTER = 263
ANCHOR_RIGHT_EYE_INNER = 362
ANCHOR_RIGHT_EYE_CENTER = 386

# Mouth corners
ANCHOR_MOUTH_LEFT = 61
ANCHOR_MOUTH_RIGHT = 291


class EMAFilter:
    """
    Exponential Moving Average filter for reducing landmark and overlay jitter.
    formula: s_t = alpha * x_t + (1 - alpha) * s_{t-1}
    """

    def __init__(self, alpha: float = 0.40) -> None:
        self.alpha = alpha
        self.value: Optional[float] = None

    def reset(self) -> None:
        self.value = None

    def update(self, val: float) -> float:
        if self.value is None:
            self.value = val
        else:
            self.value = (self.alpha * val) + ((1.0 - self.alpha) * self.value)
        return self.value


class OverlayTransformFilter:
    """Smooths (center_x, center_y, width, angle) for stable AR rendering."""

    def __init__(self, alpha: float = 0.45) -> None:
        self.cx_filter = EMAFilter(alpha)
        self.cy_filter = EMAFilter(alpha)
        self.w_filter = EMAFilter(alpha)
        self.angle_filter = EMAFilter(alpha)

    def reset(self) -> None:
        self.cx_filter.reset()
        self.cy_filter.reset()
        self.w_filter.reset()
        self.angle_filter.reset()

    def smooth(
        self,
        cx: float,
        cy: float,
        width: float,
        angle: float,
    ) -> Tuple[int, int, int, float]:
        s_cx = int(round(self.cx_filter.update(cx)))
        s_cy = int(round(self.cy_filter.update(cy)))
        s_w = int(round(self.w_filter.update(width)))
        s_angle = float(self.angle_filter.update(angle))
        return s_cx, s_cy, s_w, s_angle


def get_pt(lm: Any, frame_w: int, frame_h: int) -> Tuple[float, float]:
    """Convert normalized landmark to pixel coordinates."""
    x = lm.x if hasattr(lm, "x") else lm[0]
    y = lm.y if hasattr(lm, "y") else lm[1]
    return float(x * frame_w), float(y * frame_h)


def compute_eye_line(
    landmarks: List[Any],
    frame_w: int,
    frame_h: int,
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    """
    Computes eye anchors, inter-ocular pixel distance, and tilt angle in degrees.
    """
    p_left = get_pt(landmarks[ANCHOR_LEFT_EYE_OUTER], frame_w, frame_h)
    p_right = get_pt(landmarks[ANCHOR_RIGHT_EYE_OUTER], frame_w, frame_h)

    dx = p_right[0] - p_left[0]
    dy = p_right[1] - p_left[1]

    eye_distance = math.hypot(dx, dy)
    # Angle in degrees (clockwise positive in screen coordinates)
    angle_deg = math.degrees(math.atan2(dy, dx))

    return p_left, p_right, eye_distance, angle_deg


def compute_glasses_placement(
    landmarks: List[Any],
    frame_w: int,
    frame_h: int,
    scale_multiplier: float = 2.15,
) -> Tuple[float, float, float, float]:
    """
    Calculates center (cx, cy), target width, and angle for sunglasses overlay.
    """
    p_left, p_right, eye_dist, angle_deg = compute_eye_line(landmarks, frame_w, frame_h)

    # Center is midpoint between the two eye anchors
    cx = (p_left[0] + p_right[0]) / 2.0
    cy = (p_left[1] + p_right[1]) / 2.0

    target_w = eye_dist * scale_multiplier
    return cx, cy, target_w, angle_deg


def compute_hat_placement(
    landmarks: List[Any],
    frame_w: int,
    frame_h: int,
    scale_multiplier: float = 2.60,
) -> Tuple[float, float, float, float]:
    """
    Calculates center (cx, cy), target width, and angle for hat overlay.
    Placed above the forehead top landmark.
    """
    p_left, p_right, eye_dist, angle_deg = compute_eye_line(landmarks, frame_w, frame_h)
    p_forehead = get_pt(landmarks[ANCHOR_FOREHEAD_TOP], frame_w, frame_h)
    p_chin = get_pt(landmarks[ANCHOR_CHIN], frame_w, frame_h)

    face_height = math.hypot(p_chin[0] - p_forehead[0], p_chin[1] - p_forehead[1])

    # Offset upward along face axis
    rad = math.radians(angle_deg - 90.0)
    offset_dist = face_height * 0.40
    cx = p_forehead[0] + (offset_dist * math.cos(rad))
    cy = p_forehead[1] + (offset_dist * math.sin(rad))

    target_w = eye_dist * scale_multiplier
    return cx, cy, target_w, angle_deg


def compute_mustache_placement(
    landmarks: List[Any],
    frame_w: int,
    frame_h: int,
    scale_multiplier: float = 1.30,
) -> Tuple[float, float, float, float]:
    """
    Calculates center (cx, cy), target width, and angle for mustache overlay.
    Placed on philtrum above the upper lip.
    """
    _, _, eye_dist, angle_deg = compute_eye_line(landmarks, frame_w, frame_h)
    p_philtrum = get_pt(landmarks[ANCHOR_PHILTRUM], frame_w, frame_h)

    cx = p_philtrum[0]
    cy = p_philtrum[1]

    p_m_left = get_pt(landmarks[ANCHOR_MOUTH_LEFT], frame_w, frame_h)
    p_m_right = get_pt(landmarks[ANCHOR_MOUTH_RIGHT], frame_w, frame_h)
    mouth_width = math.hypot(p_m_right[0] - p_m_left[0], p_m_right[1] - p_m_left[1])

    target_w = max(mouth_width * scale_multiplier, eye_dist * 0.9)
    return cx, cy, target_w, angle_deg
