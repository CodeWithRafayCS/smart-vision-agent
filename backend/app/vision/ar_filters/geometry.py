"""
Face landmark anchors, geometric transform calculations, and jitter smoothing.
Features adaptive velocity-dependent EMA filtering (One-Euro style) and 3D head pose estimation.

Shared MediaPipe face landmark indices are loaded from shared/config/vision_constants.json
to match browser AR overlays without drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

_CONSTANTS_PATH = (
    Path(__file__).resolve().parents[4] / "shared" / "config" / "vision_constants.json"
)
with open(_CONSTANTS_PATH, "r", encoding="utf-8") as _fp:
    _FA = json.load(_fp)["face_anchors"]

# Key MediaPipe Face Mesh Landmark Indices
ANCHOR_NOSE_TIP = _FA["ANCHOR_NOSE_TIP"]
ANCHOR_FOREHEAD_TOP = _FA["ANCHOR_FOREHEAD_TOP"]
ANCHOR_CHIN = _FA["ANCHOR_CHIN"]
ANCHOR_PHILTRUM = _FA["ANCHOR_PHILTRUM"]

# Eye landmarks
ANCHOR_LEFT_EYE_OUTER = _FA["ANCHOR_LEFT_EYE_OUTER"]
ANCHOR_LEFT_EYE_INNER = _FA["ANCHOR_LEFT_EYE_INNER"]
ANCHOR_LEFT_EYE_CENTER = _FA["ANCHOR_LEFT_EYE_CENTER"]

ANCHOR_RIGHT_EYE_OUTER = _FA["ANCHOR_RIGHT_EYE_OUTER"]
ANCHOR_RIGHT_EYE_INNER = _FA["ANCHOR_RIGHT_EYE_INNER"]
ANCHOR_RIGHT_EYE_CENTER = _FA["ANCHOR_RIGHT_EYE_CENTER"]

# Temple landmarks (outer face bounds)
ANCHOR_LEFT_TEMPLE = _FA["ANCHOR_LEFT_TEMPLE"]
ANCHOR_RIGHT_TEMPLE = _FA["ANCHOR_RIGHT_TEMPLE"]

# Mouth corners
ANCHOR_MOUTH_LEFT = _FA["ANCHOR_MOUTH_LEFT"]
ANCHOR_MOUTH_RIGHT = _FA["ANCHOR_MOUTH_RIGHT"]


class EMAFilter:
    """
    Standard Exponential Moving Average filter for reducing landmark jitter.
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


class AdaptiveEMAFilter:
    """
    Velocity-adaptive smoothing filter (One-Euro inspired).
    When still: applies low alpha (high smoothing, zero jitter).
    When moving fast: increases alpha up to max_alpha (low lag, responsive).
    """

    def __init__(
        self,
        min_alpha: float = 0.25,
        max_alpha: float = 0.85,
        velocity_threshold: float = 15.0,
    ) -> None:
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.velocity_threshold = velocity_threshold

        self.value: Optional[float] = None
        self.last_raw: Optional[float] = None
        self.last_time: Optional[float] = None

    def reset(self) -> None:
        self.value = None
        self.last_raw = None
        self.last_time = None

    def update(self, val: float, now: Optional[float] = None) -> float:
        current_time = time.perf_counter() if now is None else now

        if self.value is None or self.last_raw is None or self.last_time is None:
            self.value = val
            self.last_raw = val
            self.last_time = current_time
            return val

        dt = max(1e-4, current_time - self.last_time)
        velocity = abs(val - self.last_raw) / dt

        # Dynamically scale alpha based on velocity
        k = min(1.0, velocity / self.velocity_threshold)
        effective_alpha = self.min_alpha + (k * (self.max_alpha - self.min_alpha))

        self.value = (effective_alpha * val) + ((1.0 - effective_alpha) * self.value)
        self.last_raw = val
        self.last_time = current_time
        return self.value


class OverlayTransformFilter:
    """
    Smooths (center_x, center_y, width, angle) with adaptive velocity responsiveness.
    """

    def __init__(self, alpha: float = 0.45) -> None:
        self.cx_filter = AdaptiveEMAFilter(min_alpha=0.30, max_alpha=0.85, velocity_threshold=30.0)
        self.cy_filter = AdaptiveEMAFilter(min_alpha=0.30, max_alpha=0.85, velocity_threshold=30.0)
        self.w_filter = AdaptiveEMAFilter(min_alpha=0.20, max_alpha=0.75, velocity_threshold=20.0)
        self.angle_filter = AdaptiveEMAFilter(min_alpha=0.25, max_alpha=0.80, velocity_threshold=15.0)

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
    angle_deg = math.degrees(math.atan2(dy, dx))

    return p_left, p_right, eye_distance, angle_deg


def estimate_head_pose_angles(
    landmarks: List[Any],
    frame_w: int,
    frame_h: int,
) -> Tuple[float, float, float]:
    """
    Estimates 3D head pose orientation (pitch, yaw, roll) in degrees:
    - Roll: tilt angle of inter-ocular line
    - Yaw: turn left/right from horizontal asymmetry of nose relative to temples
    - Pitch: nod up/down from vertical displacement of nose relative to eye-chin axis
    """
    p_left, p_right, eye_dist, roll_deg = compute_eye_line(landmarks, frame_w, frame_h)
    p_nose = get_pt(landmarks[ANCHOR_NOSE_TIP], frame_w, frame_h)

    # Yaw estimation: distance from left temple to nose vs right temple to nose
    p_l_temple = get_pt(landmarks[ANCHOR_LEFT_TEMPLE], frame_w, frame_h)
    p_r_temple = get_pt(landmarks[ANCHOR_RIGHT_TEMPLE], frame_w, frame_h)
    dist_l = math.hypot(p_nose[0] - p_l_temple[0], p_nose[1] - p_l_temple[1])
    dist_r = math.hypot(p_r_temple[0] - p_nose[0], p_r_temple[1] - p_nose[1])
    total_w = dist_l + dist_r
    yaw_deg = float(((dist_l - dist_r) / max(1.0, total_w)) * 90.0) if total_w > 0 else 0.0

    # Pitch estimation: nose position relative to eye midpoint and chin
    eye_mid_y = (p_left[1] + p_right[1]) / 2.0
    p_chin = get_pt(landmarks[ANCHOR_CHIN], frame_w, frame_h)
    face_h = max(1.0, p_chin[1] - eye_mid_y)
    nose_rel_y = (p_nose[1] - eye_mid_y) / face_h
    # Neutral nose_rel_y is roughly 0.40; higher means pitching down, lower means pitching up
    pitch_deg = float((nose_rel_y - 0.40) * 100.0)

    return pitch_deg, yaw_deg, roll_deg


def compute_glasses_placement(
    landmarks: List[Any],
    frame_w: int,
    frame_h: int,
    scale_multiplier: float = 2.15,
) -> Tuple[float, float, float, float]:
    """
    Calculates center (cx, cy), target width, and angle for sunglasses overlay.
    Accounts for 3D depth tilt so sunglasses stay centered even on slight head turns.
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
