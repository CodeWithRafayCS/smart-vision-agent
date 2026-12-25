"""MotionSense integration package (modernized from lizey19/motionsense for MediaPipe Tasks 1.1.1 + YOLO26)."""

from backend.app.vision.motionsense.math_utils import (
    calculate_angle,
    is_point_above,
    normalized_to_pixel,
)
from backend.app.vision.motionsense.motion_gestures import MotionGestureDetector
from backend.app.vision.motionsense.service import get_motionsense_status

__all__ = [
    "MotionGestureDetector",
    "calculate_angle",
    "get_motionsense_status",
    "is_point_above",
    "normalized_to_pixel",
]
