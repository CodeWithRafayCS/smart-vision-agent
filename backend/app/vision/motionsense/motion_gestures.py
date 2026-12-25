"""Rule-based MotionSense gesture detection (wave & hand raised) supporting both arms."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Sequence, Tuple

from backend.app.vision.motionsense.math_utils import calculate_angle, is_point_above

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16


class MotionGestureDetector:
    """Detects raised hands and waving motion from MediaPipe 33-point pose landmarks."""

    def __init__(self, history_length: int = 15, min_delta: float = 2.0) -> None:
        self.history_length = max(5, history_length)
        self.min_delta = min_delta
        self.right_wrist_history: Deque[float] = deque(maxlen=self.history_length)
        self.left_wrist_history: Deque[float] = deque(maxlen=self.history_length)

    def reset(self) -> None:
        self.right_wrist_history.clear()
        self.left_wrist_history.clear()

    def _is_waving_history(self, history: Deque[float]) -> bool:
        if len(history) < self.history_length:
            return False
        positions = list(history)
        direction_changes = 0
        for i in range(2, len(positions)):
            prev_dir = positions[i - 1] - positions[i - 2]
            curr_dir = positions[i] - positions[i - 1]
            if prev_dir * curr_dir < 0 and abs(curr_dir) > self.min_delta:
                direction_changes += 1
        return direction_changes >= 2

    def detect(
        self,
        landmarks: Optional[Sequence[Tuple[float, float, float]]],
        raise_threshold: float = 0.0,
    ) -> Optional[str]:
        """Return 'Wave Detected', 'Hand Raised', or None based on pose landmarks."""
        if not landmarks or len(landmarks) < 17:
            return None

        ls = landmarks[LEFT_SHOULDER]
        rs = landmarks[RIGHT_SHOULDER]
        lw = landmarks[LEFT_WRIST]
        rw = landmarks[RIGHT_WRIST]

        self.right_wrist_history.append(rw[0])
        self.left_wrist_history.append(lw[0])

        right_raised = is_point_above((rw[0], rw[1]), (rs[0], rs[1]), threshold=raise_threshold)
        left_raised = is_point_above((lw[0], lw[1]), (ls[0], ls[1]), threshold=raise_threshold)

        if (right_raised and self._is_waving_history(self.right_wrist_history)) or (
            left_raised and self._is_waving_history(self.left_wrist_history)
        ):
            return "Wave Detected"

        if right_raised or left_raised:
            return "Hand Raised"

        return None

    def get_elbow_angles(
        self,
        landmarks: Optional[Sequence[Tuple[float, float, float]]],
    ) -> dict:
        """Return left and right elbow flexion angles in degrees when pose landmarks are present."""
        if not landmarks or len(landmarks) < 17:
            return {"left_elbow_deg": None, "right_elbow_deg": None}
        left_deg = calculate_angle(
            (landmarks[LEFT_SHOULDER][0], landmarks[LEFT_SHOULDER][1]),
            (landmarks[LEFT_ELBOW][0], landmarks[LEFT_ELBOW][1]),
            (landmarks[LEFT_WRIST][0], landmarks[LEFT_WRIST][1]),
        )
        right_deg = calculate_angle(
            (landmarks[RIGHT_SHOULDER][0], landmarks[RIGHT_SHOULDER][1]),
            (landmarks[RIGHT_ELBOW][0], landmarks[RIGHT_ELBOW][1]),
            (landmarks[RIGHT_WRIST][0], landmarks[RIGHT_WRIST][1]),
        )
        return {
            "left_elbow_deg": round(left_deg, 1),
            "right_elbow_deg": round(right_deg, 1),
        }
