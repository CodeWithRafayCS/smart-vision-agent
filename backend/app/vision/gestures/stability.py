"""
Gesture stability tracking and action transition cooldown router.
Implements the 5-of-7 frames stability rule and 500-800ms action cooldown.
"""

from __future__ import annotations

from collections import Counter, deque
import time
from typing import Deque, Optional, Tuple

from backend.app.vision.gestures.rules import GESTURE_ACTIONS, GESTURE_NONE


class GestureStabilityTracker:
    """
    Stabilizes raw frame predictions using a sliding window.
    Rule: A gesture is confirmed only if detected in at least `min_hits`
    out of the last `window_size` frames (default: 5 of 7 frames).
    """

    def __init__(self, window_size: int = 7, min_hits: int = 5) -> None:
        self.window_size = window_size
        self.min_hits = min_hits
        self._window: Deque[str] = deque(maxlen=window_size)
        self.stable_gesture: str = GESTURE_NONE

    def reset(self) -> None:
        """Clear recorded gesture history."""
        self._window.clear()
        self.stable_gesture = GESTURE_NONE

    def update(self, raw_gesture: str) -> str:
        """Add latest raw prediction and return the current stabilized gesture."""
        self._window.append(raw_gesture)

        if len(self._window) < self.min_hits:
            self.stable_gesture = GESTURE_NONE
            return self.stable_gesture

        counts = Counter(self._window)
        most_common, count = counts.most_common(1)[0]

        if most_common != GESTURE_NONE and count >= self.min_hits:
            self.stable_gesture = most_common
        elif count >= self.min_hits:
            self.stable_gesture = GESTURE_NONE

        return self.stable_gesture


class GestureActionTrigger:
    """
    Fires actions only on gesture transitions with a cooldown period
    (500 to 800 ms) to prevent continuous re-triggering while a gesture is held.
    """

    def __init__(self, cooldown_seconds: float = 0.65) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.last_fired_time: float = 0.0
        self.last_fired_gesture: str = GESTURE_NONE
        self.last_action_message: str = ""

    def reset(self) -> None:
        """Reset trigger state."""
        self.last_fired_time = 0.0
        self.last_fired_gesture = GESTURE_NONE
        self.last_action_message = ""

    def process_gesture(
        self,
        stable_gesture: str,
        now: Optional[float] = None,
    ) -> Tuple[Optional[str], float]:
        """
        Check if an action should be triggered:
        - Must be a new gesture compared to last fired gesture
        - Must satisfy cooldown (now - last_fired_time >= cooldown_seconds)

        Returns:
            (action_name_or_None, cooldown_progress_0_to_1)
        """
        current_time = time.perf_counter() if now is None else now
        elapsed = current_time - self.last_fired_time
        cooldown_remaining = max(0.0, self.cooldown_seconds - elapsed)
        cooldown_progress = min(1.0, elapsed / self.cooldown_seconds) if self.cooldown_seconds > 0 else 1.0

        triggered_action: Optional[str] = None

        if (
            stable_gesture != GESTURE_NONE
            and stable_gesture != self.last_fired_gesture
            and cooldown_remaining == 0.0
        ):
            action_desc = GESTURE_ACTIONS.get(stable_gesture)
            if action_desc:
                triggered_action = action_desc
                self.last_action_message = f"[{stable_gesture}] -> {action_desc}"
                self.last_fired_time = current_time
                self.last_fired_gesture = stable_gesture
                cooldown_progress = 0.0

        if stable_gesture == GESTURE_NONE:
            # Reset fired gesture so the user can re-trigger after lowering hand
            self.last_fired_gesture = GESTURE_NONE

        return triggered_action, cooldown_progress
