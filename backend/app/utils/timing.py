"""Timing, moving-average FPS, and standard module result helpers."""

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Deque, Dict, List


@dataclass
class ModuleResult:
    """Standard result contract (Section 5.4): Every module returns frame_id (int counter), module name, detections list, and latency_ms."""

    frame_id: int
    module: str
    detections: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain JSON-serializable dictionary."""
        return {
            "frame_id": self.frame_id,
            "module": self.module,
            "detections": self.detections,
            "latency_ms": round(self.latency_ms, 2),
        }


class MovingAverageFPS:
    """Computes a stable frames-per-second (FPS) reading using a sliding window of recent frame durations rather than a noisy single-frame value."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.window_size = window_size
        # deque with maxlen automatically drops the oldest delta when full
        self._deltas: Deque[float] = deque(maxlen=window_size)
        self._last_time: float | None = None

    def reset(self) -> None:
        """Clear recorded frame times."""
        self._deltas.clear()
        self._last_time = None

    def tick(self, now: float | None = None) -> float:
        """Record a new frame timestamp (in seconds) and return the current moving-average FPS."""
        current = time.perf_counter() if now is None else now
        if self._last_time is not None:
            delta = current - self._last_time
            # Ignore zero or negative deltas to prevent division by zero
            if delta > 1e-6:
                self._deltas.append(delta)
        self._last_time = current
        return self.fps

    @property
    def fps(self) -> float:
        """Return average FPS across the sliding window, or 0.0 if not enough samples."""
        if not self._deltas:
            return 0.0
        avg_delta = sum(self._deltas) / len(self._deltas)
        return 1.0 / avg_delta if avg_delta > 0 else 0.0
