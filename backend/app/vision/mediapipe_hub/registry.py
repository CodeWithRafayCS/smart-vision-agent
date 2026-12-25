"""
Canonical local registry for MediaPipe Tasks models (Apache-2.0).
Resolves `.task` and `.tflite` assets strictly on disk without triggering downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MODELS_DIR = PROJECT_ROOT / "models"

# Relative paths from project root
MEDIAPIPE_MODEL_PATHS: Dict[str, str] = {
    "gesture_recognizer": "models/gesture_recognizer.task",
    "face_landmarker": "models/face_landmarker.task",
    "pose_landmarker": "models/pose_landmarker_full.task",
    "image_segmenter": "models/mediapipe/image_segmenter/selfie_segmenter_landscape.tflite",
    "face_detector": "models/mediapipe/face_detector/blaze_face_short_range.tflite",
}


@dataclass(frozen=True)
class MediaPipeModelSpec:
    task: str
    relative_path: str
    resolved_path: Optional[Path]
    available: bool
    size_kb: Optional[float]


def get_mediapipe_version() -> Optional[str]:
    """Return installed Python MediaPipe version safely."""
    try:
        import mediapipe as mp

        return str(getattr(mp, "__version__", "unknown"))
    except Exception:
        return None


class MediaPipeModelRegistry:
    """Resolves local MediaPipe task bundles without remote downloads."""

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = root_dir or PROJECT_ROOT

    def resolve(self, task: str) -> MediaPipeModelSpec:
        if task not in MEDIAPIPE_MODEL_PATHS:
            raise ValueError(
                f"Unsupported MediaPipe task '{task}'. Expected one of: {sorted(MEDIAPIPE_MODEL_PATHS)}."
            )
        rel = MEDIAPIPE_MODEL_PATHS[task]
        candidate = self.root_dir / rel
        available = candidate.is_file() and candidate.stat().st_size > 0
        size_kb = round(candidate.stat().st_size / 1024.0, 1) if available else None
        return MediaPipeModelSpec(
            task=task,
            relative_path=rel,
            resolved_path=candidate if available else None,
            available=available,
            size_kb=size_kb,
        )

    def list_all(self) -> Dict[str, MediaPipeModelSpec]:
        return {task: self.resolve(task) for task in MEDIAPIPE_MODEL_PATHS}
