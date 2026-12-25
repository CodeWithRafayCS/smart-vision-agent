"""Structured, local-first MediaPipe Tasks integration package."""

from backend.app.vision.mediapipe_hub.registry import (
    MEDIAPIPE_MODEL_PATHS,
    MediaPipeModelRegistry,
    get_mediapipe_version,
)
from backend.app.vision.mediapipe_hub.service import MediaPipeVisionService

__all__ = [
    "MEDIAPIPE_MODEL_PATHS",
    "MediaPipeModelRegistry",
    "MediaPipeVisionService",
    "get_mediapipe_version",
]
