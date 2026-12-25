"""Read-only Control Center palette & feature metadata (privacy-preserving: no frames saved to disk)."""

from __future__ import annotations

from typing import Any, Dict, List

from backend.app.vision.mediapipe_hub import MediaPipeModelRegistry
from backend.app.vision.object_detection.detector import ObjectDetectionService

BRUSH_PALETTE: List[Dict[str, str]] = [
    {"name": "Neon Cyan", "hex": "#00ffff"},
    {"name": "Neon Pink", "hex": "#ff00c8"},
    {"name": "Violet", "hex": "#a78bfa"},
    {"name": "Gold", "hex": "#f5a623"},
    {"name": "Lime", "hex": "#4ade80"},
]


def control_center_status() -> Dict[str, Any]:
    """Return readiness for finger air drawing, screenshot capture, and video recording."""
    det = ObjectDetectionService.get_instance().get_status_info()
    hands = MediaPipeModelRegistry().resolve("gesture_recognizer")
    return {
        "status": "ok",
        "repo": "https://github.com/malakmohamed172/ai-vision-control-center",
        "storage_mode": "browser_download_only",
        "frames_saved_to_server_disk": False,
        "features": {
            "air_drawing": hands.available,
            "screenshots": True,
            "video_recording": True,
            "object_detection": det["ready"],
        },
        "brush_palette": BRUSH_PALETTE,
        "gestures": {
            "index_finger_up": "Draw in the air",
            "open_palm": "Pause / lift brush",
            "thumbs_up": "Next brush color",
        },
    }
