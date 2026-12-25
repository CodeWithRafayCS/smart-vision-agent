"""Unified MotionSense status reporting across existing local YOLO & MediaPipe assets."""

from __future__ import annotations

from typing import Any, Dict

from backend.app.vision.mediapipe_hub import MediaPipeModelRegistry, get_mediapipe_version
from backend.app.vision.object_detection.detector import ObjectDetectionService


def get_motionsense_status() -> Dict[str, Any]:
    """Report readiness of the MotionSense pipeline (reusing existing local weights)."""
    det = ObjectDetectionService.get_instance().get_status_info()
    mp_reg = MediaPipeModelRegistry()
    pose_spec = mp_reg.resolve("pose_landmarker")
    hands_spec = mp_reg.resolve("gesture_recognizer")

    return {
        "status": "ok",
        "ready": bool(pose_spec.available and hands_spec.available),
        "repo": "https://github.com/lizey19/motionsense",
        "license": "MIT",
        "mediapipe_version": get_mediapipe_version(),
        "components": {
            "person_detector": {
                "ready": det["ready"],
                "model": det["model_name"],
            },
            "pose_landmarker": {
                "ready": pose_spec.available,
                "path": pose_spec.relative_path,
            },
            "hand_landmarker": {
                "ready": hands_spec.available,
                "path": hands_spec.relative_path,
            },
        },
        "palette": {
            "bone_glow": "#00ffff",
            "joint_glow": "#ff00c8",
        },
        "gestures": ["Wave Detected", "Hand Raised"],
    }
