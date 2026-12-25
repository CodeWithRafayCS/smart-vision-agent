"""
Lazy, thread-safe Python MediaPipe Tasks service for local face detection (BlazeFace)
and unified MediaPipe status reporting. Never downloads models at runtime.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.app.vision.mediapipe_hub.registry import (
    MediaPipeModelRegistry,
    get_mediapipe_version,
)
from backend.app.vision.object_detection.detector import (
    ModelUnavailableError,
    ObjectDetectionService,
)


class MediaPipeVisionService:
    """Singleton managing lazy local Python MediaPipe FaceDetector inference."""

    _instance: Optional[MediaPipeVisionService] = None
    _init_lock = threading.Lock()

    def __init__(self, registry: Optional[MediaPipeModelRegistry] = None) -> None:
        self.registry = registry or MediaPipeModelRegistry()
        self._face_detector: Any = None
        self._face_error: Optional[str] = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> MediaPipeVisionService:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = MediaPipeVisionService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._init_lock:
            if cls._instance is not None and cls._instance._face_detector is not None:
                try:
                    cls._instance._face_detector.close()
                except Exception:
                    pass
            cls._instance = None

    def close(self) -> None:
        with self._load_lock:
            if self._face_detector is not None:
                try:
                    self._face_detector.close()
                except Exception:
                    pass
                self._face_detector = None

    def get_status(self) -> Dict[str, Any]:
        models: Dict[str, Dict[str, Any]] = {}
        for task, spec in self.registry.list_all().items():
            models[task] = {
                "path": spec.relative_path,
                "available": spec.available,
                "size_kb": spec.size_kb,
                "loaded_backend": task == "face_detector" and self._face_detector is not None,
                "error": self._face_error if task == "face_detector" else None,
            }
        return {
            "mediapipe_version": get_mediapipe_version(),
            "models": models,
        }

    def _get_or_load_face_detector(self, min_confidence: float = 0.5) -> Any:
        if self._face_detector is not None:
            return self._face_detector
        with self._load_lock:
            if self._face_detector is not None:
                return self._face_detector
            spec = self.registry.resolve("face_detector")
            if not spec.available or spec.resolved_path is None:
                detail = (
                    f"Local MediaPipe face detector '{spec.relative_path}' is missing. "
                    "Provision it with: python scripts/download_models.py --suite mediapipe"
                )
                self._face_error = detail
                raise ModelUnavailableError(status="missing", detail=detail)
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                options = mp_vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(spec.resolved_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    min_detection_confidence=max(0.1, min(0.95, min_confidence)),
                )
                self._face_detector = mp_vision.FaceDetector.create_from_options(options)
                self._face_error = None
                return self._face_detector
            except Exception as exc:
                detail = f"Failed to initialize MediaPipe FaceDetector: {exc}"
                self._face_error = detail
                raise ModelUnavailableError(status="error", detail=detail) from exc

    def detect_faces_base64(
        self,
        image_base64: str,
        min_confidence: float = 0.5,
    ) -> Dict[str, Any]:
        """Run local BlazeFace multi-face detection off the FastAPI event loop."""
        t0 = time.perf_counter()
        detector = self._get_or_load_face_detector(min_confidence)
        bgr = ObjectDetectionService.decode_base64_bgr(image_base64)
        if bgr is None or bgr.size == 0:
            raise ValueError("Invalid or undecodable base64 image payload.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        import mediapipe as mp

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._infer_lock:
            result = detector.detect(mp_image)

        faces: List[Dict[str, Any]] = []
        for det in getattr(result, "detections", []) or []:
            bb = det.bounding_box
            score = float(det.categories[0].score) if det.categories else 0.0
            if score < min_confidence:
                continue
            keypoints: List[Dict[str, float]] = []
            for kp in getattr(det, "keypoints", []) or []:
                keypoints.append(
                    {
                        "x": round(float(kp.x), 4),
                        "y": round(float(kp.y), 4),
                    }
                )
            faces.append(
                {
                    "confidence": round(score, 3),
                    "box": {
                        "x1": round(max(0.0, bb.origin_x / max(1, w)), 4),
                        "y1": round(max(0.0, bb.origin_y / max(1, h)), 4),
                        "x2": round(min(1.0, (bb.origin_x + bb.width) / max(1, w)), 4),
                        "y2": round(min(1.0, (bb.origin_y + bb.height) / max(1, h)), 4),
                    },
                    "keypoints": keypoints,
                }
            )

        faces.sort(key=lambda f: f["confidence"], reverse=True)
        return {
            "status": "ok",
            "model": "blaze_face_short_range.tflite",
            "faces": faces,
            "count": len(faces),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
