"""
Local YOLO Object Detection Service for Smart Vision AI.
Provides real-time multi-class object detection (books, smartphones, laptops, bottles, etc.)
with thread-safe inference, model warmup, and center-crop fallback for close-up items.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from backend.app.core.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[4]


class ModelUnavailableError(RuntimeError):
    """Raised when object detection is requested while the detector is not ready."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def resolve_local_yolo_path(configured_path: str) -> Optional[Path]:
    """Resolve an existing local YOLO weight file without triggering remote downloads."""
    candidate = Path(configured_path)
    search_order = (
        [candidate]
        if candidate.is_absolute()
        else [
            PROJECT_ROOT / candidate,
            PROJECT_ROOT / "models" / "ultralytics" / "detect" / candidate.name,
            PROJECT_ROOT / "models" / candidate.name,
            Path.cwd() / candidate,
        ]
    )
    for path in search_order:
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


class ObjectDetectionService:
    _instance: Optional[ObjectDetectionService] = None
    _init_lock = threading.Lock()

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.yolo_model_path
        self.resolved_path: Optional[Path] = None
        self.model: Optional[YOLO] = None
        self.status: str = "uninitialized"  # uninitialized | ready | missing | error
        self.init_error: Optional[str] = None
        self._infer_lock = threading.Lock()
        self._load_model()

    @classmethod
    def get_instance(cls) -> ObjectDetectionService:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = ObjectDetectionService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for controlled testing)."""
        with cls._init_lock:
            cls._instance = None

    def _load_model(self) -> None:
        resolved = resolve_local_yolo_path(self.model_name)
        if resolved is None:
            self.model = None
            self.resolved_path = None
            self.status = "missing"
            self.init_error = (
                f"Local YOLO weight '{self.model_name}' was not found in project root or models/. "
                "Provision local weights via scripts/download_models.py before running inference."
            )
            print(f"[ObjectDetectionService] Missing YOLO model: {self.init_error}")
            return

        self.resolved_path = resolved
        try:
            self.model = YOLO(str(resolved))
            # Warm up once so the first live request responds immediately
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            with self._infer_lock:
                self.model(dummy, conf=0.5, verbose=False)
            self.status = "ready"
            self.init_error = None
            print(f"[ObjectDetectionService] Loaded and warmed up YOLO model: {resolved}")
        except Exception as e:
            print(f"[ObjectDetectionService] Failed to load YOLO from {resolved}: {e}")
            self.model = None
            self.status = "error"
            self.init_error = str(e)

    def is_ready(self) -> bool:
        return self.model is not None and self.status == "ready"

    def get_status_info(self) -> Dict[str, Any]:
        """Return structured readiness metadata distinguishing missing vs failed vs ready."""
        return {
            "ready": self.is_ready(),
            "status": self.status,
            "model_name": self.model_name,
            "model_path": str(self.resolved_path) if self.resolved_path else None,
            "error": self.init_error,
        }

    def require_ready(self) -> None:
        """Raise ModelUnavailableError if inference cannot execute."""
        if not self.is_ready():
            raise ModelUnavailableError(
                status=self.status,
                detail=self.init_error or "Object detection model is unavailable.",
            )

    @staticmethod
    def decode_base64_bgr(image_base64: str) -> Optional[np.ndarray]:
        """Decode a base64 JPEG/PNG string into an OpenCV BGR numpy array."""
        try:
            if "," in image_base64:
                image_base64 = image_base64.split(",", 1)[1]
            img_bytes = base64.b64decode(image_base64)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            np_img = np.array(pil_img)
            return cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[ObjectDetectionService] Decode error: {e}")
            return None

    def detect_image(
        self,
        img: np.ndarray,
        confidence_threshold: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Run YOLO inference on a BGR or RGB numpy image."""
        self.require_ready()
        if img is None or img.size == 0:
            return []

        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return []

        with self._infer_lock:
            results = self.model(img, conf=confidence_threshold, iou=0.45, verbose=False)  # type: ignore[misc]

        detections: List[Dict[str, Any]] = []
        if not results or len(results) == 0:
            return detections

        r = results[0]
        boxes = r.boxes
        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            label = r.names.get(cls_id, f"object_{cls_id}")
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

            detections.append(
                {
                    "label": label,
                    "confidence": round(conf, 2),
                    "box": {
                        "x1": round(xyxy[0] / w, 4),
                        "y1": round(xyxy[1] / h, 4),
                        "x2": round(xyxy[2] / w, 4),
                        "y2": round(xyxy[3] / h, 4),
                        "pixel_x1": int(xyxy[0]),
                        "pixel_y1": int(xyxy[1]),
                        "pixel_x2": int(xyxy[2]),
                        "pixel_y2": int(xyxy[3]),
                    },
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def detect_for_understanding(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """
        Multi-pass detection for Jarvis visual identification:
        1. Full frame at conf=0.24
        2. Center-focus 65% crop at conf=0.18 if no non-person item is found
           (catches handheld items held close to the webcam).
        """
        self.require_ready()
        if img is None or img.size == 0:
            return []

        detections = self.detect_image(img, confidence_threshold=0.24)
        non_person = [d for d in detections if d["label"] != "person"]
        if non_person:
            return detections

        h, w = img.shape[:2]
        if h < 40 or w < 40:
            return detections

        x1_c, y1_c = int(w * 0.175), int(h * 0.175)
        x2_c, y2_c = int(w * 0.825), int(h * 0.825)
        crop = img[y1_c:y2_c, x1_c:x2_c]
        crop_dets = self.detect_image(crop, confidence_threshold=0.18)

        crop_w = max(1, x2_c - x1_c)
        crop_h = max(1, y2_c - y1_c)

        existing_labels = {d["label"] for d in detections}
        for d in crop_dets:
            if d["label"] == "person":
                continue
            bx = d["box"]
            px1 = x1_c + int(bx["x1"] * crop_w)
            py1 = y1_c + int(bx["y1"] * crop_h)
            px2 = x1_c + int(bx["x2"] * crop_w)
            py2 = y1_c + int(bx["y2"] * crop_h)

            if d["label"] not in existing_labels:
                detections.append(
                    {
                        "label": d["label"],
                        "confidence": d["confidence"],
                        "box": {
                            "x1": round(px1 / w, 4),
                            "y1": round(py1 / h, 4),
                            "x2": round(px2 / w, 4),
                            "y2": round(py2 / h, 4),
                            "pixel_x1": px1,
                            "pixel_y1": py1,
                            "pixel_x2": px2,
                            "pixel_y2": py2,
                        },
                    }
                )
                existing_labels.add(d["label"])

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def detect_base64(
        self,
        image_base64: str,
        confidence_threshold: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Decode base64 JPEG/PNG and run YOLO object detection."""
        self.require_ready()
        bgr_img = self.decode_base64_bgr(image_base64)
        if bgr_img is None:
            raise ValueError("Invalid or undecodable base64 image payload.")
        return self.detect_image(bgr_img, confidence_threshold)
