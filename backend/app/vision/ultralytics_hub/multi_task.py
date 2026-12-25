"""
Thread-safe, lazy, local-first multi-task runner for Ultralytics YOLO26 models:
- segment: instance segmentation (bounding boxes + simplified polygon contours)
- pose:    body pose estimation (bounding boxes + 17 named COCO keypoints)
- classify: ImageNet-1000 top-K image classification

Never downloads weights at runtime. Raises ModelUnavailableError when a local
weight file is missing or fails to load.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from backend.app.vision.object_detection.detector import (
    ModelUnavailableError,
    ObjectDetectionService,
)
from backend.app.vision.ultralytics_hub.registry import (
    COCO_KEYPOINT_NAMES,
    TASK_DEFAULT_FILES,
    UltralyticsModelRegistry,
    get_ultralytics_version,
    list_tracker_configs,
)

SUPPORTED_MULTI_TASKS = ("segment", "pose", "classify", "open_vocab")


class UltralyticsMultiTaskService:
    """Singleton managing lazy local Ultralytics task models with per-task locking."""

    _instance: Optional[UltralyticsMultiTaskService] = None
    _init_lock = threading.Lock()

    def __init__(self, registry: Optional[UltralyticsModelRegistry] = None) -> None:
        self.registry = registry or UltralyticsModelRegistry()
        self._models: Dict[str, YOLO] = {}
        self._errors: Dict[str, str] = {}
        self._model_locks: Dict[str, threading.Lock] = {
            task: threading.Lock() for task in SUPPORTED_MULTI_TASKS
        }
        self._infer_locks: Dict[str, threading.Lock] = {
            task: threading.Lock() for task in SUPPORTED_MULTI_TASKS
        }

    @classmethod
    def get_instance(cls) -> UltralyticsMultiTaskService:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = UltralyticsMultiTaskService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for controlled unit tests)."""
        with cls._init_lock:
            cls._instance = None

    def _get_or_load_model(self, task: str) -> YOLO:
        if task not in SUPPORTED_MULTI_TASKS:
            raise ValueError(f"Unsupported task '{task}'.")

        if task in self._models:
            return self._models[task]

        with self._model_locks[task]:
            if task in self._models:
                return self._models[task]

            spec = self.registry.resolve_task_model(task)
            if not spec.available or spec.resolved_path is None:
                detail = (
                    f"Local Ultralytics '{task}' weight '{spec.filename}' not found in "
                    f"'{spec.folder}'. Download it via scripts/download_models.py."
                )
                self._errors[task] = detail
                raise ModelUnavailableError(status="missing", detail=detail)

            try:
                if task == "open_vocab":
                    from ultralytics import YOLOE

                    model = YOLOE(str(spec.resolved_path))
                else:
                    model = YOLO(str(spec.resolved_path))
                self._models[task] = model
                self._errors.pop(task, None)
                print(
                    f"[UltralyticsMultiTaskService] Loaded '{task}' model: {spec.resolved_path}"
                )
                return model
            except Exception as exc:
                detail = f"Failed to load Ultralytics '{task}' model: {exc}"
                self._errors[task] = detail
                raise ModelUnavailableError(status="error", detail=detail) from exc

    def get_status(self) -> Dict[str, Any]:
        """Return structured availability and runtime status across all Ultralytics tasks."""
        tasks_status: Dict[str, Dict[str, Any]] = {}
        for task, spec in self.registry.list_all().items():
            is_loaded = task in self._models
            if task == "detect":
                det_info = ObjectDetectionService.get_instance().get_status_info()
                tasks_status[task] = {
                    "filename": spec.filename,
                    "folder": str(spec.folder),
                    "weight_present": spec.available,
                    "size_mb": spec.size_mb,
                    "loaded": det_info["ready"],
                    "active_model": det_info["model_name"],
                    "status": det_info["status"],
                    "error": det_info["error"],
                }
            else:
                tasks_status[task] = {
                    "filename": spec.filename,
                    "folder": str(spec.folder),
                    "weight_present": spec.available,
                    "size_mb": spec.size_mb,
                    "loaded": is_loaded,
                    "status": (
                        "ready"
                        if is_loaded
                        else ("available" if spec.available else "missing")
                    ),
                    "error": self._errors.get(task),
                }

        return {
            "ultralytics_version": get_ultralytics_version(),
            "base_dir": str(self.registry.base_dir),
            "default_files": dict(TASK_DEFAULT_FILES),
            "trackers_available": list_tracker_configs(),
            "tasks": tasks_status,
        }

    def _decode_or_raise(self, image_base64: str) -> np.ndarray:
        bgr = ObjectDetectionService.decode_base64_bgr(image_base64)
        if bgr is None or bgr.size == 0:
            raise ValueError("Invalid or undecodable base64 image payload.")
        return bgr

    @staticmethod
    def _simplify_polygon(
        xy: np.ndarray,
        img_w: int,
        img_h: int,
        max_points: int = 32,
    ) -> List[List[float]]:
        """Downsample & normalize a segmentation mask polygon for lightweight JSON transport."""
        if xy is None or len(xy) < 3:
            return []
        pts = np.asarray(xy, dtype=np.float32)
        if len(pts) > max_points:
            # Douglas-Peucker approximation keeps silhouette crisp while capping payload size
            contour = pts.reshape(-1, 1, 2)
            peri = float(cv2.arcLength(contour, True))
            approx = cv2.approxPolyDP(contour, max(1.5, 0.008 * peri), True).reshape(-1, 2)
            if len(approx) > max_points:
                step = max(1, len(approx) // max_points)
                approx = approx[::step][:max_points]
            pts = approx
        return [
            [round(float(x) / max(1, img_w), 4), round(float(y) / max(1, img_h), 4)]
            for x, y in pts
        ]

    def segment_base64(
        self,
        image_base64: str,
        confidence_threshold: float = 0.35,
        max_polygon_points: int = 32,
    ) -> Dict[str, Any]:
        """Run local YOLO26 instance segmentation and return boxes + normalized polygons."""
        t0 = time.perf_counter()
        model = self._get_or_load_model("segment")
        bgr = self._decode_or_raise(image_base64)
        h, w = bgr.shape[:2]

        with self._infer_locks["segment"]:
            results = model(bgr, conf=confidence_threshold, iou=0.45, verbose=False)

        instances: List[Dict[str, Any]] = []
        if results and len(results) > 0:
            r = results[0]
            boxes = r.boxes
            masks = r.masks
            if boxes is not None:
                polys = masks.xy if masks is not None else []
                for idx, box in enumerate(boxes):
                    cls_id = int(box.cls[0].item())
                    label = r.names.get(cls_id, f"object_{cls_id}")
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].tolist()
                    polygon = (
                        self._simplify_polygon(polys[idx], w, h, max_polygon_points)
                        if idx < len(polys)
                        else []
                    )
                    instances.append(
                        {
                            "label": label,
                            "confidence": round(conf, 3),
                            "box": {
                                "x1": round(xyxy[0] / max(1, w), 4),
                                "y1": round(xyxy[1] / max(1, h), 4),
                                "x2": round(xyxy[2] / max(1, w), 4),
                                "y2": round(xyxy[3] / max(1, h), 4),
                                "pixel_x1": int(xyxy[0]),
                                "pixel_y1": int(xyxy[1]),
                                "pixel_x2": int(xyxy[2]),
                                "pixel_y2": int(xyxy[3]),
                            },
                            "polygon": polygon,
                        }
                    )

        instances.sort(key=lambda item: item["confidence"], reverse=True)
        return {
            "status": "ok",
            "task": "segment",
            "model": TASK_DEFAULT_FILES["segment"],
            "instances": instances,
            "count": len(instances),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def pose_base64(
        self,
        image_base64: str,
        confidence_threshold: float = 0.35,
    ) -> Dict[str, Any]:
        """Run local YOLO26 pose estimation and return detected persons + 17 COCO keypoints."""
        t0 = time.perf_counter()
        model = self._get_or_load_model("pose")
        bgr = self._decode_or_raise(image_base64)
        h, w = bgr.shape[:2]

        with self._infer_locks["pose"]:
            results = model(bgr, conf=confidence_threshold, verbose=False)

        poses: List[Dict[str, Any]] = []
        if results and len(results) > 0:
            r = results[0]
            boxes = r.boxes
            kpts = r.keypoints
            if boxes is not None and kpts is not None and kpts.xy is not None:
                xy_arr = kpts.xy.cpu().numpy()
                conf_arr = kpts.conf.cpu().numpy() if kpts.conf is not None else None
                for idx, box in enumerate(boxes):
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].tolist()
                    keypoints: List[Dict[str, Any]] = []
                    if idx < len(xy_arr):
                        for kp_idx, (kx, ky) in enumerate(xy_arr[idx]):
                            kp_name = (
                                COCO_KEYPOINT_NAMES[kp_idx]
                                if kp_idx < len(COCO_KEYPOINT_NAMES)
                                else f"kp_{kp_idx}"
                            )
                            kp_conf = (
                                round(float(conf_arr[idx][kp_idx]), 3)
                                if conf_arr is not None
                                else None
                            )
                            keypoints.append(
                                {
                                    "name": kp_name,
                                    "x": round(float(kx) / max(1, w), 4),
                                    "y": round(float(ky) / max(1, h), 4),
                                    "confidence": kp_conf,
                                }
                            )
                    poses.append(
                        {
                            "confidence": round(conf, 3),
                            "box": {
                                "x1": round(xyxy[0] / max(1, w), 4),
                                "y1": round(xyxy[1] / max(1, h), 4),
                                "x2": round(xyxy[2] / max(1, w), 4),
                                "y2": round(xyxy[3] / max(1, h), 4),
                            },
                            "keypoints": keypoints,
                        }
                    )

        return {
            "status": "ok",
            "task": "pose",
            "model": TASK_DEFAULT_FILES["pose"],
            "poses": poses,
            "count": len(poses),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def classify_base64(
        self,
        image_base64: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Run local YOLO26 ImageNet classification and return top-K predictions."""
        t0 = time.perf_counter()
        model = self._get_or_load_model("classify")
        bgr = self._decode_or_raise(image_base64)
        k = max(1, min(10, int(top_k)))

        with self._infer_locks["classify"]:
            results = model(bgr, verbose=False)

        predictions: List[Dict[str, Any]] = []
        if results and len(results) > 0:
            r = results[0]
            probs = r.probs
            if probs is not None:
                data = probs.data.cpu().numpy()
                top_indices = np.argsort(data)[::-1][:k]
                for cls_id in top_indices:
                    cid = int(cls_id)
                    predictions.append(
                        {
                            "class_id": cid,
                            "label": str(r.names.get(cid, f"class_{cid}")),
                            "confidence": round(float(data[cid]), 4),
                        }
                    )

        return {
            "status": "ok",
            "task": "classify",
            "model": TASK_DEFAULT_FILES["classify"],
            "predictions": predictions,
            "top_label": predictions[0]["label"] if predictions else None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def is_open_vocab_available(self) -> bool:
        """Return True strictly when the local YOLOE-26 prompt-free weight exists on disk."""
        return self.registry.resolve_task_model("open_vocab").available

    def detect_open_vocab_bgr(
        self,
        bgr: np.ndarray,
        confidence_threshold: float = 0.22,
    ) -> List[Dict[str, Any]]:
        """
        Run local 4,585-class prompt-free YOLOE-26 detection on a BGR frame.
        Returns normalized bounding boxes compatible with VisualUnderstandingService.
        Never downloads weights at runtime.
        """
        if bgr is None or bgr.size == 0 or not self.is_open_vocab_available():
            return []
        model = self._get_or_load_model("open_vocab")
        h, w = bgr.shape[:2]
        if h == 0 or w == 0:
            return []

        with self._infer_locks["open_vocab"]:
            results = model(bgr, conf=confidence_threshold, iou=0.45, verbose=False)

        dets: List[Dict[str, Any]] = []
        if not results:
            return dets
        r = results[0]
        if r.boxes is None:
            return dets
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            label = str(r.names.get(cls_id, f"object_{cls_id}")).strip().lower()
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()
            dets.append(
                {
                    "label": label,
                    "confidence": round(conf, 2),
                    "source": "yoloe_open_vocab",
                    "box": {
                        "x1": round(xyxy[0] / max(1, w), 4),
                        "y1": round(xyxy[1] / max(1, h), 4),
                        "x2": round(xyxy[2] / max(1, w), 4),
                        "y2": round(xyxy[3] / max(1, h), 4),
                        "pixel_x1": int(xyxy[0]),
                        "pixel_y1": int(xyxy[1]),
                        "pixel_x2": int(xyxy[2]),
                        "pixel_y2": int(xyxy[3]),
                    },
                }
            )
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        return dets
