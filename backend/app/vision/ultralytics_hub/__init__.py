"""Structured, local-first multi-task Ultralytics YOLO integration package."""

from backend.app.vision.ultralytics_hub.multi_task import UltralyticsMultiTaskService
from backend.app.vision.ultralytics_hub.registry import (
    COCO_KEYPOINT_NAMES,
    TASK_DEFAULT_FILES,
    UltralyticsModelRegistry,
)

__all__ = [
    "COCO_KEYPOINT_NAMES",
    "TASK_DEFAULT_FILES",
    "UltralyticsModelRegistry",
    "UltralyticsMultiTaskService",
]
