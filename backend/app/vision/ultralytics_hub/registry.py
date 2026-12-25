"""
Canonical local registry for structured Ultralytics YOLO task weights.
Organizes weights under `models/ultralytics/{detect,segment,pose,classify}/`
and resolves files strictly on disk without triggering automatic downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ULTRALYTICS_MODELS_DIR = PROJECT_ROOT / "models" / "ultralytics"

TASK_DEFAULT_FILES: Dict[str, str] = {
    "detect": "yolo26n.pt",
    "segment": "yolo26n-seg.pt",
    "pose": "yolo26n-pose.pt",
    "classify": "yolo26n-cls.pt",
    "open_vocab": "yoloe-26n-seg-pf.pt",
}

COCO_KEYPOINT_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


@dataclass(frozen=True)
class TaskModelSpec:
    task: str
    folder: Path
    filename: str
    resolved_path: Optional[Path]
    available: bool
    size_mb: Optional[float]


def get_ultralytics_version() -> Optional[str]:
    """Return installed Ultralytics package version without importing heavy submodules."""
    try:
        import ultralytics

        return str(getattr(ultralytics, "__version__", "unknown"))
    except Exception:
        return None


def list_tracker_configs() -> List[str]:
    """List tracker YAML configs shipped with the installed Ultralytics package."""
    try:
        import ultralytics

        cfg_dir = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers"
        if not cfg_dir.is_dir():
            return []
        return sorted(p.name for p in cfg_dir.glob("*.yaml"))
    except Exception:
        return []


class UltralyticsModelRegistry:
    """Resolves local Ultralytics weights strictly inside structured task folders."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or ULTRALYTICS_MODELS_DIR

    def get_task_folder(self, task: str) -> Path:
        if task not in TASK_DEFAULT_FILES:
            raise ValueError(
                f"Unsupported Ultralytics task '{task}'. Expected one of: {sorted(TASK_DEFAULT_FILES)}."
            )
        return self.base_dir / task

    def resolve_task_model(self, task: str, filename: Optional[str] = None) -> TaskModelSpec:
        folder = self.get_task_folder(task)
        target_name = filename or TASK_DEFAULT_FILES[task]
        candidate = folder / target_name
        available = candidate.is_file() and candidate.stat().st_size > 0
        size_mb = round(candidate.stat().st_size / (1024 * 1024), 2) if available else None
        return TaskModelSpec(
            task=task,
            folder=folder,
            filename=target_name,
            resolved_path=candidate if available else None,
            available=available,
            size_mb=size_mb,
        )

    def list_all(self) -> Dict[str, TaskModelSpec]:
        return {task: self.resolve_task_model(task) for task in TASK_DEFAULT_FILES}
