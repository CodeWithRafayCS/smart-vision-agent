"""Focused unit and integration tests for structured Ultralytics hub integration."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app.main import app
from backend.app.vision.object_detection.detector import ModelUnavailableError
from backend.app.vision.ultralytics_hub import (
    COCO_KEYPOINT_NAMES,
    TASK_DEFAULT_FILES,
    UltralyticsModelRegistry,
    UltralyticsMultiTaskService,
)

client = TestClient(app)


def _dummy_b64() -> str:
    img = Image.new("RGB", (320, 240), color=(40, 80, 120))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_registry_resolves_structured_task_folders(tmp_path: Path) -> None:
    reg = UltralyticsModelRegistry(base_dir=tmp_path)
    missing = reg.resolve_task_model("segment")
    assert missing.available is False
    assert missing.folder == tmp_path / "segment"
    assert missing.filename == TASK_DEFAULT_FILES["segment"]

    seg_file = tmp_path / "segment" / TASK_DEFAULT_FILES["segment"]
    seg_file.parent.mkdir(parents=True)
    seg_file.write_bytes(b"fake-weights")

    present = reg.resolve_task_model("segment")
    assert present.available is True
    assert present.resolved_path == seg_file

    with pytest.raises(ValueError):
        reg.get_task_folder("invalid_task")


def test_missing_local_weight_returns_503_without_downloading(tmp_path: Path, monkeypatch) -> None:
    empty_reg = UltralyticsModelRegistry(base_dir=tmp_path)
    svc = UltralyticsMultiTaskService(registry=empty_reg)
    monkeypatch.setattr(UltralyticsMultiTaskService, "get_instance", classmethod(lambda cls: svc))

    with pytest.raises(ModelUnavailableError) as exc_info:
        svc.segment_base64(_dummy_b64())
    assert exc_info.value.status == "missing"

    res = client.post("/vision/ultralytics/segment", json={"image": _dummy_b64()})
    assert res.status_code == 503
    assert res.json()["detail"]["error"] == "model_unavailable"
    assert res.json()["detail"]["task"] == "segment"


def test_status_endpoint_and_coco_keypoints() -> None:
    assert len(COCO_KEYPOINT_NAMES) == 17
    res = client.get("/vision/ultralytics/status")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "tasks" in body
    for task in ("detect", "segment", "pose", "classify"):
        assert task in body["tasks"]


@pytest.mark.integration
def test_integration_real_yolo26_suite_loads_and_infers() -> None:
    """Integration: verify all downloaded YOLO26 nano weights in models/ultralytics/ run cleanly."""
    UltralyticsMultiTaskService.reset_instance()
    svc = UltralyticsMultiTaskService.get_instance()
    status = svc.get_status()
    for task in ("segment", "pose", "classify"):
        if not status["tasks"][task]["weight_present"]:
            pytest.skip(f"Local YOLO26 '{task}' weight not provisioned.")

    img_b64 = _dummy_b64()

    seg = client.post("/vision/ultralytics/segment", json={"image": img_b64, "confidence_threshold": 0.25})
    assert seg.status_code == 200
    assert seg.json()["task"] == "segment"
    assert isinstance(seg.json()["instances"], list)

    pose = client.post("/vision/ultralytics/pose", json={"image": img_b64, "confidence_threshold": 0.25})
    assert pose.status_code == 200
    assert pose.json()["task"] == "pose"
    assert isinstance(pose.json()["poses"], list)

    cls_res = client.post("/vision/ultralytics/classify", json={"image": img_b64, "top_k": 3})
    assert cls_res.status_code == 200
    assert cls_res.json()["task"] == "classify"
    assert len(cls_res.json()["predictions"]) == 3


def test_jarvis_routes_yolo26_voice_commands_and_help() -> None:
    from backend.app.agent.jarvis import JarvisAgent

    agent = JarvisAgent()

    seg = agent.process_command("run segmentation")
    assert seg.action_executed is True
    assert seg.action is not None
    assert seg.action.tool == "run_segmentation"

    live_seg = agent.process_command("show live segmentation masks")
    assert live_seg.action is not None
    assert live_seg.action.tool == "run_segmentation"
    assert live_seg.action.parameters["live"] is True

    pose = agent.process_command("show my pose")
    assert pose.action is not None
    assert pose.action.tool == "run_pose_estimation"

    cls_cmd = agent.process_command("classify this image")
    assert cls_cmd.action is not None
    assert cls_cmd.action.tool == "classify_scene"

    compound = agent.process_command("open camera and run segmentation")
    assert compound.actions is not None
    assert [a.tool for a in compound.actions] == ["open_camera", "run_segmentation"]

    help_q = agent.process_command("what yolo models do you have?")
    assert help_q.action is None
    assert help_q.action_executed is False
    assert "YOLO26" in help_q.speech


def test_low_confidence_detection_gives_honest_disclaimer() -> None:
    import numpy as np
    from backend.app.vision.understanding.visual_ai import VisualUnderstandingService

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = [
        {
            "label": "baseball bat",
            "confidence": 0.25,
            "box": {"x1": 0.1, "y1": 0.2, "x2": 0.25, "y2": 0.8, "pixel_x1": 32, "pixel_y1": 48, "pixel_x2": 80, "pixel_y2": 192},
        }
    ]
    res = VisualUnderstandingService._generate_local_explanation(dets, "what am I holding?", img)
    assert "low-confidence guess" in res["answer"].lower()
    assert "it is identified as" not in res["answer"].lower()
