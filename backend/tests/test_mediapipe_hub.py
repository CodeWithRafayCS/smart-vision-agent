"""Focused unit and integration tests for structured MediaPipe hub integration."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app.main import app
from backend.app.vision.mediapipe_hub import (
    MEDIAPIPE_MODEL_PATHS,
    MediaPipeModelRegistry,
    MediaPipeVisionService,
    get_mediapipe_version,
)
from backend.app.vision.object_detection.detector import ModelUnavailableError

client = TestClient(app)


def _dummy_b64() -> str:
    img = Image.new("RGB", (320, 240), color=(90, 120, 150))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_mediapipe_registry_resolves_local_paths(tmp_path: Path) -> None:
    reg = MediaPipeModelRegistry(root_dir=tmp_path)
    missing = reg.resolve("face_detector")
    assert missing.available is False
    assert missing.relative_path == MEDIAPIPE_MODEL_PATHS["face_detector"]

    target = tmp_path / MEDIAPIPE_MODEL_PATHS["face_detector"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"fake-tflite")

    found = reg.resolve("face_detector")
    assert found.available is True
    assert found.resolved_path == target

    with pytest.raises(ValueError):
        reg.resolve("unknown_task")


def test_mediapipe_missing_weight_returns_503(tmp_path: Path, monkeypatch) -> None:
    empty_reg = MediaPipeModelRegistry(root_dir=tmp_path)
    svc = MediaPipeVisionService(registry=empty_reg)
    monkeypatch.setattr(MediaPipeVisionService, "get_instance", classmethod(lambda cls: svc))

    with pytest.raises(ModelUnavailableError) as exc_info:
        svc.detect_faces_base64(_dummy_b64())
    assert exc_info.value.status == "missing"

    res = client.post("/vision/mediapipe/face-detect", json={"image": _dummy_b64()})
    assert res.status_code == 503
    assert res.json()["detail"]["error"] == "model_unavailable"


def test_mediapipe_status_endpoint() -> None:
    res = client.get("/vision/mediapipe/status")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert get_mediapipe_version() is not None
    for task in MEDIAPIPE_MODEL_PATHS:
        assert task in body["models"]


@pytest.mark.integration
def test_integration_real_mediapipe_blazeface_loads_and_runs() -> None:
    """Integration: verify real local blaze_face_short_range.tflite loads and runs in Python MediaPipe."""
    MediaPipeVisionService.reset_instance()
    svc = MediaPipeVisionService.get_instance()
    st = svc.get_status()
    if not st["models"]["face_detector"]["available"]:
        pytest.skip("Local blaze_face_short_range.tflite not provisioned.")

    res = client.post("/vision/mediapipe/face-detect", json={"image": _dummy_b64(), "min_confidence": 0.5})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model"] == "blaze_face_short_range.tflite"
    assert isinstance(body["faces"], list)
    assert body["latency_ms"] >= 0


def test_jarvis_routes_mediapipe_voice_commands() -> None:
    from backend.app.agent.jarvis import JarvisAgent

    agent = JarvisAgent()

    blur = agent.process_command("blur my background")
    assert blur.action is not None
    assert blur.action.tool == "set_background_effect"
    assert blur.action.parameters["mode"] == "blur"

    violet = agent.process_command("violet backdrop")
    assert violet.action is not None
    assert violet.action.tool == "set_background_effect"
    assert violet.action.parameters["mode"] == "violet"

    off = agent.process_command("remove blur")
    assert off.action is not None
    assert off.action.tool == "set_background_effect"
    assert off.action.parameters["mode"] == "off"

    faces = agent.process_command("detect faces")
    assert faces.action is not None
    assert faces.action.tool == "detect_faces"
