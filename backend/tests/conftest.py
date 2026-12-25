"""Pytest fixtures isolating fast unit/API tests from real YOLO weights and Windows SAPI TTS."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, List
import pytest


class FakeBoxTensor:
    def __init__(self, coords: List[float]) -> None:
        self._coords = coords

    def item(self) -> float:
        return self._coords[0]

    def tolist(self) -> List[float]:
        return list(self._coords)


class FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: List[float]) -> None:
        self.cls = [FakeBoxTensor([float(cls_id)])]
        self.conf = [FakeBoxTensor([float(conf)])]
        self.xyxy = [FakeBoxTensor(xyxy)]


class FakeYOLOResult:
    def __init__(self, names: dict[int, str], boxes: List[FakeBox]) -> None:
        self.names = names
        self.boxes = boxes


class FakeYOLO:
    """Lightweight deterministic stand-in for Ultralytics YOLO in non-integration unit tests."""

    names_map = {0: "person", 39: "bottle", 67: "cell phone", 73: "book"}

    def __init__(self, _model_path: str) -> None:
        self.calls: List[dict[str, Any]] = []

    def __call__(self, img: Any, conf: float = 0.25, iou: float = 0.45, verbose: bool = False):
        self.calls.append({"shape": getattr(img, "shape", None), "conf": conf, "iou": iou})
        return [FakeYOLOResult(self.names_map, [])]


@pytest.fixture(autouse=True)
def isolate_unit_tests(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """
    For non-integration tests:
    - Stub YOLO and local weight lookup so CI never depends on binary weight files.
    - Stub LocalTTSService so Windows COM/SAPI subprocesses never spawn.
    - Reset detector and JARVIS session singletons around every test.
    """
    from backend.app.agent.jarvis import jarvis_session_manager
    from backend.app.vision.object_detection import detector as det_mod
    from backend.app.vision.object_detection.memory import visual_memory_manager
    from backend.app.vision.understanding import ocr as ocr_mod
    from backend.app.vision.understanding.visual_ai import VisualUnderstandingService
    from backend.app.voice import tts as tts_mod

    jarvis_session_manager.reset()
    visual_memory_manager.reset()
    ocr_mod.LocalOCRService.reset_instance()
    VisualUnderstandingService.reset_cache()

    if "integration" in request.keywords:
        det_mod.ObjectDetectionService.reset_instance()
        yield
        det_mod.ObjectDetectionService.reset_instance()
        jarvis_session_manager.reset()
        visual_memory_manager.reset()
        ocr_mod.LocalOCRService.reset_instance()
        VisualUnderstandingService.reset_cache()
        return

    det_mod.ObjectDetectionService.reset_instance()
    monkeypatch.setattr(det_mod, "YOLO", FakeYOLO)
    monkeypatch.setattr(det_mod, "resolve_local_yolo_path", lambda _cfg: Path(__file__))
    monkeypatch.setattr(ocr_mod._WinRTOCRWorker, "is_platform_supported", lambda _self: False)

    # Deterministic dummy WAV (>1KB base64) requiring zero OS audio drivers
    dummy_wav_bytes = b"RIFF" + b"\x00" * 1024
    dummy_wav_b64 = base64.b64encode(dummy_wav_bytes).decode("ascii")
    monkeypatch.setattr(
        tts_mod.LocalTTSService,
        "synthesize_wav_base64",
        lambda self, text, rate=1.0, timeout_seconds=None: dummy_wav_b64 if text.strip() else "",
    )

    yield

    det_mod.ObjectDetectionService.reset_instance()
    jarvis_session_manager.reset()
    visual_memory_manager.reset()
    ocr_mod.LocalOCRService.reset_instance()
    VisualUnderstandingService.reset_cache()
