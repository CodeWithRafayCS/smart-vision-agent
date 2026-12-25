"""Unit tests for Object Detection and Visual Understanding API endpoints."""

import base64
import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def create_dummy_base64_image(w=200, h=200, color=(100, 150, 200)) -> str:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def test_detect_objects_endpoint():
    img_b64 = create_dummy_base64_image()
    res = client.post("/detect/objects", json={"image": img_b64, "confidence_threshold": 0.25})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "detections" in data
    assert "latency_ms" in data


def test_describe_visual_endpoint():
    img_b64 = create_dummy_base64_image()
    res = client.post(
        "/vision/describe",
        json={"image": img_b64, "prompt": "What am I holding?"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "answer" in data
    assert len(data["answer"]) > 10


def test_describe_visual_color_and_count_reasoning():
    from backend.app.vision.understanding.visual_ai import VisualUnderstandingService

    # Blue test image with synthetic bottle detection
    blue_img = np.full((200, 200, 3), (220, 40, 20), dtype=np.uint8)  # BGR -> blue
    dets = [
        {
            "label": "bottle",
            "confidence": 0.88,
            "box": {
                "x1": 0.25,
                "y1": 0.2,
                "x2": 0.75,
                "y2": 0.8,
                "pixel_x1": 50,
                "pixel_y1": 40,
                "pixel_x2": 150,
                "pixel_y2": 160,
            },
        }
    ]
    res_color = VisualUnderstandingService._generate_local_explanation(dets, "What color is this?", blue_img)
    assert "blue" in res_color["answer"].lower()
    assert "bottle" in res_color["answer"].lower()

    res_count = VisualUnderstandingService._generate_local_explanation(dets, "How many objects do you see?", blue_img)
    assert "1" in res_count["answer"]
    assert "bottle" in res_count["answer"].lower()


def test_detect_objects_rejects_empty_payload():
    res = client.post("/detect/objects", json={"image": "   ", "confidence_threshold": 0.35})
    assert res.status_code == 400


def test_detect_objects_rejects_corrupt_base64():
    for bad in ["not-valid-image-data", "data:image/jpeg;base64,!!!invalid!!!"]:
        res = client.post("/detect/objects", json={"image": bad, "confidence_threshold": 0.35})
        assert res.status_code == 400
        assert res.json()["detail"]["error"] == "invalid_image"

        vres = client.post("/vision/describe", json={"image": bad, "prompt": "What is this?"})
        assert vres.status_code == 400
        assert vres.json()["detail"]["error"] == "invalid_image"


def test_oversized_image_returns_http_413(monkeypatch):
    """Verify MAX_IMAGE_MB enforcement returns HTTP 413 on /detect/objects and /vision/describe."""
    from backend.app import main as main_mod

    monkeypatch.setattr(main_mod.settings, "max_image_mb", 1)
    # Base64 length > (1.4 * 1024 * 1024) decodes to > 1 MB
    oversized_b64 = "A" * (1600 * 1024)

    det_res = client.post("/detect/objects", json={"image": oversized_b64, "confidence_threshold": 0.35})
    assert det_res.status_code == 413

    vis_res = client.post("/vision/describe", json={"image": oversized_b64, "prompt": "What is this?"})
    assert vis_res.status_code == 413


def test_detect_for_understanding_center_crop_fallback(monkeypatch):
    """Verify center-focus 65% crop fallback runs when pass 1 finds only 'person' and remaps boxes."""
    from backend.app.vision.object_detection.detector import ObjectDetectionService

    detector = ObjectDetectionService.get_instance()
    calls = []

    def fake_detect_image(img, confidence_threshold: float = 0.35):
        calls.append({"shape": img.shape[:2], "conf": confidence_threshold})
        if len(calls) == 1:
            return [
                {
                    "label": "person",
                    "confidence": 0.91,
                    "box": {
                        "x1": 0.1,
                        "y1": 0.1,
                        "x2": 0.9,
                        "y2": 0.9,
                        "pixel_x1": 20,
                        "pixel_y1": 20,
                        "pixel_x2": 180,
                        "pixel_y2": 180,
                    },
                }
            ]
        return [
            {
                "label": "cell phone",
                "confidence": 0.72,
                "box": {
                    "x1": 0.2,
                    "y1": 0.2,
                    "x2": 0.8,
                    "y2": 0.8,
                    "pixel_x1": 26,
                    "pixel_y1": 26,
                    "pixel_x2": 104,
                    "pixel_y2": 104,
                },
            }
        ]

    monkeypatch.setattr(detector, "detect_image", fake_detect_image)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    dets = detector.detect_for_understanding(frame)

    assert len(calls) == 2
    assert calls[0]["conf"] == 0.24
    assert calls[1]["conf"] == 0.18
    assert calls[1]["shape"] == (130, 130)  # 65% center crop of 200x200
    labels = {d["label"] for d in dets}
    assert labels == {"person", "cell phone"}

    phone = next(d for d in dets if d["label"] == "cell phone")
    # Remapped x1: 35 + int(0.2 * 130) = 61 => 61 / 200 = 0.305
    assert abs(phone["box"]["x1"] - 0.305) < 0.01


def test_detector_empty_detections_vs_unavailable():
    """Ready model with no objects returns 200 count=0 (distinct from 503 unavailable)."""
    img_b64 = create_dummy_base64_image()
    res = client.post("/detect/objects", json={"image": img_b64, "confidence_threshold": 0.35})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["detections"] == []
    assert data["count"] == 0


def test_missing_detector_returns_503_and_unhealthy_status(monkeypatch):
    """Verify missing YOLO model reports explicit status in /health and HTTP 503 on inference."""
    from backend.app.vision.object_detection import detector as det_mod

    det_mod.ObjectDetectionService.reset_instance()
    monkeypatch.setattr(det_mod, "resolve_local_yolo_path", lambda _path: None)
    try:
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["object_model_ready"] is False
        assert hdata["object_model_status"] == "missing"
        assert hdata["object_model_error"]

        img_b64 = create_dummy_base64_image()
        obj_res = client.post("/detect/objects", json={"image": img_b64, "confidence_threshold": 0.35})
        assert obj_res.status_code == 503
        assert obj_res.json()["detail"]["error"] == "model_unavailable"
        assert obj_res.json()["detail"]["model_status"] == "missing"

        vis_res = client.post("/vision/describe", json={"image": img_b64, "prompt": "What is this?"})
        assert vis_res.status_code == 503
        assert vis_res.json()["detail"]["error"] == "model_unavailable"
    finally:
        det_mod.ObjectDetectionService.reset_instance()


def test_canonical_model_manifest_alignment():
    """Verify canonical manifest resolves pose_landmarker mismatch and WASM paths."""
    import json
    from pathlib import Path

    manifest_path = Path(__file__).resolve().parent.parent.parent / "models" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["models"]["pose_landmarker"]["filename"] == "pose_landmarker_full.task"
    assert manifest["models"]["yolov8n"]["filename"] == "yolov8n.pt"
    assert manifest["mediapipe_wasm"]["web_base_path"] == "/wasm"


def test_gemini_query_uses_header_not_url_query_param(monkeypatch):
    """Verify Gemini cloud call passes credentials via x-goog-api-key header instead of URL."""
    import asyncio
    from backend.app.vision.understanding import visual_ai as vai

    captured = {}

    class DummyResp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "A test mug."}]}}]}

    class DummyClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers or {}
            return DummyResp()

    monkeypatch.setattr(vai.settings, "vision_api_key", "test-secret-key")
    monkeypatch.setattr(vai.httpx, "AsyncClient", DummyClient)

    res = asyncio.run(vai.VisualUnderstandingService._query_gemini("AAAA", "What is this?"))
    assert res["status"] == "ok"
    assert "key=" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "test-secret-key"


def test_vision_ocr_unavailable_empty_poor_quality_and_caching(monkeypatch):
    """Verify /vision/ocr degrades gracefully, checks frame quality, and caches unchanged frames."""
    from backend.app.vision.understanding import ocr as ocr_mod

    # 1. Unavailable engine returns structured unavailable status without crashing
    img_b64 = create_dummy_base64_image(w=240, h=120, color=(10, 10, 10))  # very dark -> poor quality warning
    res_unavail = client.post("/vision/ocr", json={"image": img_b64, "language": "en-US"})
    assert res_unavail.status_code == 200
    u_data = res_unavail.json()
    assert u_data["status"] == "unavailable"
    assert u_data["available"] is False
    assert len(u_data["quality_warnings"]) > 0

    # 2. Unsupported language handled cleanly
    ocr_mod.LocalOCRService.reset_instance()
    svc = ocr_mod.LocalOCRService.get_instance()
    monkeypatch.setattr(
        svc,
        "_run_winrt",
        lambda _img, lang: {
            "engine": "windows_winrt_ocr",
            "unsupported_language": True,
            "supported_languages": ["en-US"],
            "error": f"Language '{lang}' is not installed.",
        },
    )
    bright_b64 = create_dummy_base64_image(w=320, h=160, color=(230, 230, 230))
    res_lang = client.post("/vision/ocr", json={"image": bright_b64, "language": "xx-YY"})
    assert res_lang.status_code == 200
    assert res_lang.json()["status"] == "unsupported_language"

    # 3. Successful OCR extraction + caching for identical frames
    call_count = 0

    def fake_ocr(_img, lang):
        nonlocal call_count
        call_count += 1
        return {
            "engine": "windows_winrt_ocr",
            "language": lang,
            "text": "SMART VISION",
            "lines": ["SMART VISION"],
            "blocks": [
                {
                    "text": "SMART",
                    "confidence": None,
                    "box": {
                        "x1": 0.1,
                        "y1": 0.2,
                        "x2": 0.4,
                        "y2": 0.4,
                        "pixel_x1": 32,
                        "pixel_y1": 32,
                        "pixel_x2": 128,
                        "pixel_y2": 64,
                    },
                }
            ],
        }

    monkeypatch.setattr(svc, "_run_winrt", fake_ocr)
    r1 = client.post("/vision/ocr", json={"image": bright_b64, "language": "en-US"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ok"
    assert d1["text"] == "SMART VISION"
    assert len(d1["blocks"]) == 1
    assert call_count == 1

    r2 = client.post("/vision/ocr", json={"image": bright_b64, "language": "en-US"})
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert call_count == 1


def test_vision_ocr_malformed_and_oversized_inputs(monkeypatch):
    """Verify /vision/ocr enforces 400 invalid_image and 413 payload limits."""
    from backend.app import main as main_mod

    bad = client.post("/vision/ocr", json={"image": "not-valid-base64", "language": "en-US"})
    assert bad.status_code == 400
    assert bad.json()["detail"]["error"] == "invalid_image"

    monkeypatch.setattr(main_mod.settings, "max_image_mb", 1)
    huge = client.post("/vision/ocr", json={"image": "A" * (1600 * 1024), "language": "en-US"})
    assert huge.status_code == 413


def test_contextual_scene_understanding_facts_spatial_and_local_privacy(monkeypatch):
    """Verify /vision/scene distinguishes facts from summary, computes spatial relations, and stays local."""
    from backend.app.vision.object_detection.detector import ObjectDetectionService
    from backend.app.vision.understanding import visual_ai as vai

    monkeypatch.setattr(
        vai.VisualUnderstandingService,
        "_query_gemini",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Gemini must never run when cloud vision is disabled!")),
    )

    detector = ObjectDetectionService.get_instance()
    monkeypatch.setattr(
        detector,
        "detect_for_understanding",
        lambda _img: [
            {
                "label": "bottle",
                "confidence": 0.9,
                "box": {"x1": 0.1, "y1": 0.3, "x2": 0.3, "y2": 0.85, "pixel_x1": 20, "pixel_y1": 60, "pixel_x2": 60, "pixel_y2": 170},
            },
            {
                "label": "laptop",
                "confidence": 0.87,
                "box": {"x1": 0.55, "y1": 0.25, "x2": 0.95, "y2": 0.8, "pixel_x1": 110, "pixel_y1": 50, "pixel_x2": 190, "pixel_y2": 160},
            },
        ],
    )

    img_b64 = create_dummy_base64_image(w=200, h=200, color=(140, 140, 140))
    res = client.post("/vision/scene", json={"image": img_b64, "include_ocr": True})
    assert res.status_code == 200
    data = res.json()
    assert data["mode"] == "local_inference"
    assert len(data["scene"]["facts"]["detected_objects"]) == 2
    assert any("to the left of" in rel.lower() for rel in data["scene"]["spatial_relationships"])
    assert "Bottle" in data["scene"]["inferred_summary"]
    assert "Laptop" in data["scene"]["inferred_summary"]
    assert data["scene"]["facts"]["ocr"]["status"] == "unavailable"

    # Unready detector triggers 503 on /vision/scene
    vai.VisualUnderstandingService.reset_cache()
    ObjectDetectionService.reset_instance()
    from backend.app.vision.object_detection import detector as det_mod

    monkeypatch.setattr(det_mod, "resolve_local_yolo_path", lambda _p: None)
    err_res = client.post("/vision/scene", json={"image": img_b64, "include_ocr": True})
    assert err_res.status_code == 503



import pytest


@pytest.mark.integration
def test_integration_real_yolo_load_and_detect():
    """Integration: load real local yolov8n.pt weight file and run inference contracts."""
    from backend.app.core.config import settings
    from backend.app.vision.object_detection.detector import (
        ObjectDetectionService,
        resolve_local_yolo_path,
    )

    if resolve_local_yolo_path(settings.yolo_model_path) is None:
        pytest.skip("Local yolov8n.pt weight not provisioned on disk.")

    ObjectDetectionService.reset_instance()
    svc = ObjectDetectionService.get_instance()
    assert svc.is_ready() is True
    assert svc.get_status_info()["status"] == "ready"

    img_b64 = create_dummy_base64_image()
    res = client.post("/detect/objects", json={"image": img_b64, "confidence_threshold": 0.25})
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    v_res = client.post("/vision/describe", json={"image": img_b64, "prompt": "What do you see?"})
    assert v_res.status_code == 200
    assert v_res.json()["status"] == "ok"


@pytest.mark.integration
def test_integration_real_winrt_ocr_synthetic_text():
    """Integration: verify built-in local OCR extracts synthetic high-contrast text on Windows."""
    import sys
    from PIL import ImageDraw, ImageFont

    if sys.platform != "win32":
        pytest.skip("Built-in WinRT OCR integration check runs on win32.")

    img = Image.new("RGB", (640, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=42)
    draw.text((40, 65), "SMART VISION", fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    res = client.post("/vision/ocr", json={"image": b64, "language": "en-US"})
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert data["engine"] in {"tesseract", "windows_winrt_ocr"}
    assert data["status"] == "ok"
    assert "SMART" in data["text"].upper()
    assert len(data["blocks"]) >= 1
    assert data["latency_ms"] >= 0
    print(f"\n[OCR Integration] engine={data['engine']} text={data['text']!r} latency_ms={data['latency_ms']}")




