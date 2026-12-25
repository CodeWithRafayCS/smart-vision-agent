"""Phase 7 tests for persistent OCR worker, warmup, word-level confidence, timeout, and fallbacks."""

from __future__ import annotations

import base64
import io
import queue
import sys
import types
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from backend.app.main import app
from backend.app.vision.understanding import ocr as ocr_mod


def _make_text_png_b64(text: str = "HELLO WORLD") -> str:
    img = Image.new("RGB", (320, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_ocr_lifespan_warmup_resilience_and_shutdown(monkeypatch: pytest.MonkeyPatch):
    """Lifespan initializes & warms OCR off the event loop, exposes health metadata, and shuts down cleanly."""
    ocr_mod.LocalOCRService.reset_instance()
    svc = ocr_mod.LocalOCRService.get_instance()
    shutdown_calls = {"count": 0}
    orig_shutdown = svc.shutdown

    def spy_shutdown():
        shutdown_calls["count"] += 1
        orig_shutdown()

    monkeypatch.setattr(svc, "shutdown", spy_shutdown)
    monkeypatch.setattr(svc._winrt, "is_platform_supported", lambda: True)
    monkeypatch.setattr(svc._winrt, "available_languages", lambda: ["en-US"])
    monkeypatch.setattr(
        svc._winrt,
        "recognize_png_b64",
        lambda _b64, lang: {
            "ok": True,
            "language": lang,
            "text": "OK",
            "lines": [{"text": "OK", "words": [{"text": "OK", "x": 10, "y": 10, "w": 20, "h": 20}]}],
        },
    )

    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["ocr_ready"] is True
        assert data["ocr_warmed_up"] is True
        assert data["ocr_engine"] == "windows_winrt_ocr"
        assert data["ocr_confidence_supported"] is False
        assert isinstance(data["ocr_warmup_latency_ms"], float)
        assert data["ocr_continuous_interval_ms"] >= 800

    assert shutdown_calls["count"] == 1

    # Resilient when worker startup fails -> startup does NOT crash, status="failed"
    ocr_mod.LocalOCRService.reset_instance()
    broken = ocr_mod.LocalOCRService.get_instance()
    monkeypatch.setattr(broken._winrt, "is_platform_supported", lambda: True)
    monkeypatch.setattr(
        broken._winrt,
        "available_languages",
        lambda: (_ for _ in ()).throw(RuntimeError("WinRT init failure")),
    )
    info = broken.warmup()
    assert info["status"] == "failed"
    assert info["warmed_up"] is False
    assert "WinRT init failure" in (info["error"] or "")


def test_tesseract_word_confidence_parsing_and_winrt_fallback(monkeypatch: pytest.MonkeyPatch):
    """Tesseract parses numeric word confidences honestly; failures fall back to WinRT with null confidence."""
    ocr_mod.LocalOCRService.reset_instance()
    svc = ocr_mod.LocalOCRService.get_instance()
    svc._tesseract_cmd = r"C:\fake\tesseract.exe"

    fake_tess = types.ModuleType("pytesseract")
    fake_tess.Output = types.SimpleNamespace(DICT="dict")
    fake_tess.pytesseract = types.SimpleNamespace(tesseract_cmd="")

    def fake_image_to_data(_rgb, lang="eng", output_type="dict"):
        return {
            "text": ["", "SMART", "VISION", "LOW", "-"],
            "conf": [-1, 94, 86, -1, 100],
            "left": [0, 10, 80, 160, 210],
            "top": [0, 20, 20, 20, 50],
            "width": [0, 60, 70, 40, 10],
            "height": [0, 25, 25, 25, 10],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [1, 1, 1, 1, 2],
        }

    fake_tess.image_to_data = fake_image_to_data
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tess)

    img = np.full((120, 320, 3), 255, dtype=np.uint8)
    res = svc.extract_text_bgr(img, "en-US")
    assert res["status"] == "ok"
    assert res["engine"] == "tesseract"
    assert res["confidence_supported"] is True
    assert res["text"] == "SMART VISION LOW\n-"
    assert res["blocks"][0]["confidence"] == 0.94
    assert res["blocks"][1]["confidence"] == 0.86
    assert res["blocks"][2]["confidence"] is None  # negative -1 must stay None, never fabricated
    assert res["average_confidence"] == pytest.approx((0.94 + 0.86 + 1.0) / 3, abs=0.01)

    # If Tesseract errors at runtime -> falls back cleanly to WinRT with confidence=None
    def failing_tess(_rgb, lang="eng", output_type="dict"):
        raise RuntimeError("missing traineddata")

    fake_tess.image_to_data = failing_tess
    monkeypatch.setattr(svc._winrt, "is_platform_supported", lambda: True)
    monkeypatch.setattr(
        svc._winrt,
        "recognize_png_b64",
        lambda _b64, lang: {
            "ok": True,
            "language": lang,
            "text": "FALLBACK TEXT",
            "lines": [
                {
                    "text": "FALLBACK TEXT",
                    "words": [{"text": "FALLBACK", "x": 10, "y": 10, "w": 60, "h": 20}],
                }
            ],
        },
    )
    img2 = np.full((120, 320, 3), 240, dtype=np.uint8)
    fb_res = svc.extract_text_bgr(img2, "en-US")
    assert fb_res["status"] == "ok"
    assert fb_res["engine"] == "windows_winrt_ocr"
    assert fb_res["confidence_supported"] is False
    assert fb_res["average_confidence"] is None
    assert fb_res["blocks"][0]["confidence"] is None


def test_ocr_worker_timeout_empty_frame_and_malformed_input(monkeypatch: pytest.MonkeyPatch):
    """Worker kills stalled subprocesses on timeout and handles empty frames and malformed base64 safely."""
    worker = ocr_mod._WinRTOCRWorker(timeout_seconds=0.05)
    monkeypatch.setattr(worker, "is_platform_supported", lambda: True)

    class StalledProc:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("")
            self.killed = False

        def poll(self):
            return None

        def wait(self, timeout=None):
            raise TimeoutError("still hung")

        def kill(self):
            self.killed = True

    stalled = StalledProc()
    worker._proc = stalled  # type: ignore[assignment]
    worker._stdout_q = queue.Queue()  # empty queue forces timeout

    res = worker.recognize_png_b64("AAAA", "en-US")
    assert res["ok"] is False
    assert res.get("timeout") is True
    assert res["error"] == "ocr_timeout"
    assert stalled.killed is True
    assert worker._proc is None

    # Service surfaces status="timeout" cleanly
    ocr_mod.LocalOCRService.reset_instance()
    svc = ocr_mod.LocalOCRService.get_instance()
    svc._winrt = worker
    monkeypatch.setattr(worker, "recognize_png_b64", lambda _b, _l: {"ok": False, "timeout": True, "error": "ocr_timeout"})
    t_res = svc.extract_text_bgr(np.full((80, 160, 3), 220, dtype=np.uint8), "en-US")
    assert t_res["status"] == "timeout"
    assert t_res["available"] is False

    # Empty numpy frame -> structured error
    empty_res = svc.extract_text_bgr(np.zeros((0, 0, 3), dtype=np.uint8), "en-US")
    assert empty_res["status"] == "error"

    # Malformed base64 via endpoint -> HTTP 400
    client = TestClient(app)
    bad = client.post("/vision/ocr", json={"image": "invalid!!!payload", "language": "en-US"})
    assert bad.status_code == 400


@pytest.mark.integration
def test_integration_ocr_cold_warmup_vs_warm_call_latency():
    """Integration: measure WinRT worker warmup vs subsequent live OCR extract latencies on Windows."""
    if sys.platform != "win32":
        pytest.skip("Built-in WinRT OCR latency benchmark runs on win32.")

    ocr_mod.LocalOCRService.reset_instance()
    svc = ocr_mod.LocalOCRService.get_instance()
    warm_info = svc.warmup("en-US")
    assert warm_info["available"] is True
    assert warm_info["warmed_up"] is True

    img = Image.new("RGB", (640, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=42)
    draw.text((40, 65), "BENCHMARK PASS", fill=(0, 0, 0), font=font)
    bgr1 = np.array(img)[:, :, ::-1].copy()
    bgr2 = bgr1.copy()
    bgr2[0, 0] = [254, 254, 254]  # avoid exact-frame cache hit so warm OCR executes

    r1 = svc.extract_text_bgr(bgr1, "en-US")
    r2 = svc.extract_text_bgr(bgr2, "en-US")
    assert r1["status"] == "ok"
    assert r2["status"] == "ok"
    assert r1["confidence_supported"] is False
    assert all(b["confidence"] is None for b in r1["blocks"])

    print(
        f"\n[OCR Benchmark] warmup_ms={warm_info['warmup_latency_ms']} "
        f"warm_call1_ms={r1['latency_ms']} warm_call2_ms={r2['latency_ms']}"
    )
    svc.shutdown()
