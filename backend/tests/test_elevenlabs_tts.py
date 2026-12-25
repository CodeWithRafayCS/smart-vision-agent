"""Mocked unit tests for ElevenLabs realistic TTS service and /agent/tts fallback contract."""

from __future__ import annotations

import base64
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.voice import elevenlabs_tts as el_mod

client = TestClient(app)


def test_elevenlabs_public_status_never_exposes_key(monkeypatch) -> None:
    monkeypatch.setattr(settings, "elevenlabs_api_key", "sk_test_secret_123456")
    monkeypatch.setattr(settings, "elevenlabs_enabled", True)
    monkeypatch.setattr(settings, "elevenlabs_voice_id", "onwK4e9ZLuTAKqWW03F9")

    svc = el_mod.ElevenLabsTTSService()
    status = svc.get_public_status()
    assert status["available"] is True
    assert status["voice_name"] == "Daniel (British Male)"
    assert "sk_test_secret" not in str(status)


def test_elevenlabs_uses_header_not_query_param(monkeypatch) -> None:
    captured: dict = {}

    class DummyResp:
        status_code = 200
        content = b"ID3-fake-mp3-bytes"

    class DummyClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def post(self, url, headers=None, params=None, json=None):
            captured["url"] = url
            captured["headers"] = headers or {}
            captured["params"] = params or {}
            captured["json"] = json or {}
            return DummyResp()

    monkeypatch.setattr(settings, "elevenlabs_api_key", "sk_test_secret_header_only")
    monkeypatch.setattr(settings, "elevenlabs_enabled", True)
    monkeypatch.setattr(settings, "elevenlabs_voice_id", "onwK4e9ZLuTAKqWW03F9")
    monkeypatch.setattr(el_mod.httpx, "Client", DummyClient)

    svc = el_mod.ElevenLabsTTSService()
    audio_b64, mime = svc.synthesize_mp3_base64("At your service, sir.", rate=1.0)
    assert mime == "audio/mpeg"
    assert base64.b64decode(audio_b64) == b"ID3-fake-mp3-bytes"
    assert captured["headers"].get("xi-api-key") == "sk_test_secret_header_only"
    assert "sk_test_secret" not in captured["url"]
    assert captured["params"]["output_format"] == "mp3_22050_32"
    assert captured["params"]["optimize_streaming_latency"] == "4"


def test_agent_tts_falls_back_cleanly_when_elevenlabs_unavailable(monkeypatch) -> None:
    svc = el_mod.ElevenLabsTTSService()
    monkeypatch.setattr(svc, "is_available", lambda: False)
    monkeypatch.setattr(el_mod.ElevenLabsTTSService, "get_instance", classmethod(lambda cls: svc))

    res = client.post("/agent/tts", json={"text": "Hello", "rate": 1.0})
    assert res.status_code == 200
    body = res.json()
    assert body["engine"] in {"local_sapi", "unavailable"}
