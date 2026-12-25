"""Mocked unit & API tests for Phase 16.1 Gemini-powered hybrid JARVIS."""

from __future__ import annotations

from typing import Any, Dict
from fastapi.testclient import TestClient
import httpx
import pytest

from backend.app.agent.gemini_service import GeminiReasoningService
from backend.app.agent.jarvis import JarvisSessionManager
from backend.app.core.config import settings
from backend.app.main import app
from backend.app.vision.object_detection.memory import visual_memory_manager


DUMMY_KEY = "FAKE_TEST_GEMINI_KEY_DO_NOT_USE_987654"


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _ok_gemini_payload(text: str = "Here is a concise Gemini answer.") -> Dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": text}],
                }
            }
        ]
    }


def test_gemini_disabled_and_missing_key_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = GeminiReasoningService()

    monkeypatch.setattr(settings, "gemini_enabled", False)
    monkeypatch.setattr(settings, "gemini_api_key", DUMMY_KEY)
    r_dis = svc.reason("Explain relativity simply")
    assert r_dis.status == "disabled"
    assert r_dis.ok is False

    monkeypatch.setattr(settings, "gemini_enabled", True)
    monkeypatch.setattr(settings, "gemini_api_key", "")
    r_missing = svc.reason("Explain relativity simply")
    assert r_missing.status == "missing_key"
    assert r_missing.ok is False


def test_gemini_uses_header_auth_never_url_and_enforces_privacy_consent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_enabled", True)
    monkeypatch.setattr(settings, "gemini_api_key", DUMMY_KEY)
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.8-flash")

    captured: list[dict[str, Any]] = []

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResponse:
            captured.append({"url": url, "headers": headers, "json": json})
            return _FakeResponse(200, _ok_gemini_payload("Short cloud answer."))

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    svc = GeminiReasoningService()

    # Without consent -> visual/document context MUST NOT be sent
    res_no_consent = svc.reason(
        "What should I remember?",
        context_summary="SECRET_OCR_RECEIPT_TOTAL_99",
        allow_visual_context=False,
    )
    assert res_no_consent.ok is True
    assert DUMMY_KEY not in captured[0]["url"]
    assert captured[0]["headers"]["x-goog-api-key"] == DUMMY_KEY
    sent_text_no_consent = captured[0]["json"]["contents"][0]["parts"][0]["text"]
    assert "SECRET_OCR_RECEIPT_TOTAL_99" not in sent_text_no_consent

    # With explicit consent -> minimal summary IS included
    res_consent = svc.reason(
        "Summarize context",
        context_summary="Currently tracked objects: cup",
        allow_visual_context=True,
    )
    assert res_consent.ok is True
    sent_text_consent = captured[1]["json"]["contents"][0]["parts"][0]["text"]
    assert "Currently tracked objects: cup" in sent_text_consent


@pytest.mark.parametrize(
    ("outcome", "expected_status"),
    [
        (_FakeResponse(401, {}), "invalid_key"),
        (_FakeResponse(403, {}), "invalid_key"),
        (_FakeResponse(429, {}), "rate_limited"),
        (_FakeResponse(404, {}), "model_not_found"),
        (_FakeResponse(500, {}), "api_error"),
        (_FakeResponse(200, {"candidates": []}), "malformed_response"),
        (_FakeResponse(200, ValueError("bad json")), "malformed_response"),
        (httpx.ReadTimeout("timed out"), "timeout"),
        (httpx.ConnectError("offline"), "network_error"),
    ],
)
def test_gemini_error_handling_and_secret_scrubbing(
    monkeypatch: pytest.MonkeyPatch,
    outcome: Any,
    expected_status: str,
) -> None:
    monkeypatch.setattr(settings, "gemini_enabled", True)
    monkeypatch.setattr(settings, "gemini_api_key", DUMMY_KEY)
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.8-flash")

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, *args: Any, **kwargs: Any) -> _FakeResponse:
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    svc = GeminiReasoningService()
    res = svc.reason("Why is the sky blue?")
    assert res.status == expected_status
    assert DUMMY_KEY not in (res.error_message or "")
    assert DUMMY_KEY not in res.text


def test_hybrid_routing_local_only_simple_commands_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_enabled", True)
    monkeypatch.setattr(settings, "gemini_api_key", DUMMY_KEY)
    monkeypatch.setattr(settings, "gemini_model", "gemini-3.8-flash")

    calls = 0

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, *args: Any, **kwargs: Any) -> _FakeResponse:
            nonlocal calls
            calls += 1
            return _FakeResponse(200, _ok_gemini_payload("Cloud explanation of gravity."))

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    sid = "p16-1-hybrid"
    visual_memory_manager.clear_session(sid)
    mgr = JarvisSessionManager()

    # 1. Local-only mode never hits Gemini
    r_local = mgr.process_command(sid, "Explain gravity briefly", reasoning_mode="local")
    assert calls == 0
    assert r_local.context.get("engine") == "local"

    # 2. Simple deterministic filter command stays local even in auto/gemini mode
    r_cmd = mgr.process_command(sid, "Put on cowboy hat", reasoning_mode="gemini")
    assert calls == 0
    assert r_cmd.action is not None and r_cmd.action.tool == "set_filter"

    # 3. Open-ended question in auto mode routes to Gemini with NO direct tool execution
    r_cloud = mgr.process_command(sid, "Explain gravity briefly", reasoning_mode="auto")
    assert calls == 1
    assert r_cloud.context.get("engine") == "gemini"
    assert r_cloud.action is None
    assert r_cloud.action_executed is False
    assert "Cloud explanation" in r_cloud.speech

    # 4. API endpoints never expose the real/dummy API key
    client = TestClient(app)
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert DUMMY_KEY not in health_res.text
    health_body = health_res.json()
    assert health_body["gemini_enabled"] is True
    assert health_body["gemini_configured"] is True

    cmd_res = client.post(
        "/agent/command",
        json={
            "text": "Explain gravity briefly",
            "session_id": sid,
            "reasoning_mode": "auto",
            "cloud_consent": False,
        },
    )
    assert cmd_res.status_code == 200
    assert DUMMY_KEY not in cmd_res.text
