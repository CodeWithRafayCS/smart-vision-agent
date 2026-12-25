"""
Optional Google Gemini text reasoning service for JARVIS 2.0.

Security & privacy invariants:
- Reads GEMINI_API_KEY strictly from backend environment settings (`backend/app/core/config.py`).
- Passes credentials strictly via the `x-goog-api-key` HTTP header (never in URLs/query strings).
- Never logs prompts, OCR/document contents, responses, or API keys.
- Text-only requests: never transmits camera frames or raw images.
- Visual/document context is attached ONLY when `allow_visual_context=True` (explicit user consent).
- Validates responses and never grants Gemini direct tool-execution capability.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Dict, Literal, Optional
import httpx

from backend.app.core.config import settings

GeminiStatus = Literal[
    "ok",
    "disabled",
    "missing_key",
    "invalid_key",
    "rate_limited",
    "model_not_found",
    "timeout",
    "network_error",
    "malformed_response",
    "api_error",
]

_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")

_SYSTEM_INSTRUCTION = (
    "You are JARVIS, a concise, helpful local-first assistant inside the Smart Vision Agent app. "
    "Answer the user's question clearly in 1-3 short sentences suitable for speech and chat. "
    "You have local live camera vision tools built into this app (object detection, segmentation, pose, OCR, scene analysis). "
    "However, this text-only reasoning call does not carry the raw camera frame unless verified context is provided below. "
    "Never ask the user to upload an image and never claim the app lacks camera access. "
    "If the user is asking about their live camera, tell them briefly to say 'what do you see', 'describe the scene', "
    "'read text', 'run segmentation', or 'show my pose' to inspect the live feed locally. "
    "Never output shell commands, scripts, or JSON tool-execution directives."
)


@dataclass(frozen=True)
class GeminiResult:
    status: GeminiStatus
    text: str = ""
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    model: str = ""
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok" and bool(self.text)


def _scrub_secret(message: str, secret: str) -> str:
    """Ensure API key material never leaks into returned error strings."""
    cleaned = message or ""
    if secret and len(secret) >= 6:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:240]


def _validate_model_name(model_name: str) -> Optional[str]:
    candidate = (model_name or "").strip()
    if candidate.startswith("models/"):
        candidate = candidate[len("models/") :]
    if _SAFE_MODEL_RE.match(candidate):
        return candidate
    return None


class GeminiReasoningService:
    """Small synchronous httpx client for optional Gemini text reasoning (called off event loop)."""

    def __init__(self) -> None:
        self._base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def get_public_status(self) -> Dict[str, Any]:
        """Return safe readiness metadata without ever exposing credentials."""
        valid_model = _validate_model_name(settings.gemini_model)
        configured = bool(settings.gemini_api_key.strip() and valid_model)
        return {
            "enabled": bool(settings.gemini_enabled),
            "configured": configured,
            "available": bool(settings.gemini_enabled and configured),
            "model": valid_model or "",
        }

    def is_available(self) -> bool:
        return bool(
            settings.gemini_enabled
            and settings.gemini_api_key.strip()
            and _validate_model_name(settings.gemini_model) is not None
        )

    def reason(
        self,
        prompt: str,
        context_summary: Optional[str] = None,
        allow_visual_context: bool = False,
    ) -> GeminiResult:
        """Send a bounded text-only reasoning request to Gemini using header-only authentication."""
        t0 = time.perf_counter()
        api_key = settings.gemini_api_key.strip()
        model = _validate_model_name(settings.gemini_model)

        if not settings.gemini_enabled:
            return GeminiResult(
                status="disabled",
                error_code="gemini_disabled",
                error_message="Gemini cloud reasoning is disabled in backend configuration.",
                model=model or "",
            )

        if not api_key:
            return GeminiResult(
                status="missing_key",
                error_code="missing_api_key",
                error_message="Gemini API key is not configured on the backend.",
                model=model or "",
            )

        if not model:
            return GeminiResult(
                status="malformed_response",
                error_code="invalid_model_name",
                error_message="Configured GEMINI_MODEL name is invalid.",
                model="",
            )

        max_in = max(100, min(int(settings.gemini_max_input_chars), 4000))
        safe_prompt = (prompt or "").strip()[:max_in]
        if not safe_prompt:
            return GeminiResult(
                status="malformed_response",
                error_code="empty_prompt",
                error_message="Prompt is empty.",
                model=model,
            )

        # Privacy gate: attach context ONLY when the user explicitly consented
        user_content = safe_prompt
        if allow_visual_context and context_summary and context_summary.strip():
            safe_ctx = context_summary.strip()[:600]
            user_content = f"Consented context summary:\n{safe_ctx}\n\nUser question:\n{safe_prompt}"

        url = f"{self._base_url}/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        max_out = max(32, min(int(settings.gemini_max_output_tokens), 1024))
        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": {
                "maxOutputTokens": max_out,
                "temperature": 0.35,
            },
        }
        timeout_s = max(1.0, min(float(settings.gemini_timeout_seconds), 20.0))

        try:
            with httpx.Client(timeout=timeout_s) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException:
            return GeminiResult(
                status="timeout",
                error_code="gemini_timeout",
                error_message="Gemini request timed out; fell back to local JARVIS.",
                model=model,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except httpx.RequestError:
            return GeminiResult(
                status="network_error",
                error_code="gemini_network_error",
                error_message="Could not reach Gemini API; fell back to local JARVIS.",
                model=model,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if response.status_code in (401, 403):
            return GeminiResult(
                status="invalid_key",
                error_code="gemini_invalid_key",
                error_message="Gemini rejected the backend API key; fell back to local JARVIS.",
                model=model,
                latency_ms=elapsed_ms,
            )
        if response.status_code == 429:
            return GeminiResult(
                status="rate_limited",
                error_code="gemini_rate_limited",
                error_message="Gemini rate limit reached; fell back to local JARVIS.",
                model=model,
                latency_ms=elapsed_ms,
            )
        if response.status_code == 404:
            return GeminiResult(
                status="model_not_found",
                error_code="gemini_model_not_found",
                error_message=f"Configured Gemini model '{model}' was not found; fell back to local JARVIS.",
                model=model,
                latency_ms=elapsed_ms,
            )
        if response.status_code != 200:
            return GeminiResult(
                status="api_error",
                error_code=f"gemini_http_{response.status_code}",
                error_message=f"Gemini returned HTTP {response.status_code}; fell back to local JARVIS.",
                model=model,
                latency_ms=elapsed_ms,
            )

        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Top-level JSON is not an object")
            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError("No candidates returned")
            first = candidates[0]
            content = first.get("content") if isinstance(first, dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            if not isinstance(parts, list) or not parts:
                raise ValueError("No content parts returned")
            text_pieces = [
                p.get("text", "").strip()
                for p in parts
                if isinstance(p, dict) and isinstance(p.get("text"), str) and p.get("text").strip()
            ]
            if not text_pieces:
                raise ValueError("Empty text response")
            reply = _scrub_secret(" ".join(text_pieces), api_key)[:1000]
            return GeminiResult(
                status="ok",
                text=reply,
                model=model,
                latency_ms=elapsed_ms,
            )
        except (ValueError, TypeError, KeyError):
            return GeminiResult(
                status="malformed_response",
                error_code="gemini_malformed_response",
                error_message="Gemini returned an unexpected response format; fell back to local JARVIS.",
                model=model,
                latency_ms=elapsed_ms,
            )


gemini_service = GeminiReasoningService()
