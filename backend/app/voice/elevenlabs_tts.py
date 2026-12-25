"""
ElevenLabs Realistic Text-to-Speech (TTS) Service for JARVIS.
Uses the official ElevenLabs REST API via `httpx` (already a project dependency,
avoiding Windows MAX_PATH issues with deep SDK package paths).

Security invariants:
- Reads ELEVENLABS_API_KEY strictly from backend settings loaded from `.env`.
- Passes credentials strictly in the `xi-api-key` HTTP header (never URLs/logs/responses).
- Falls back cleanly to LocalTTSService (Windows SAPI) if disabled, unconfigured, or unreachable.
"""

from __future__ import annotations

import base64
import re
import threading
from typing import Any, Dict, Optional, Tuple
import httpx

from backend.app.core.config import settings

_SAFE_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9]{10,40}$")
_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{3,60}$")

# Refined, calm British male delivery tuned for JARVIS-style speech
DEFAULT_VOICE_SETTINGS: Dict[str, Any] = {
    "stability": 0.62,
    "similarity_boost": 0.80,
    "style": 0.15,
    "use_speaker_boost": True,
}


class ElevenLabsTTSService:
    _instance: Optional[ElevenLabsTTSService] = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._base_url = "https://api.elevenlabs.io/v1/text-to-speech"
        self._client: Optional[httpx.Client] = None
        self._client_lock = threading.Lock()

    def _get_client(self) -> httpx.Client:
        """Reuse a persistent HTTP keep-alive client to avoid TLS handshake overhead per utterance."""
        if self._client is None or self._client.is_closed:
            with self._client_lock:
                if self._client is None or self._client.is_closed:
                    self._client = httpx.Client(
                        timeout=settings.elevenlabs_timeout_seconds,
                        limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
                    )
        return self._client

    def close(self) -> None:
        with self._client_lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    @classmethod
    def get_instance(cls) -> ElevenLabsTTSService:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = ElevenLabsTTSService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._init_lock:
            cls._instance = None

    def is_available(self) -> bool:
        voice_id = (settings.elevenlabs_voice_id or "").strip()
        model_id = (settings.elevenlabs_model_id or "").strip()
        return bool(
            settings.elevenlabs_enabled
            and settings.elevenlabs_api_key.strip()
            and _SAFE_VOICE_ID_RE.match(voice_id)
            and _SAFE_MODEL_ID_RE.match(model_id)
        )

    def get_public_status(self) -> Dict[str, Any]:
        """Return safe readiness metadata without ever exposing the API key."""
        configured = bool(settings.elevenlabs_api_key.strip())
        return {
            "enabled": bool(settings.elevenlabs_enabled),
            "configured": configured,
            "available": self.is_available(),
            "voice_id": settings.elevenlabs_voice_id if configured else "",
            "voice_name": "Daniel (British Male)" if settings.elevenlabs_voice_id == "onwK4e9ZLuTAKqWW03F9" else settings.elevenlabs_voice_id,
            "model_id": settings.elevenlabs_model_id,
        }

    def synthesize_mp3_base64(self, text: str, rate: float = 1.0) -> Tuple[str, str]:
        """
        Synthesize speech with ElevenLabs into (base64_audio, mime_type).
        Returns ("", "") if disabled, missing key, or request fails so caller falls back to local SAPI.
        """
        clean = " ".join((text or "").replace("\r", " ").replace("\n", " ").split()).strip()
        if not clean or not self.is_available():
            return "", ""

        voice_id = settings.elevenlabs_voice_id.strip()
        model_id = settings.elevenlabs_model_id.strip()
        api_key = settings.elevenlabs_api_key.strip()
        speed = max(0.7, min(1.2, float(rate)))

        url = f"{self._base_url}/{voice_id}"
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload: Dict[str, Any] = {
            "text": clean[:420],
            "model_id": model_id,
            "voice_settings": {
                **DEFAULT_VOICE_SETTINGS,
                "speed": round(speed, 2),
            },
        }
        # Smaller low-latency MP3 + streaming optimization cuts response time noticeably
        params = {
            "output_format": "mp3_22050_32",
            "optimize_streaming_latency": "4",
        }

        try:
            client = self._get_client()
            resp = client.post(url, headers=headers, params=params, json=payload)
            if resp.status_code != 200 or not resp.content:
                return "", ""
            return base64.b64encode(resp.content).decode("ascii"), "audio/mpeg"
        except Exception:
            return "", ""
