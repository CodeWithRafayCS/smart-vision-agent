"""Typed backend configuration loaded from environment variables or .env."""

from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with safe offline defaults for the MVP."""

    app_name: str = "Smart Vision Agent API"
    app_version: str = "0.1.0"

    # Cloud vision is strictly optional and disabled by default (Hard Rule)
    vision_api_key: str = ""
    vision_model: str = ""  # Optional override; defaults to gemini_model when empty
    allow_cloud_vision: bool = False

    # Optional Gemini cloud reasoning for JARVIS 2.0 (disabled by default; local-first)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_enabled: bool = False
    gemini_timeout_seconds: float = 12.0
    gemini_max_input_chars: int = 1200
    gemini_max_output_tokens: int = 256

    # Optional ElevenLabs realistic TTS voice (server-side only; falls back to local SAPI)
    elevenlabs_api_key: str = ""
    elevenlabs_enabled: bool = True
    elevenlabs_voice_id: str = "onwK4e9ZLuTAKqWW03F9"  # Daniel (British male, JARVIS-style)
    elevenlabs_model_id: str = "eleven_flash_v2_5"  # ~75ms low-latency speech-to-speech feel
    elevenlabs_timeout_seconds: float = 10.0

    # Local OCR configuration (offline-first, optional resources)
    enable_local_ocr: bool = True
    ocr_default_language: str = "en-US"
    ocr_worker_timeout_seconds: float = 8.0
    ocr_continuous_interval_ms: int = 2000

    # Local Windows SAPI TTS worker timeout (prevents hung stdout from blocking future requests)
    tts_worker_timeout_seconds: float = 10.0

    # Upload size limit in megabytes (used to enforce HTTP 413 in later phases)
    max_image_mb: int = 5

    # Explicit local YOLO model path (relative to project root or absolute)
    yolo_model_path: str = "yolov8n.pt"

    # JARVIS session isolation bounds
    jarvis_max_sessions: int = 128
    jarvis_session_ttl_seconds: int = 1800

    # Exact frontend origins allowed by CORS (no wildcard)
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Load from a .env file if present, ignoring unknown extra variables
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated origins into a clean list for FastAPI CORS."""
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]


settings = Settings()
