"""Typed backend configuration loaded from environment variables or .env."""

from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with safe offline defaults for the MVP."""

    app_name: str = "Smart Vision Agent API"
    app_version: str = "0.1.0"

    # Cloud vision is strictly optional and disabled by default (Hard Rule)
    vision_api_key: str = ""
    allow_cloud_vision: bool = False

    # Upload size limit in megabytes (used to enforce HTTP 413 in later phases)
    max_image_mb: int = 5

    # Exact frontend origin allowed by CORS (no wildcard)
    allowed_origins: str = "http://localhost:5173"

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
