"""FastAPI application entry point for Smart Vision Agent (Phase 1)."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings

# Appendix A.1: One application object named 'Smart Vision Agent API' with a version number
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Local-first computer vision, AR, and push-to-talk voice assistant backend. "
        "Frames are processed in memory and never stored by default."
    ),
)

# Appendix A.1 & Section 12: Allow only exact frontend origin, no credentials, GET/POST only
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"])
async def health_check() -> dict:
    """Return service status and model readiness flags for the frontend top bar."""
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "object_model_ready": False,  # Becomes True in Phase 6 when YOLO11n loads
        "allow_cloud_vision": settings.allow_cloud_vision,
    }


@app.get("/camera/status", tags=["camera"])
async def camera_status() -> dict:
    """Return backend camera guidelines and recommended capture configuration."""
    return {
        "status": "ok",
        "recommended_width": 640,
        "recommended_height": 480,
        "ideal_width": 1280,
        "ideal_height": 720,
        "mirror": True,
        "frames_stored": False,
    }

