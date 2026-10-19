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


from typing import Any, Dict, List, Optional
import time
from pydantic import BaseModel, Field
from backend.app.vision.gestures.rules import (
    GESTURE_ACTIONS,
    classify_geometric_gesture,
    evaluate_custom_ok,
)



class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: Optional[float] = 0.0


class LandmarkGestureRequest(BaseModel):
    landmarks: List[LandmarkPoint]
    ok_threshold: float = Field(default=0.12, ge=0.05, le=0.30)


@app.post("/detect/gesture", tags=["vision"])
async def detect_gesture(req: LandmarkGestureRequest) -> dict:
    """Classify 21 hand landmarks and return gesture, confidence, and triggered action."""
    t0 = time.perf_counter()
    pts = [[pt.x, pt.y] for pt in req.landmarks]
    gesture, conf = classify_geometric_gesture(pts, ok_threshold=req.ok_threshold)
    action = GESTURE_ACTIONS.get(gesture, "None")
    latency = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "gesture": gesture,
        "confidence": round(conf, 2),
        "action": action,
        "latency_ms": round(latency, 2),
    }


