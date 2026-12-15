"""FastAPI application entry point for Smart Vision AI."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.app.agent.jarvis import jarvis_instance
from backend.app.core.config import settings
from backend.app.vision.gestures.rules import (
    GESTURE_ACTIONS,
    classify_geometric_gesture,
)
from backend.app.vision.object_detection.detector import ObjectDetectionService
from backend.app.vision.understanding.visual_ai import VisualUnderstandingService
from backend.app.voice.tts import LocalTTSService

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Local-first computer vision, AR, and push-to-talk voice assistant backend. "
        "Frames are processed in memory and never stored by default."
    ),
)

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
    detector = ObjectDetectionService.get_instance()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "object_model_ready": detector.is_ready(),
        "allow_cloud_vision": settings.allow_cloud_vision,
    }


@app.get("/camera/status", tags=["camera"])
async def camera_status() -> dict:
    """Return backend camera guidelines and recommended capture configuration."""
    return {
        "status": "ok",
        "recommended_width": 640,
        "recommended_height": 480,
        "ideal_width": 1920,
        "ideal_height": 1080,
        "mirror": True,
        "frames_stored": False,
    }


# --- Hand Gesture Request Models ---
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


# --- Object Detection Endpoints ---
class ObjectDetectionRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    confidence_threshold: float = Field(default=0.35, ge=0.1, le=0.9)


def _validate_base64_image_size(image_b64: str) -> None:
    """Enforce MAX_IMAGE_MB upload limit and non-empty image payload."""
    if not image_b64 or not image_b64.strip():
        raise HTTPException(status_code=400, detail="Empty image payload.")
    raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
    estimated_bytes = (len(raw) * 3) // 4
    max_bytes = settings.max_image_mb * 1024 * 1024
    if estimated_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {settings.max_image_mb} MB limit.",
        )


@app.post("/detect/objects", tags=["vision"])
async def detect_objects(req: ObjectDetectionRequest) -> dict:
    """Run real-time multi-class YOLO object detection on a camera frame."""
    _validate_base64_image_size(req.image)
    t0 = time.perf_counter()
    detector = ObjectDetectionService.get_instance()
    detections = detector.detect_base64(req.image, req.confidence_threshold)
    latency = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "detections": detections,
        "count": len(detections),
        "latency_ms": round(latency, 2),
    }


# --- Visual Understanding & OCR Endpoints ---
class VisualDescribeRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    prompt: Optional[str] = Field(
        default="Identify what object is in front of the camera and describe what it is used for."
    )


@app.post("/vision/describe", tags=["vision"])
async def describe_visual(req: VisualDescribeRequest) -> dict:
    """Analyze a frame with object recognition, visual attributes, and AI explanation."""
    _validate_base64_image_size(req.image)
    t0 = time.perf_counter()
    res = await VisualUnderstandingService.analyze_frame(req.image, req.prompt or "")
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


# --- Jarvis AI Agent Command Endpoint ---
class AgentCommandRequest(BaseModel):
    text: str = Field(description="Natural language command or question")
    current_filter: Optional[str] = "none"
    current_scale: Optional[float] = 1.0
    current_mode: Optional[str] = "filters"
    current_style: Optional[str] = "classic_black"


@app.post("/agent/command", tags=["agent"])
async def agent_command(req: AgentCommandRequest) -> dict:
    """Parse natural language command and route to Jarvis action executor."""
    t0 = time.perf_counter()
    resp = jarvis_instance.process_command(
        text=req.text,
        current_filter=req.current_filter or "none",
        current_scale=req.current_scale or 1.0,
        current_mode=req.current_mode or "filters",
        current_style=req.current_style or "classic_black",
    )
    latency = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "speech": resp.speech,
        "action": resp.action.model_dump() if resp.action else None,
        "action_executed": resp.action_executed,
        "latency_ms": round(latency, 2),
    }


class TTSRequest(BaseModel):
    text: str = Field(description="Text to synthesize into WAV audio")
    rate: float = Field(default=1.0, ge=0.5, le=2.0)


@app.post("/agent/tts", tags=["agent"])
async def agent_tts(req: TTSRequest) -> dict:
    """Synthesize Jarvis speech locally into base64 WAV audio."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text for TTS.")
    t0 = time.perf_counter()
    audio_b64 = LocalTTSService.get_instance().synthesize_wav_base64(req.text, rate=req.rate)
    latency = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "ok" if audio_b64 else "unavailable",
        "audio_base64": audio_b64,
        "mime_type": "audio/wav",
        "latency_ms": round(latency, 2),
    }
