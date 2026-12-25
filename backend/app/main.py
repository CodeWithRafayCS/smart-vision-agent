"""FastAPI application entry point for Smart Vision AI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import time
from typing import AsyncIterator, List, Literal, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.app.agent.gemini_service import gemini_service
from backend.app.agent.jarvis import jarvis_session_manager
from backend.app.core.config import settings
from backend.app.vision.gestures.rules import (
    DEFAULT_UI_ACTION_MAPPINGS,
    GESTURE_ACTIONS,
    SAFE_UI_ACTIONS,
    classify_geometric_gesture,
    is_safe_ui_action,
    normalize_handedness,
)
from backend.app.vision.arjs_hub import arjs_status
from backend.app.vision.control_center import control_center_status
from backend.app.vision.mediapipe_hub import MediaPipeVisionService, get_mediapipe_version
from backend.app.vision.motionsense import get_motionsense_status
from backend.app.vision.object_detection.detector import (
    ModelUnavailableError,
    ObjectDetectionService,
)
from backend.app.vision.object_detection.memory import visual_memory_manager
from backend.app.vision.ultralytics_hub import UltralyticsMultiTaskService
from backend.app.vision.ultralytics_hub.registry import get_ultralytics_version
from backend.app.vision.understanding.document_intelligence import analyze_document
from backend.app.vision.understanding.object_intelligence import build_object_inventory
from backend.app.vision.understanding.ocr import LocalOCRService
from backend.app.vision.understanding.visual_ai import VisualUnderstandingService
from backend.app.voice.elevenlabs_tts import ElevenLabsTTSService
from backend.app.voice.tts import LocalTTSService


def _shutdown_ocr_safe() -> None:
    try:
        LocalOCRService.get_instance().shutdown()
    except Exception as exc:
        print(f"[Shutdown] OCR cleanup warning: {exc}")


def _shutdown_tts_safe() -> None:
    try:
        LocalTTSService.get_instance().shutdown()
    except Exception as exc:
        print(f"[Shutdown] TTS cleanup warning: {exc}")


def _shutdown_mediapipe_safe() -> None:
    try:
        MediaPipeVisionService.get_instance().close()
    except Exception as exc:
        print(f"[Shutdown] MediaPipe cleanup warning: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize and warm up detector & persistent OCR worker off the event loop; clean up on shutdown."""
    await asyncio.gather(
        asyncio.to_thread(ObjectDetectionService.get_instance),
        asyncio.to_thread(lambda: LocalOCRService.get_instance().warmup()),
    )
    try:
        yield
    finally:
        await asyncio.gather(
            asyncio.to_thread(_shutdown_ocr_safe),
            asyncio.to_thread(_shutdown_tts_safe),
            asyncio.to_thread(_shutdown_mediapipe_safe),
        )


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Local-first computer vision, AR, and push-to-talk voice assistant backend. "
        "Frames are processed in memory and never stored by default."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"])
def health_check() -> dict:
    """Return service status and explicit detector + OCR readiness flags for the frontend top bar."""
    detector = ObjectDetectionService.get_instance()
    detector_info = detector.get_status_info()
    ocr_info = LocalOCRService.get_instance().get_status_info()
    gemini_info = gemini_service.get_public_status()
    el_info = ElevenLabsTTSService.get_instance().get_public_status()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "object_model_ready": detector_info["ready"],
        "object_model_status": detector_info["status"],
        "object_model_name": detector_info["model_name"],
        "object_model_error": detector_info["error"],
        "ocr_ready": ocr_info["available"],
        "ocr_status": ocr_info["status"],
        "ocr_engine": ocr_info["engine"],
        "ocr_warmed_up": ocr_info.get("warmed_up", False),
        "ocr_warmup_latency_ms": ocr_info.get("warmup_latency_ms"),
        "ocr_confidence_supported": ocr_info.get("confidence_supported", False),
        "ocr_init_error": ocr_info.get("error"),
        "ocr_continuous_interval_ms": settings.ocr_continuous_interval_ms,
        "allow_cloud_vision": settings.allow_cloud_vision,
        "gemini_enabled": gemini_info["enabled"],
        "gemini_configured": gemini_info["configured"],
        "gemini_available": gemini_info["available"],
        "gemini_model": gemini_info["model"],
        "elevenlabs_available": el_info["available"],
        "elevenlabs_voice_name": el_info["voice_name"],
        "elevenlabs_model_id": el_info["model_id"],
        "ultralytics_version": get_ultralytics_version(),
        "mediapipe_version": get_mediapipe_version(),
        "active_sessions": jarvis_session_manager.session_count(),
    }


@app.get("/camera/status", tags=["camera"])
def camera_status() -> dict:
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
    handedness: Optional[str] = Field(default=None, description="Optional hand label ('Left' or 'Right')")
    min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)


@app.post("/detect/gesture", tags=["vision"])
def detect_gesture(req: LandmarkGestureRequest) -> dict:
    """Classify 21 hand landmarks and return gesture, confidence, and allowlisted action metadata."""
    t0 = time.perf_counter()
    pts = [[pt.x, pt.y] for pt in req.landmarks]
    gesture, conf = classify_geometric_gesture(pts, ok_threshold=req.ok_threshold)
    handedness = normalize_handedness(req.handedness)
    action = GESTURE_ACTIONS.get(gesture, "None")
    candidate_ui_action = DEFAULT_UI_ACTION_MAPPINGS.get(gesture, "none")
    allowlisted_ui_action = (
        candidate_ui_action
        if (conf >= req.min_confidence and is_safe_ui_action(candidate_ui_action))
        else "none"
    )
    ignored_reason: Optional[str] = None
    if gesture == "None":
        ignored_reason = "no_gesture"
    elif conf < req.min_confidence:
        ignored_reason = "low_confidence"
    elif allowlisted_ui_action == "none":
        ignored_reason = "unmapped"
    latency = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "gesture": gesture,
        "confidence": round(conf, 2),
        "handedness": handedness,
        "action": action,
        "ui_action": allowlisted_ui_action,
        "allowlisted": allowlisted_ui_action in SAFE_UI_ACTIONS,
        "ignored_reason": ignored_reason,
        "latency_ms": round(latency, 2),
    }


# --- Object Detection Endpoints ---
class ObjectDetectionRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    confidence_threshold: float = Field(default=0.35, ge=0.1, le=0.9)
    session_id: Optional[str] = Field(
        default=None,
        description="Optional client session identifier for session-scoped temporal tracking",
    )
    track: bool = Field(
        default=True,
        description="Enable session-scoped multi-object tracking and scene event analysis",
    )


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
def detect_objects(req: ObjectDetectionRequest) -> dict:
    """Run real-time multi-class YOLO object detection and optional temporal tracking."""
    _validate_base64_image_size(req.image)
    t0 = time.perf_counter()
    detector = ObjectDetectionService.get_instance()
    try:
        detections = detector.detect_base64(req.image, req.confidence_threshold)
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "model_status": exc.status,
                "message": exc.detail,
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_image",
                "message": str(exc),
            },
        ) from exc

    tracking_payload: dict = {}
    out_detections = detections
    if req.track:
        tracking_payload = visual_memory_manager.update_session(req.session_id, detections)
        out_detections = tracking_payload["detections"]

    latency = (time.perf_counter() - t0) * 1000.0

    response: dict = {
        "status": "ok",
        "detections": out_detections,
        "count": len(out_detections),
        "inventory": build_object_inventory(out_detections),
        "latency_ms": round(latency, 2),
    }
    if req.track:
        response.update(
            {
                "session_id": tracking_payload["session_id"],
                "tracks": tracking_payload["tracks"],
                "occluded_count": tracking_payload["occluded_count"],
                "events": tracking_payload["events"],
                "camera_motion_detected": tracking_payload["camera_motion_detected"],
            }
        )
    return response


@app.get("/vision/memory", tags=["vision"])
def get_visual_memory(session_id: Optional[str] = None) -> dict:
    """Return session-scoped tracked objects, recent observations, and scene events."""
    return {"status": "ok", **visual_memory_manager.get_snapshot(session_id)}


class ClearVisualMemoryRequest(BaseModel):
    session_id: Optional[str] = Field(
        default=None,
        description="Session identifier whose ephemeral visual memory should be cleared",
    )


@app.post("/vision/memory/clear", tags=["vision"])
def clear_visual_memory(req: Optional[ClearVisualMemoryRequest] = None) -> dict:
    """Explicitly clear ephemeral in-memory visual tracking state for a session."""
    sid = visual_memory_manager.clear_session(req.session_id if req else None)
    return {"status": "ok", "session_id": sid, "cleared": True}


# --- Structured Ultralytics Multi-Task Endpoints (YOLO26: segment / pose / classify) ---
class UltralyticsTaskRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    top_k: int = Field(default=5, ge=1, le=10)


@app.get("/vision/ultralytics/status", tags=["ultralytics"])
def ultralytics_status() -> dict:
    """Return installed Ultralytics version, task weights readiness, and available trackers."""
    return {"status": "ok", **UltralyticsMultiTaskService.get_instance().get_status()}


def _run_ultralytics_task(task: str, req: UltralyticsTaskRequest) -> dict:
    _validate_base64_image_size(req.image)
    svc = UltralyticsMultiTaskService.get_instance()
    try:
        if task == "segment":
            return svc.segment_base64(req.image, req.confidence_threshold)
        if task == "pose":
            return svc.pose_base64(req.image, req.confidence_threshold)
        return svc.classify_base64(req.image, req.top_k)
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "task": task,
                "model_status": exc.status,
                "message": exc.detail,
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_image", "message": str(exc)},
        ) from exc


@app.post("/vision/ultralytics/segment", tags=["ultralytics"])
def ultralytics_segment(req: UltralyticsTaskRequest) -> dict:
    """Run local YOLO26 instance segmentation (bounding boxes + mask polygons)."""
    return _run_ultralytics_task("segment", req)


@app.post("/vision/ultralytics/pose", tags=["ultralytics"])
def ultralytics_pose(req: UltralyticsTaskRequest) -> dict:
    """Run local YOLO26 body pose estimation (17 COCO keypoints)."""
    return _run_ultralytics_task("pose", req)


@app.post("/vision/ultralytics/classify", tags=["ultralytics"])
def ultralytics_classify(req: UltralyticsTaskRequest) -> dict:
    """Run local YOLO26 ImageNet-1000 top-K image classification."""
    return _run_ultralytics_task("classify", req)


# --- Structured MediaPipe Tasks Endpoints ---
class MediaPipeFaceDetectRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    min_confidence: float = Field(default=0.5, ge=0.1, le=0.95)


@app.get("/vision/mediapipe/status", tags=["mediapipe"])
def mediapipe_status() -> dict:
    """Return installed MediaPipe version and local .task/.tflite model readiness."""
    return {"status": "ok", **MediaPipeVisionService.get_instance().get_status()}


@app.get("/vision/motionsense/status", tags=["motionsense"])
def motionsense_status() -> dict:
    """Return MotionSense neon skeleton pipeline readiness (reusing existing local weights)."""
    return get_motionsense_status()


@app.get("/vision/control-center/status", tags=["control-center"])
def get_control_center_status() -> dict:
    """Return readiness and brush palette for air drawing, screenshot, and recording features."""
    return control_center_status()


@app.get("/vision/arjs/status", tags=["arjs"])
def get_arjs_status() -> dict:
    """Return AR.js v3.4.8 local marker, NFT, calibration, and location-AR readiness."""
    return arjs_status()


@app.post("/vision/mediapipe/face-detect", tags=["mediapipe"])
def mediapipe_face_detect(req: MediaPipeFaceDetectRequest) -> dict:
    """Run local BlazeFace multi-face detection off the event loop."""
    _validate_base64_image_size(req.image)
    try:
        return MediaPipeVisionService.get_instance().detect_faces_base64(
            req.image, req.min_confidence
        )
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "model_status": exc.status,
                "message": exc.detail,
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_image", "message": str(exc)},
        ) from exc


# --- Visual Understanding & OCR Endpoints ---
class VisualDescribeRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    prompt: Optional[str] = Field(
        default="Identify what object is in front of the camera and describe what it is used for."
    )
    include_ocr: Optional[bool] = None
    language: Optional[str] = None


@app.post("/vision/describe", tags=["vision"])
async def describe_visual(req: VisualDescribeRequest) -> dict:
    """Analyze a frame with object recognition, visual attributes, optional OCR, and AI explanation."""
    _validate_base64_image_size(req.image)
    t0 = time.perf_counter()
    try:
        res = await VisualUnderstandingService.analyze_frame(
            req.image,
            req.prompt or "",
            include_ocr=req.include_ocr,
            language=req.language,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "model_status": exc.status,
                "message": exc.detail,
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_image",
                "message": str(exc),
            },
        ) from exc
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


class OCRRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    language: Optional[str] = Field(default="en-US", description="Target BCP-47 OCR language tag")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional client session ID for ephemeral document Q&A context",
    )


@app.post("/vision/ocr", tags=["vision"])
async def extract_ocr_text(req: OCRRequest) -> dict:
    """Extract visible text locally with line/word blocks, document intelligence, and quality diagnostics."""
    _validate_base64_image_size(req.image)
    t0 = time.perf_counter()
    try:
        res = await VisualUnderstandingService.extract_ocr(req.image, language=req.language)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_image",
                "message": str(exc),
            },
        ) from exc
    doc = await asyncio.to_thread(analyze_document, res)
    res["document"] = doc
    if req.session_id is not None:
        await asyncio.to_thread(visual_memory_manager.record_document_snapshot, req.session_id, doc)
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


class SceneAnalyzeRequest(BaseModel):
    image: str = Field(description="Base64 encoded JPEG or PNG image frame")
    prompt: Optional[str] = Field(
        default="Describe the objects, visible text, and spatial layout of the scene."
    )
    include_ocr: bool = True
    language: Optional[str] = Field(default="en-US")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional client session ID for temporal scene comparison",
    )


@app.post("/vision/scene", tags=["vision"])
async def analyze_scene(req: SceneAnalyzeRequest) -> dict:
    """Produce structured contextual scene facts, spatial relationships, and grounded summary."""
    _validate_base64_image_size(req.image)
    t0 = time.perf_counter()
    try:
        res = await VisualUnderstandingService.analyze_scene(
            req.image,
            user_prompt=req.prompt or "",
            include_ocr=req.include_ocr,
            language=req.language,
            session_id=req.session_id,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "model_status": exc.status,
                "message": exc.detail,
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_image",
                "message": str(exc),
            },
        ) from exc
    res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return res


# --- Jarvis AI Agent Command Endpoint ---
class AgentCommandRequest(BaseModel):
    text: str = Field(description="Natural language command or question")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional browser/client session identifier for isolated context",
    )
    current_filter: Optional[str] = "none"
    current_scale: Optional[float] = 1.0
    current_mode: Optional[str] = "filters"
    current_style: Optional[str] = "classic_black"
    reasoning_mode: Literal["local", "auto", "gemini"] = Field(
        default="auto",
        description="Reasoning engine preference: 'local' (offline only), 'auto' (hybrid), or 'gemini'",
    )
    cloud_consent: bool = Field(
        default=False,
        description="Explicit user consent before sending minimal extracted visual/document context to Gemini",
    )


@app.post("/agent/command", tags=["agent"])
def agent_command(req: AgentCommandRequest) -> dict:
    """Parse natural language command and route to session-isolated Jarvis executor."""
    t0 = time.perf_counter()
    resp = jarvis_session_manager.process_command(
        session_id=req.session_id,
        text=req.text,
        current_filter=req.current_filter or "none",
        current_scale=req.current_scale or 1.0,
        current_mode=req.current_mode or "filters",
        current_style=req.current_style or "classic_black",
        reasoning_mode=req.reasoning_mode,
        cloud_consent=req.cloud_consent,
    )
    latency = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "session_id": resp.context.get("session_id", "default"),
        "speech": resp.speech,
        "action": resp.action.model_dump() if resp.action else None,
        "actions": (
            [a.model_dump() for a in resp.actions]
            if resp.actions
            else ([resp.action.model_dump()] if resp.action else [])
        ),
        "action_executed": resp.action_executed,
        "context": resp.context,
        "latency_ms": round(latency, 2),
    }


class TTSRequest(BaseModel):
    text: str = Field(description="Text to synthesize into WAV audio")
    rate: float = Field(default=1.0, ge=0.5, le=2.0)


@app.post("/agent/tts", tags=["agent"])
def agent_tts(req: TTSRequest) -> dict:
    """Synthesize Jarvis speech via ElevenLabs realistic British male voice (with local SAPI fallback)."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text for TTS.")
    t0 = time.perf_counter()

    # Prefer ElevenLabs realistic voice when configured; fall back seamlessly to local Windows SAPI
    el_service = ElevenLabsTTSService.get_instance()
    if el_service.is_available():
        audio_b64, mime = el_service.synthesize_mp3_base64(req.text, rate=req.rate)
        if audio_b64:
            latency = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "ok",
                "engine": "elevenlabs",
                "voice_id": settings.elevenlabs_voice_id,
                "audio_base64": audio_b64,
                "mime_type": mime,
                "latency_ms": round(latency, 2),
            }

    audio_b64 = LocalTTSService.get_instance().synthesize_wav_base64(req.text, rate=req.rate)
    latency = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "ok" if audio_b64 else "unavailable",
        "engine": "local_sapi" if audio_b64 else "unavailable",
        "audio_base64": audio_b64,
        "mime_type": "audio/wav",
        "latency_ms": round(latency, 2),
    }
