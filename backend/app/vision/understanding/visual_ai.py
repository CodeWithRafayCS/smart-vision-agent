"""
Visual Understanding, Scene Analysis, and Q&A Service.
Interprets visible objects, extracts visual attributes (color, position, count),
answers user questions immediately using local YOLO + OpenCV reasoning, and
optionally uses Google Gemini multimodal reasoning when enabled.
"""

from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict
import base64
import copy
import hashlib
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import httpx
import numpy as np

from backend.app.agent.gemini_service import _validate_model_name
from backend.app.core.config import settings
from backend.app.vision.object_detection.detector import (
    ObjectDetectionService,
)
from backend.app.vision.object_detection.memory import visual_memory_manager
from backend.app.vision.ultralytics_hub import UltralyticsMultiTaskService
from backend.app.vision.understanding.object_intelligence import (
    OBJECT_DESCRIPTIONS,
    answer_object_question,
    build_object_inventory,
    compute_spatial_relationships as _compute_spatial_relationships,
    describe_region as _describe_region,
    lookup_object_intelligence,
)
from backend.app.vision.understanding.ocr import LocalOCRService, assess_frame_quality
from backend.app.vision.understanding.scene_intelligence import infer_scene_activity


def _describe_dominant_color(bgr_roi: np.ndarray) -> str:
    """Estimate natural color name of a BGR image region via median HSV."""
    if bgr_roi is None or bgr_roi.size == 0:
        return ""
    small = cv2.resize(bgr_roi, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = float(np.median(hsv[:, :, 0]))
    s = float(np.median(hsv[:, :, 1]))
    v = float(np.median(hsv[:, :, 2]))

    if v < 45:
        return "black"
    if s < 35:
        if v > 190:
            return "white"
        return "gray"
    if h < 10 or h >= 170:
        return "red"
    if h < 22:
        return "brown" if v < 130 else "orange"
    if h < 34:
        return "yellow"
    if h < 82:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


def _describe_position(box: Dict[str, Any]) -> str:
    cx = (box["x1"] + box["x2"]) / 2.0
    if cx < 0.35:
        return "on the left side of the frame"
    if cx > 0.65:
        return "on the right side of the frame"
    return "in front of the camera"


def _score_primary_candidate(det: Dict[str, Any]) -> float:
    """Prefer foreground, centered, confident non-person detections."""
    bx = det["box"]
    cx = (bx["x1"] + bx["x2"]) / 2.0
    cy = (bx["y1"] + bx["y2"]) / 2.0
    dist_center = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
    centrality = max(0.0, 1.0 - dist_center * 1.4)
    area = max(0.0, (bx["x2"] - bx["x1"]) * (bx["y2"] - bx["y1"]))
    return float(det["confidence"]) * (0.65 + 0.35 * centrality + min(0.35, area))


def _detect_image_mime(image_input: str, raw_b64: str) -> str:
    """Derive actual image MIME type from data-URI prefix or decoded magic bytes."""
    if image_input.startswith("data:") and ";" in image_input:
        header = image_input.split(";", 1)[0][5:].strip().lower()
        if header in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
            return "image/jpeg" if header == "image/jpg" else header
    try:
        prefix = base64.b64decode(raw_b64[:32], validate=False)
        if prefix.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP":
            return "image/webp"
    except Exception:
        pass
    return "image/jpeg"


class VisualUnderstandingService:
    _cache_lock = threading.Lock()
    _scene_cache: OrderedDict[str, Tuple[float, Dict[str, Any]]] = OrderedDict()
    _cache_ttl_seconds = 4.0
    _cache_max_entries = 4

    @classmethod
    def reset_cache(cls) -> None:
        with cls._cache_lock:
            cls._scene_cache.clear()

    @classmethod
    def _get_cached_result(cls, key: str) -> Optional[Dict[str, Any]]:
        now = time.monotonic()
        with cls._cache_lock:
            item = cls._scene_cache.get(key)
            if item is None:
                return None
            ts, payload = item
            if (now - ts) > cls._cache_ttl_seconds:
                cls._scene_cache.pop(key, None)
                return None
            cls._scene_cache.move_to_end(key)
            copied = copy.deepcopy(payload)
            copied["cached"] = True
            return copied

    @classmethod
    def _put_cached_result(cls, key: str, payload: Dict[str, Any]) -> None:
        now = time.monotonic()
        with cls._cache_lock:
            while len(cls._scene_cache) >= cls._cache_max_entries:
                cls._scene_cache.popitem(last=False)
            cls._scene_cache[key] = (now, copy.deepcopy(payload))

    @staticmethod
    def _decode_frame(image_base64: str) -> Tuple[str, np.ndarray]:
        raw_b64 = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
        detector = ObjectDetectionService.get_instance()
        bgr_img = detector.decode_base64_bgr(raw_b64)
        if bgr_img is None:
            raise ValueError("Invalid or undecodable base64 image payload.")
        return raw_b64, bgr_img

    @staticmethod
    def _prepare_frame_and_detections(
        raw_b64: str,
        allow_cloud_without_detector: bool,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Decode image frame and run local multi-pass YOLO off the event loop."""
        detector = ObjectDetectionService.get_instance()
        bgr_img = detector.decode_base64_bgr(raw_b64)
        if bgr_img is None:
            raise ValueError("Invalid or undecodable base64 image payload.")

        if not detector.is_ready():
            if allow_cloud_without_detector:
                return bgr_img, []
            detector.require_ready()

        detections = detector.detect_for_understanding(bgr_img)

        # Enhance on-demand understanding with local 4,585-class YOLOE-26 open-vocabulary detection
        # (catches everyday handheld items like pen, pencil, watch, glasses, charger absent from COCO-80)
        if detector.resolved_path is not None:
            try:
                hub = UltralyticsMultiTaskService.get_instance()
                if hub.is_open_vocab_available():
                    open_dets = hub.detect_open_vocab_bgr(bgr_img, confidence_threshold=0.24)
                    if open_dets:
                        # Prefer open-vocab labels for non-person items when COCO only had low-conf guesses
                        strong_open = [d for d in open_dets if d["label"] not in {"person", "man", "woman", "boy", "girl", "human face", "face"}]
                        if strong_open:
                            high_conf_coco = [
                                d for d in detections
                                if d["label"] == "person" or d["confidence"] >= 0.55
                            ]
                            merged = list(strong_open)
                            seen_labels = {d["label"].lower() for d in merged}
                            for d in high_conf_coco:
                                if d["label"].lower() not in seen_labels:
                                    merged.append(d)
                                    seen_labels.add(d["label"].lower())
                            merged.sort(key=lambda d: d["confidence"], reverse=True)
                            detections = merged
            except Exception as exc:
                print(f"[VisualUnderstandingService] Open-vocab YOLOE skipped: {exc}")

        return bgr_img, detections

    @staticmethod
    async def extract_ocr(
        image_base64: str,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extract visible text locally off the FastAPI event loop."""
        def _sync_ocr() -> Dict[str, Any]:
            _, bgr_img = VisualUnderstandingService._decode_frame(image_base64)
            return LocalOCRService.get_instance().extract_text_bgr(bgr_img, language=language)

        return await asyncio.to_thread(_sync_ocr)

    @staticmethod
    def _build_scene_structure(
        detections: List[Dict[str, Any]],
        bgr_img: Optional[np.ndarray],
        ocr_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Assemble grounded scene facts separately from inferred summary text."""
        quality = assess_frame_quality(bgr_img) if bgr_img is not None else {
            "poor_quality": False,
            "warnings": [],
            "mean_luma": 128.0,
            "blur_variance": 100.0,
        }
        mean_luma = float(quality.get("mean_luma", 128.0))
        lighting = "dim" if mean_luma < 50 else ("bright" if mean_luma > 210 else "normal")

        detected_facts: List[Dict[str, Any]] = []
        for d in detections[:8]:
            lbl = d["label"].lower()
            info = OBJECT_DESCRIPTIONS.get(lbl, {})
            dom_color = VisualUnderstandingService._extract_box_color(bgr_img, d["box"]) if lbl != "person" else ""
            detected_facts.append(
                {
                    "label": d["label"],
                    "display_name": info.get("name", d["label"].capitalize()),
                    "confidence": d["confidence"],
                    "color": dom_color or None,
                    "region": _describe_region(d["box"]),
                    "box": d["box"],
                }
            )

        spatial_rels = _compute_spatial_relationships(detections)
        inventory = build_object_inventory(detections)
        activity_inference = infer_scene_activity(detections, inventory=inventory)

        ocr_fact: Optional[Dict[str, Any]] = None
        if ocr_result is not None:
            ocr_fact = {
                "status": ocr_result.get("status"),
                "available": bool(ocr_result.get("available")),
                "engine": ocr_result.get("engine"),
                "text": ocr_result.get("text", ""),
                "line_count": len(ocr_result.get("lines") or []),
                "block_count": len(ocr_result.get("blocks") or []),
                "confidence_supported": bool(ocr_result.get("confidence_supported", False)),
            }

        # Compose concise grounded summary strictly from verified facts
        parts: List[str] = []
        non_person_facts = [f for f in detected_facts if f["label"] != "person"]
        if non_person_facts:
            item_phrases = [
                f"{(f['color'] + ' ') if f['color'] else ''}{f['display_name']} ({int(f['confidence'] * 100)}%)"
                for f in non_person_facts[:4]
            ]
            parts.append(f"Detected items: {', '.join(item_phrases)}.")
        elif any(f["label"] == "person" for f in detected_facts):
            parts.append("A person is visible in the frame with no distinct handheld object detected.")
        else:
            parts.append("No standard COCO-80 objects were confidently detected.")

        pair_rels = [r["description"] for r in spatial_rels if r["object"] != "frame"]
        if pair_rels:
            parts.append(pair_rels[0])
        elif spatial_rels:
            parts.append(spatial_rels[0]["description"])

        if ocr_fact and ocr_fact["text"]:
            snippet = ocr_fact["text"].replace("\n", " ")[:140]
            parts.append(f"Visible text extracted: \"{snippet}\".")
        elif ocr_fact and ocr_fact["status"] in {"unavailable", "timeout", "error"}:
            parts.append(f"Local OCR engine is {ocr_fact['status']} on this host.")

        if lighting == "dim":
            parts.append("Scene lighting appears dim.")

        inferred_summary = " ".join(parts).strip()

        return {
            "facts": {
                "detected_objects": detected_facts,
                "object_count": len(detections),
                "spatial_relationships": spatial_rels,
                "lighting": lighting,
                "mean_luma": mean_luma,
                "quality_warnings": quality.get("warnings", []),
                "ocr": ocr_fact,
            },
            "inventory": inventory,
            "activity_inference": activity_inference,
            "spatial_relationships": [r["description"] for r in spatial_rels],
            "interpretations": {
                "activity": activity_inference,
                "note": "Interpretations are heuristic hypotheses from object classes, not verified facts.",
            },
            "inferred_summary": inferred_summary,
            "summary": inferred_summary,
            "grounding_note": (
                "Facts report raw detector labels, HSV color estimates, bounding-box geometry, "
                "and OCR output; activity_inference and inferred_summary are heuristic syntheses."
            ),
        }

    @staticmethod
    async def analyze_frame(
        image_base64: str,
        user_prompt: str = "Identify the main object in front of the camera and describe what it is used for.",
        include_ocr: Optional[bool] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze a frame with local multi-pass YOLO, OpenCV attributes, optional local OCR, and optional Gemini AI."""
        raw_b64 = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
        image_mime = _detect_image_mime(image_base64, raw_b64)
        cloud_enabled = bool(settings.allow_cloud_vision and settings.vision_api_key)
        prompt_lower = (user_prompt or "").lower()
        wants_ocr = (
            include_ocr
            if include_ocr is not None
            else any(w in prompt_lower for w in ["title", "read", "text", "what does it say", "ocr", "written", "label"])
        )

        # Check raw payload cache BEFORE running expensive double-pass YOLO + YOLOE-26 inference (M-3)
        raw_hash = hashlib.sha256(raw_b64.encode("ascii", errors="ignore")).hexdigest()[:24]
        cache_key = f"frame:{raw_hash}:{int(wants_ocr)}:{language or settings.ocr_default_language}:{prompt_lower[:80]}:{int(cloud_enabled)}"
        cached = VisualUnderstandingService._get_cached_result(cache_key)
        if cached is not None:
            return cached

        bgr_img, detections = await asyncio.to_thread(
            VisualUnderstandingService._prepare_frame_and_detections,
            raw_b64,
            cloud_enabled,
        )

        ocr_result: Optional[Dict[str, Any]] = None
        if wants_ocr:
            ocr_result = await asyncio.to_thread(
                LocalOCRService.get_instance().extract_text_bgr,
                bgr_img,
                language,
            )

        if cloud_enabled:
            cloud_res = await VisualUnderstandingService._query_gemini(
                raw_b64, user_prompt, mime_type=image_mime
            )
            if cloud_res.get("status") == "ok":
                scene = await asyncio.to_thread(
                    VisualUnderstandingService._build_scene_structure,
                    detections,
                    bgr_img,
                    ocr_result,
                )
                payload = {
                    "status": "ok",
                    "mode": "cloud_multimodal",
                    "answer": cloud_res["text"],
                    "detections": detections,
                    "scene": scene,
                    **({"ocr": ocr_result} if ocr_result is not None else {}),
                }
                VisualUnderstandingService._put_cached_result(cache_key, payload)
                return payload
            # Fallback to local explanation only if local detector is actually ready
            ObjectDetectionService.get_instance().require_ready()

        result = await asyncio.to_thread(
            VisualUnderstandingService._generate_local_explanation,
            detections,
            user_prompt,
            bgr_img,
            ocr_result,
        )
        VisualUnderstandingService._put_cached_result(cache_key, result)
        return result

    @staticmethod
    async def analyze_scene(
        image_base64: str,
        user_prompt: str = "Describe the objects, visible text, and spatial layout of the scene.",
        include_ocr: bool = True,
        language: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Produce structured contextual scene understanding combining YOLO, geometry, OCR, activity inference, and temporal diff."""
        res = await VisualUnderstandingService.analyze_frame(
            image_base64=image_base64,
            user_prompt=user_prompt,
            include_ocr=include_ocr,
            language=language,
        )
        scene = res.get("scene") or {}
        if session_id is not None and scene:
            changes = await asyncio.to_thread(
                visual_memory_manager.record_scene_snapshot,
                session_id,
                scene,
                res.get("detections") or [],
            )
            scene["temporal_changes"] = changes
            res["scene"] = scene
        if "summary" not in res:
            res["summary"] = scene.get("summary") or res.get("answer", "")

        # Tailor answer directly for activity or change questions on fresh frames
        p_low = (user_prompt or "").lower()
        if any(p in p_low for p in ("main activity", "suggested activity", "activity suggested", "what activity")):
            hyp = (scene.get("activity_inference") or {}).get("hypothesis")
            if hyp:
                res["answer"] = f"Inferred activity: {hyp}"
                res["summary"] = res["answer"]
        elif any(p in p_low for p in ("anything changed", "has anything changed", "since the previous", "previous observation")):
            ch_sum = (scene.get("temporal_changes") or {}).get("summary")
            if ch_sum:
                res["answer"] = ch_sum
                res["summary"] = ch_sum
        return res

    @staticmethod
    def _extract_box_color(bgr_img: Optional[np.ndarray], box: Dict[str, Any]) -> str:
        if bgr_img is None or bgr_img.size == 0:
            return ""
        h, w = bgr_img.shape[:2]
        x1 = max(0, min(w - 1, int(box.get("pixel_x1", box["x1"] * w))))
        y1 = max(0, min(h - 1, int(box.get("pixel_y1", box["y1"] * h))))
        x2 = max(x1 + 1, min(w, int(box.get("pixel_x2", box["x2"] * w))))
        y2 = max(y1 + 1, min(h, int(box.get("pixel_y2", box["y2"] * h))))
        # Sample inner 60% of bounding box to avoid background edges
        pad_x = int((x2 - x1) * 0.2)
        pad_y = int((y2 - y1) * 0.2)
        roi = bgr_img[y1 + pad_y : max(y1 + pad_y + 1, y2 - pad_y), x1 + pad_x : max(x1 + pad_x + 1, x2 - pad_x)]
        return _describe_dominant_color(roi)

    @staticmethod
    def _generate_local_explanation(
        detections: List[Dict[str, Any]],
        user_prompt: str,
        bgr_img: Optional[np.ndarray] = None,
        ocr_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate structured visual explanation using detected objects, colors, OCR, and prompt intent."""
        prompt_lower = (user_prompt or "").lower()
        scene = VisualUnderstandingService._build_scene_structure(detections, bgr_img, ocr_result)

        # Handle explicit OCR text extraction result first when OCR ran
        is_ocr_prompt = any(w in prompt_lower for w in ["title", "read", "text", "what does it say", "ocr", "written", "label"])
        is_scene_prompt = any(w in prompt_lower for w in ["scene", "spatial", "layout", "around", "happening", "context", "describe the scene"])

        if is_ocr_prompt and ocr_result is not None:
            ocr_text = (ocr_result.get("text") or "").strip()
            ocr_status = ocr_result.get("status")
            if ocr_text:
                answer = f"I extracted this text locally ({ocr_result.get('engine')}): \"{ocr_text}\""
            elif ocr_status == "unavailable":
                answer = (
                    "Local OCR is unavailable on this host. "
                    "Hold an object in view for detection, or enable optional Cloud Vision (Gemini) if needed."
                )
            elif ocr_status == "unsupported_language":
                answer = ocr_result.get("error") or "The requested OCR language is not installed locally."
            else:
                warn_suffix = (
                    f" Note: {' '.join(ocr_result['quality_warnings'])}"
                    if ocr_result.get("quality_warnings")
                    else ""
                )
                answer = (
                    "No readable text was detected in this camera frame. "
                    "Hold the text steady, closer to the center, and ensure good lighting."
                    + warn_suffix
                )
            primary_name = (
                OBJECT_DESCRIPTIONS.get(detections[0]["label"].lower(), {}).get(
                    "name", detections[0]["label"].capitalize()
                )
                if detections
                else None
            )
            return {
                "status": "ok",
                "mode": "local_inference",
                "answer": answer,
                "primary_object": primary_name,
                "confidence": detections[0]["confidence"] if detections else None,
                "detections": detections,
                "ocr": ocr_result,
                "scene": scene,
            }

        if is_scene_prompt:
            return {
                "status": "ok",
                "mode": "local_inference",
                "answer": scene["summary"],
                "summary": scene["summary"],
                "primary_object": (
                    scene["facts"]["detected_objects"][0]["display_name"]
                    if scene["facts"]["detected_objects"]
                    else None
                ),
                "confidence": (
                    scene["facts"]["detected_objects"][0]["confidence"]
                    if scene["facts"]["detected_objects"]
                    else None
                ),
                "detections": detections,
                "scene": scene,
                **({"ocr": ocr_result} if ocr_result is not None else {}),
            }

        if not detections:
            color_hint = ""
            brightness_note = ""
            if bgr_img is not None and bgr_img.size > 0:
                h, w = bgr_img.shape[:2]
                center_roi = bgr_img[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
                color_hint = _describe_dominant_color(center_roi)
                mean_luma = float(np.mean(cv2.cvtColor(center_roi, cv2.COLOR_BGR2GRAY)))
                if mean_luma < 45:
                    brightness_note = " The lighting looks quite dim, which can hide edges."

            if any(w in prompt_lower for w in ["color", "colour"]):
                answer = (
                    f"The main area in front of the camera appears predominantly {color_hint}."
                    if color_hint
                    else "I couldn't sample a clear foreground color from the frame."
                )
            else:
                color_phrase = f"a {color_hint}-toned object or surface" if color_hint else "something in the frame"
                answer = (
                    f"I see {color_phrase} in the center, though it didn't match one of my 80 standard offline object classes "
                    "(such as phone, book, bottle, cup, laptop, or keyboard). Try holding the full item slightly further back so its outline is visible."
                    + brightness_note
                )

            return {
                "status": "ok",
                "mode": "local_inference",
                "answer": answer,
                "detections": [],
                "primary_object": None,
                "scene": scene,
                **({"ocr": ocr_result} if ocr_result is not None else {}),
            }

        non_person = [d for d in detections if d["label"] != "person"]
        if non_person:
            primary = max(non_person, key=_score_primary_candidate)
        else:
            primary = detections[0]

        label = primary["label"].lower()
        conf = int(primary["confidence"] * 100)
        info = OBJECT_DESCRIPTIONS.get(label)
        object_name = info["name"] if info else label.capitalize()
        dom_color = VisualUnderstandingService._extract_box_color(bgr_img, primary["box"])
        color_prefix = f"{dom_color} " if dom_color and label != "person" else ""
        pos_phrase = _describe_position(primary["box"])
        inventory = build_object_inventory(detections)
        intelligence_items = [item["intelligence"] for item in inventory["items"][:6]]

        # Contextual location / proximity / count questions against live frame detections
        if any(p in prompt_lower for p in ["where is", "where are", "near each other", "next to", "what is near", "how many", "count"]):
            qa = answer_object_question(user_prompt, detections, has_live_frame=False)
            return {
                "status": "ok",
                "mode": "local_inference",
                "answer": qa["speech"],
                "primary_object": object_name,
                "confidence": primary["confidence"],
                "detections": detections,
                "inventory": qa["inventory"],
                "intelligence_items": qa["intelligence_items"],
                "scene": scene,
            }

        # Color query
        if any(w in prompt_lower for w in ["what color", "what colour", "color is"]):
            if dom_color:
                answer = f"The {object_name} {pos_phrase} appears mostly {dom_color} ({conf}% detection confidence)."
            else:
                answer = f"I detected a {object_name} ({conf}% confidence), but couldn't determine its dominant color."
            return {
                "status": "ok",
                "mode": "local_inference",
                "answer": answer,
                "primary_object": object_name,
                "confidence": primary["confidence"],
                "detections": detections,
                "inventory": inventory,
                "intelligence_items": intelligence_items,
                "scene": scene,
            }

        # Purpose / usage query
        if any(w in prompt_lower for w in ["what is this used for", "commonly used for", "used for", "purpose", "why use"]):
            intel = lookup_object_intelligence(label, confidence=primary["confidence"], region=_describe_region(primary["box"]), color=dom_color)
            usage = intel["known_facts"]["purpose"]
            chars = (
                f" Typical traits: {', '.join(intel['known_facts']['characteristics'])}."
                if intel["known_facts"]["characteristics"]
                else ""
            )
            answer = f"You are showing a {color_prefix}{object_name} ({conf}% confidence). {usage}{chars}"
        # Only a person detected (e.g. item held too close or obscured)
        elif label == "person" and not non_person:
            answer = (
                f"I see you ({conf}% confidence), but no distinct handheld object is clearly framed yet. "
                "Hold the item slightly forward in the center of the camera so its full shape is visible."
            )
        elif conf < 45:
            answer = (
                f"Low-confidence guess: this looks somewhat like a {color_prefix}{object_name} ({conf}% confidence), "
                "which may be inaccurate. Hold the item steady and centered in good light for a clearer read."
            )
        else:
            desc = info["description"] if info else f"It is identified as a {label}."
            other_labels = []
            seen = {primary["label"]}
            for d in non_person:
                if d["label"] not in seen:
                    seen.add(d["label"])
                    other_name = OBJECT_DESCRIPTIONS.get(d["label"].lower(), {}).get("name", d["label"].capitalize())
                    other_labels.append(other_name)
            extra = f" I also see: {', '.join(other_labels[:3])}." if other_labels else ""
            answer = f"I see a {color_prefix}{object_name} ({conf}% confidence) {pos_phrase}. {desc}{extra}"

        return {
            "status": "ok",
            "mode": "local_inference",
            "answer": answer,
            "primary_object": object_name,
            "confidence": primary["confidence"],
            "detections": detections,
            "inventory": inventory,
            "intelligence_items": intelligence_items,
            "scene": scene,
            **({"ocr": ocr_result} if ocr_result is not None else {}),
        }

    @staticmethod
    async def _query_gemini(
        raw_b64: str,
        prompt: str,
        mime_type: str = "image/jpeg",
    ) -> Dict[str, Any]:
        """Query Google Gemini Multimodal Vision API using configured model & header credentials."""
        configured_model = (settings.vision_model or settings.gemini_model).strip()
        model = _validate_model_name(configured_model)
        if not model:
            return {"status": "error", "error": "Invalid or unconfigured Gemini vision model name."}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": settings.vision_api_key,
        }
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": (
                                "You are Jarvis, an advanced AI vision assistant. "
                                "Look at this camera frame and answer the user question accurately, concisely, and helpfully: "
                                f"'{prompt}'"
                            )
                        },
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": raw_b64,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 300,
                "temperature": 0.2,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=max(2.0, float(settings.gemini_timeout_seconds))) as client:
                res = await client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        text = candidates[0]["content"]["parts"][0]["text"].strip()
                        return {"status": "ok", "text": text, "model": model}
                return {"status": "error", "error": f"API error {res.status_code}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}
