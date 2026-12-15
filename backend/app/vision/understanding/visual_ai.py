"""
Visual Understanding, Scene Analysis, and Q&A Service.
Interprets visible objects, extracts visual attributes (color, position, count),
answers user questions immediately using local YOLO + OpenCV reasoning, and
optionally uses Google Gemini multimodal reasoning when enabled.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional
import cv2
import httpx
import numpy as np

from backend.app.core.config import settings
from backend.app.vision.object_detection.detector import ObjectDetectionService


# Knowledge base for local offline object explanations across everyday COCO items
OBJECT_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "book": {
        "name": "Book",
        "description": "A bound collection of printed or written pages containing text, literature, or reference material.",
        "usage": "Used for reading, studying, research, and reference.",
    },
    "cell phone": {
        "name": "Smartphone",
        "description": "A portable electronic device combining cellular communication with mobile computing.",
        "usage": "Used for calls, messaging, browsing, apps, photography, and navigation.",
    },
    "laptop": {
        "name": "Laptop Computer",
        "description": "A portable personal computer with an integrated display, keyboard, and trackpad.",
        "usage": "Used for programming, productivity, studying, media creation, and browsing.",
    },
    "bottle": {
        "name": "Bottle",
        "description": "A narrow-necked container typically made of plastic, glass, or metal.",
        "usage": "Used for holding and carrying liquids such as water or beverages.",
    },
    "cup": {
        "name": "Cup / Mug",
        "description": "An open-top drinking vessel, often with a handle.",
        "usage": "Used for drinking hot or cold beverages such as coffee, tea, or water.",
    },
    "wine glass": {
        "name": "Glass",
        "description": "A stemmed or clear drinking glass.",
        "usage": "Used for serving beverages.",
    },
    "bowl": {
        "name": "Bowl",
        "description": "A round, deep dish for holding food or liquids.",
        "usage": "Used for serving meals, snacks, or mixing ingredients.",
    },
    "keyboard": {
        "name": "Computer Keyboard",
        "description": "An input peripheral featuring alphanumeric and function keys.",
        "usage": "Used for typing text, entering commands, and keyboard shortcuts.",
    },
    "mouse": {
        "name": "Computer Mouse",
        "description": "A handheld pointing device that tracks motion on a surface.",
        "usage": "Used to move the cursor, click, and interact with software interfaces.",
    },
    "remote": {
        "name": "Remote Control",
        "description": "A handheld wireless controller with buttons.",
        "usage": "Used to operate televisions, air conditioners, or media devices from a distance.",
    },
    "tv": {
        "name": "Monitor / TV Screen",
        "description": "An electronic display screen for visual output.",
        "usage": "Used for viewing computer interfaces, videos, and presentations.",
    },
    "backpack": {
        "name": "Backpack",
        "description": "A bag carried on the shoulders with straps.",
        "usage": "Used for carrying books, laptops, and everyday essentials.",
    },
    "handbag": {
        "name": "Handbag / Bag",
        "description": "A portable bag for personal belongings.",
        "usage": "Used for carrying items like wallets, keys, and phones.",
    },
    "scissors": {
        "name": "Scissors",
        "description": "A hand-operated cutting tool with two pivoted blades.",
        "usage": "Used for cutting paper, cardboard, cloth, or packaging.",
    },
    "chair": {
        "name": "Chair",
        "description": "A piece of furniture designed for seating.",
        "usage": "Used for sitting and ergonomic support while working or resting.",
    },
    "clock": {
        "name": "Clock / Watch",
        "description": "A timekeeping device with an analog or digital face.",
        "usage": "Used for tracking time and scheduling.",
    },
    "umbrella": {
        "name": "Umbrella",
        "description": "A folding canopy supported by ribs on a handle.",
        "usage": "Used for protection against rain or sunlight.",
    },
    "toothbrush": {
        "name": "Toothbrush",
        "description": "A small handheld brush with bristles on one end.",
        "usage": "Used for oral hygiene and cleaning teeth.",
    },
    "apple": {
        "name": "Apple",
        "description": "A round edible fruit.",
        "usage": "Eaten fresh as a snack or used in cooking.",
    },
    "banana": {
        "name": "Banana",
        "description": "An elongated curved fruit with a peel.",
        "usage": "Eaten as a nutritious fruit snack.",
    },
    "orange": {
        "name": "Orange",
        "description": "A round citrus fruit.",
        "usage": "Eaten fresh or juiced.",
    },
    "sports ball": {
        "name": "Ball",
        "description": "A spherical ball used in sports or recreation.",
        "usage": "Used for playing games and physical exercise.",
    },
    "potted plant": {
        "name": "Potted Plant",
        "description": "A decorative or indoor plant growing in a container.",
        "usage": "Used for indoor decoration and air freshening.",
    },
    "vase": {
        "name": "Vase",
        "description": "An open container often made of glass or ceramic.",
        "usage": "Used for holding cut flowers or as room decor.",
    },
    "teddy bear": {
        "name": "Stuffed Toy / Teddy Bear",
        "description": "A soft plush stuffed toy.",
        "usage": "Used as a toy, comfort item, or room decoration.",
    },
    "fork": {
        "name": "Fork",
        "description": "A dining utensil with prongs.",
        "usage": "Used for picking up and eating solid food.",
    },
    "spoon": {
        "name": "Spoon",
        "description": "A utensil with a shallow oval bowl.",
        "usage": "Used for eating liquids, soups, or stirring beverages.",
    },
    "knife": {
        "name": "Knife",
        "description": "A bladed tool or dining utensil.",
        "usage": "Used for cutting or slicing food.",
    },
    "person": {
        "name": "Person",
        "description": "A human figure visible in front of the camera.",
        "usage": "Active user in the Smart Vision AI camera view.",
    },
}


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


class VisualUnderstandingService:
    @staticmethod
    async def analyze_frame(
        image_base64: str,
        user_prompt: str = "Identify the main object in front of the camera and describe what it is used for.",
    ) -> Dict[str, Any]:
        """Analyze a frame with local multi-pass YOLO + OpenCV attributes and optional Gemini AI."""
        raw_b64 = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64

        detector = ObjectDetectionService.get_instance()
        bgr_img = detector.decode_base64_bgr(raw_b64)
        detections = detector.detect_for_understanding(bgr_img) if bgr_img is not None else []

        if settings.allow_cloud_vision and settings.vision_api_key:
            cloud_res = await VisualUnderstandingService._query_gemini(raw_b64, user_prompt)
            if cloud_res.get("status") == "ok":
                return {
                    "status": "ok",
                    "mode": "cloud_multimodal",
                    "answer": cloud_res["text"],
                    "detections": detections,
                }

        return VisualUnderstandingService._generate_local_explanation(
            detections=detections,
            user_prompt=user_prompt,
            bgr_img=bgr_img,
        )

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
    ) -> Dict[str, Any]:
        """Generate structured visual explanation using detected objects, colors, and prompt intent."""
        prompt_lower = (user_prompt or "").lower()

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

        # Count query
        if any(w in prompt_lower for w in ["how many", "count"]):
            counts = Counter(d["label"] for d in detections)
            parts = [
                f"{cnt} {(OBJECT_DESCRIPTIONS.get(lbl.lower(), {}).get('name', lbl)).lower()}{'s' if cnt > 1 else ''}"
                for lbl, cnt in counts.items()
            ]
            answer = f"I currently detect {len(detections)} item(s): {', '.join(parts)}."
            return {
                "status": "ok",
                "mode": "local_inference",
                "answer": answer,
                "primary_object": object_name,
                "confidence": primary["confidence"],
                "detections": detections,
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
            }

        # Purpose / usage query
        if any(w in prompt_lower for w in ["what is this used for", "used for", "purpose", "why use"]):
            usage = info["usage"] if info else f"This is an everyday {label} used for common daily tasks."
            answer = f"You are showing a {color_prefix}{object_name} ({conf}% confidence). {usage}"
        # Reading / OCR query
        elif any(w in prompt_lower for w in ["title", "read", "text", "what does it say", "ocr"]):
            if label == "book":
                answer = (
                    f"I recognize a {color_prefix}Book ({conf}% confidence) {pos_phrase}. "
                    "Offline mode identifies the book itself; enable Cloud Vision (Gemini) in settings for full page and title OCR."
                )
            else:
                answer = (
                    f"I see a {color_prefix}{object_name} ({conf}% confidence) {pos_phrase}. "
                    "Enable Cloud Vision (Gemini) in settings if you want me to read fine printed text on it."
                )
        # Only a person detected (e.g. item held too close or obscured)
        elif label == "person" and not non_person:
            answer = (
                f"I see you ({conf}% confidence), but no distinct handheld object is clearly framed yet. "
                "Hold the item slightly forward in the center of the camera so its full shape is visible."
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
        }

    @staticmethod
    async def _query_gemini(raw_b64: str, prompt: str) -> Dict[str, Any]:
        """Query Google Gemini Multimodal Vision API."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={settings.vision_api_key}"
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
                                "mime_type": "image/jpeg",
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
            async with httpx.AsyncClient(timeout=10.0) as client:
                res = await client.post(url, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        text = candidates[0]["content"]["parts"][0]["text"].strip()
                        return {"status": "ok", "text": text}
                return {"status": "error", "error": f"API error {res.status_code}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}
