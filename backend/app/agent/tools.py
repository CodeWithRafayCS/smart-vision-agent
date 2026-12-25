"""
Structured Application Tools for Jarvis Vision Assistant.
Exposes validated, safe application actions that can be triggered by voice or natural language.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

_CATALOG_PATH = (
    Path(__file__).resolve().parents[3] / "shared" / "config" / "filter_catalog.json"
)
with open(_CATALOG_PATH, "r", encoding="utf-8") as _fp:
    CATALOG_DATA: Dict[str, Any] = json.load(_fp)

SCALE_MIN: float = float(CATALOG_DATA["scale_bounds"]["min"])
SCALE_MAX: float = float(CATALOG_DATA["scale_bounds"]["max"])
POS_MIN: float = float(CATALOG_DATA["position_bounds"]["min"])
POS_MAX: float = float(CATALOG_DATA["position_bounds"]["max"])

# Available Filter IDs loaded from canonical filter_catalog.json (+ "none")
VALID_FILTER_IDS: List[str] = [item["id"] for item in CATALOG_DATA["filters"]] + ["none"]

VALID_GLASSES_STYLES: List[str] = [item["id"] for item in CATALOG_DATA["glasses_styles"]]

# Explicit allowlist & bounds for safe local assistant workflows (Phase 16)
MAX_WORKFLOW_STEPS: int = 4
WORKFLOW_TIMEOUT_SECONDS: float = 6.0

ALLOWED_ASSISTANT_TOOLS = frozenset(
    {
        "set_filter",
        "set_glasses_style",
        "remove_filter",
        "change_filter_scale",
        "change_filter_position",
        "set_mode",
        "identify_object",
        "extract_text",
        "describe_scene",
        "query_visual_memory",
        "clear_visual_memory",
        "answer_object_intelligence",
        "answer_scene_intelligence",
        "answer_document_intelligence",
        "stop_speech",
        "reset_session",
        "open_camera",
        "close_camera",
        "run_segmentation",
        "run_pose_estimation",
        "classify_scene",
        "set_background_effect",
        "detect_faces",
        "set_motionsense",
        "set_air_drawing",
        "clear_drawing",
        "undo_drawing",
        "next_brush_color",
        "take_screenshot",
        "set_recording",
        "set_location_ar",
        "set_mystic_mode",
        "cast_mystic_spell",
        "set_mystic_element",
        "clear_mystic_spells",
        "set_studio_experience",
    }
)


class ApplicationAction(BaseModel):
    tool: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    confirmed_speech: str


class ToolValidator:
    @staticmethod
    def set_filter(filter_id: str, style: Optional[str] = None) -> Optional[ApplicationAction]:
        clean_id = filter_id.lower().strip()
        if clean_id in VALID_FILTER_IDS:
            params: Dict[str, Any] = {"filter_id": clean_id}
            if style and style.lower().strip() in VALID_GLASSES_STYLES:
                params["style"] = style.lower().strip()
            return ApplicationAction(
                tool="set_filter",
                parameters=params,
                confirmed_speech=f"Applying the {clean_id.replace('_', ' ')} filter.",
            )
        return None

    @staticmethod
    def set_glasses_style(style: str) -> Optional[ApplicationAction]:
        clean_style = style.lower().strip()
        if clean_style in VALID_GLASSES_STYLES:
            return ApplicationAction(
                tool="set_glasses_style",
                parameters={"style": clean_style},
                confirmed_speech=f"Switching glasses finish to {clean_style.replace('_', ' ')}.",
            )
        return None

    @staticmethod
    def remove_filter() -> ApplicationAction:
        return ApplicationAction(
            tool="remove_filter",
            parameters={"filter_id": "none"},
            confirmed_speech="Removing current filter and clearing overlays.",
        )

    @staticmethod
    def change_filter_scale(multiplier: float) -> ApplicationAction:
        clamped = round(max(SCALE_MIN, min(multiplier, SCALE_MAX)), 2)
        return ApplicationAction(
            tool="change_filter_scale",
            parameters={"scale": clamped},
            confirmed_speech=f"Adjusted filter scale to {int(clamped * 100)} percent.",
        )

    @staticmethod
    def change_filter_position(dy: float = 0.0, dz: float = 0.0) -> ApplicationAction:
        clamped_dy = round(max(POS_MIN, min(dy, POS_MAX)), 3)
        clamped_dz = round(max(POS_MIN, min(dz, POS_MAX)), 3)
        return ApplicationAction(
            tool="change_filter_position",
            parameters={"heightOffset": clamped_dy, "depthOffset": clamped_dz},
            confirmed_speech="Adjusted filter position.",
        )

    @staticmethod
    def toggle_mode(mode: str) -> ApplicationAction:
        return ApplicationAction(
            tool="set_mode",
            parameters={"mode": mode},
            confirmed_speech=f"Switched mode to {mode}.",
        )

    @staticmethod
    def identify_object(prompt: str = "") -> ApplicationAction:
        params: Dict[str, Any] = {}
        if prompt.strip():
            params["prompt"] = prompt.strip()
        return ApplicationAction(
            tool="identify_object",
            parameters=params,
            confirmed_speech="Scanning camera feed to identify visible objects.",
        )

    @staticmethod
    def extract_text(prompt: str = "") -> ApplicationAction:
        params: Dict[str, Any] = {}
        if prompt.strip():
            params["prompt"] = prompt.strip()
        return ApplicationAction(
            tool="extract_text",
            parameters=params,
            confirmed_speech="Extracting visible text from the camera feed.",
        )

    @staticmethod
    def describe_scene(prompt: str = "") -> ApplicationAction:
        params: Dict[str, Any] = {}
        if prompt.strip():
            params["prompt"] = prompt.strip()
        return ApplicationAction(
            tool="describe_scene",
            parameters=params,
            confirmed_speech="Analyzing objects, layout, and context in the scene.",
        )

    @staticmethod
    def query_visual_memory(
        query_type: str,
        speech: str,
        distinction: str,
        snapshot: Dict[str, Any],
    ) -> ApplicationAction:
        return ApplicationAction(
            tool="query_visual_memory",
            parameters={
                "query_type": query_type,
                "distinction": distinction,
                "snapshot": snapshot,
            },
            confirmed_speech=speech,
        )

    @staticmethod
    def clear_visual_memory() -> ApplicationAction:
        return ApplicationAction(
            tool="clear_visual_memory",
            parameters={},
            confirmed_speech="Cleared ephemeral visual memory for this session.",
        )

    @staticmethod
    def answer_object_intelligence(
        question: str,
        query_kind: str,
        status: str,
        speech: str,
        inventory: Dict[str, Any],
        intelligence_items: List[Dict[str, Any]],
        needs_live_frame: bool = False,
    ) -> ApplicationAction:
        return ApplicationAction(
            tool="answer_object_intelligence",
            parameters={
                "question": question,
                "query_kind": query_kind,
                "status": status,
                "inventory": inventory,
                "intelligence_items": intelligence_items,
                "needs_live_frame": needs_live_frame,
            },
            confirmed_speech=speech,
        )

    @staticmethod
    def answer_scene_intelligence(
        question: str,
        query_kind: str,
        status: str,
        speech: str,
        scene: Optional[Dict[str, Any]],
        needs_live_frame: bool = False,
    ) -> ApplicationAction:
        return ApplicationAction(
            tool="answer_scene_intelligence",
            parameters={
                "question": question,
                "query_kind": query_kind,
                "status": status,
                "scene": scene,
                "needs_live_frame": needs_live_frame,
            },
            confirmed_speech=speech,
        )

    @staticmethod
    def answer_document_intelligence(
        question: str,
        query_kind: str,
        status: str,
        speech: str,
        document: Optional[Dict[str, Any]],
        needs_live_frame: bool = False,
    ) -> ApplicationAction:
        return ApplicationAction(
            tool="answer_document_intelligence",
            parameters={
                "question": question,
                "query_kind": query_kind,
                "status": status,
                "document": document,
                "needs_live_frame": needs_live_frame,
            },
            confirmed_speech=speech,
        )

    @staticmethod
    def is_allowed_tool(tool_name: Optional[str]) -> bool:
        """Return True strictly when tool_name is on the explicit safe assistant allowlist."""
        return isinstance(tool_name, str) and tool_name in ALLOWED_ASSISTANT_TOOLS

    @staticmethod
    def reset_session() -> ApplicationAction:
        return ApplicationAction(
            tool="reset_session",
            parameters={},
            confirmed_speech="Started a fresh session and cleared recent conversation and visual memory.",
        )

    @staticmethod
    def open_camera() -> ApplicationAction:
        return ApplicationAction(
            tool="open_camera",
            parameters={},
            confirmed_speech="Opening the camera now.",
        )

    @staticmethod
    def close_camera() -> ApplicationAction:
        return ApplicationAction(
            tool="close_camera",
            parameters={},
            confirmed_speech="Closing the camera.",
        )

    @staticmethod
    def stop_speech() -> ApplicationAction:
        return ApplicationAction(
            tool="stop_speech",
            parameters={},
            confirmed_speech="Stopping speech.",
        )

    @staticmethod
    def run_segmentation(live: bool = False) -> ApplicationAction:
        return ApplicationAction(
            tool="run_segmentation",
            parameters={"live": live},
            confirmed_speech="Running YOLO26 instance segmentation.",
        )

    @staticmethod
    def run_pose_estimation(live: bool = False) -> ApplicationAction:
        return ApplicationAction(
            tool="run_pose_estimation",
            parameters={"live": live},
            confirmed_speech="Running YOLO26 pose estimation.",
        )

    @staticmethod
    def classify_scene() -> ApplicationAction:
        return ApplicationAction(
            tool="classify_scene",
            parameters={},
            confirmed_speech="Classifying the current camera frame with YOLO26.",
        )

    @staticmethod
    def set_background_effect(mode: str) -> ApplicationAction:
        clean = mode if mode in {"off", "blur", "violet"} else "off"
        speech_map = {
            "blur": "Enabling studio background blur.",
            "violet": "Switching to the dark violet backdrop.",
            "off": "Clearing the background effect.",
        }
        return ApplicationAction(
            tool="set_background_effect",
            parameters={"mode": clean},
            confirmed_speech=speech_map[clean],
        )

    @staticmethod
    def detect_faces() -> ApplicationAction:
        return ApplicationAction(
            tool="detect_faces",
            parameters={},
            confirmed_speech="Scanning for faces with BlazeFace.",
        )

    @staticmethod
    def set_motionsense(enabled: bool) -> ApplicationAction:
        return ApplicationAction(
            tool="set_motionsense",
            parameters={"enabled": bool(enabled)},
            confirmed_speech=(
                "Activating MotionSense neon skeleton tracking."
                if enabled
                else "Turning off MotionSense neon skeleton."
            ),
        )

    @staticmethod
    def set_air_drawing(enabled: bool) -> ApplicationAction:
        return ApplicationAction(
            tool="set_air_drawing",
            parameters={"enabled": bool(enabled)},
            confirmed_speech=(
                "Air drawing is active. Raise your index finger to draw, open palm to pause."
                if enabled
                else "Air drawing turned off."
            ),
        )

    @staticmethod
    def clear_drawing() -> ApplicationAction:
        return ApplicationAction(
            tool="clear_drawing",
            parameters={},
            confirmed_speech="Cleared your air drawing.",
        )

    @staticmethod
    def undo_drawing() -> ApplicationAction:
        return ApplicationAction(
            tool="undo_drawing",
            parameters={},
            confirmed_speech="Undid the last stroke.",
        )

    @staticmethod
    def next_brush_color() -> ApplicationAction:
        return ApplicationAction(
            tool="next_brush_color",
            parameters={},
            confirmed_speech="Switched brush color.",
        )

    @staticmethod
    def take_screenshot() -> ApplicationAction:
        return ApplicationAction(
            tool="take_screenshot",
            parameters={},
            confirmed_speech="Capturing screenshot.",
        )

    @staticmethod
    def set_recording(enabled: bool) -> ApplicationAction:
        return ApplicationAction(
            tool="set_recording",
            parameters={"enabled": bool(enabled)},
            confirmed_speech=(
                "Recording started."
                if enabled
                else "Recording stopped and downloading."
            ),
        )

    @staticmethod
    def set_location_ar(enabled: bool) -> ApplicationAction:
        return ApplicationAction(
            tool="set_location_ar",
            parameters={"enabled": bool(enabled)},
            confirmed_speech=(
                "Activating AR.js location compass HUD."
                if enabled
                else "Turning off AR.js location compass."
            ),
        )

    @staticmethod
    def set_mystic_mode(enabled: bool) -> ApplicationAction:
        return ApplicationAction(
            tool="set_mystic_mode",
            parameters={"enabled": bool(enabled)},
            confirmed_speech=(
                "Mystic VFX mode activated. Show an open palm for a mandala, fist to charge, or point to fire."
                if enabled
                else "Mystic VFX mode deactivated."
            ),
        )

    @staticmethod
    def cast_mystic_spell(spell: str) -> ApplicationAction:
        valid_spells = {
            "mandala",
            "energy_core",
            "energy_beam",
            "shield",
            "portal",
            "repulsor",
            "web",
            "lightning",
            "carousel",
            "assembly",
        }
        clean = spell.lower().strip()
        if clean not in valid_spells:
            clean = "mandala"
        labels = {
            "mandala": "Summoning the arcane mandala.",
            "energy_core": "Charging the energy core.",
            "energy_beam": "Activating the energy beam.",
            "shield": "Summoning the energy shield.",
            "portal": "Opening the dimensional portal.",
            "repulsor": "Activating the palm repulsor.",
            "web": "Deploying the energy web.",
            "lightning": "Activating lightning discharge.",
            "carousel": "Opening the floating rune carousel.",
            "assembly": "Activating 3D cube assembly.",
        }
        return ApplicationAction(
            tool="cast_mystic_spell",
            parameters={"spell": clean},
            confirmed_speech=labels[clean],
        )

    @staticmethod
    def set_mystic_element(element: str) -> ApplicationAction:
        valid_elements = {"arcane", "fire", "ice", "lightning", "water", "wind"}
        clean = element.lower().strip()
        if clean not in valid_elements:
            clean = "arcane"
        return ApplicationAction(
            tool="set_mystic_element",
            parameters={"element": clean},
            confirmed_speech=f"Switching mystic element to {clean}.",
        )

    @staticmethod
    def clear_mystic_spells() -> ApplicationAction:
        return ApplicationAction(
            tool="clear_mystic_spells",
            parameters={},
            confirmed_speech="All mystic spells deactivated.",
        )

    @staticmethod
    def set_studio_experience(experience: str) -> ApplicationAction:
        valid = {"none", "air_strings", "air_scribbles", "cats_cradle", "xray_mirror"}
        clean = experience.lower().strip()
        if clean not in valid:
            clean = "none"
        labels = {
            "air_strings": "Opening Air Strings. Pinch thumb and index on both hands to string notes.",
            "air_scribbles": "Opening Air Scribbles sequencer. Point your index finger or drag to paint a melody.",
            "cats_cradle": "Opening Neon Cat's Cradle. Hold up both hands to stretch the glowing strings.",
            "xray_mirror": "Opening X-Ray Mirror anatomy viewer. Face the camera to align the overlay.",
            "none": "Closing interactive studio mode.",
        }
        return ApplicationAction(
            tool="set_studio_experience",
            parameters={"experience": clean},
            confirmed_speech=labels[clean],
        )
