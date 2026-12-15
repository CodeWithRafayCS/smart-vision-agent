"""
Structured Application Tools for Jarvis Vision Assistant.
Exposes validated, safe application actions that can be triggered by voice or natural language.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Available Filter IDs matching our verified 3D & 2D asset registry
VALID_FILTER_IDS = [
    "cowboy_hat",
    "cap",
    "hat",
    "military_hat",
    "kings_crown",
    "glasses3d",
    "free_sunglasses",
    "animatronic_eyes",
    "face_mask",
    "churs_mask",
    "shemagh_helmet",
    "grotesque_helmet",
    "skynd_mask",
    "mustache_3d",
    "bubble_mustache",
    "full_beard",
    "pubg_beard",
    "bunny_ears",
    "werewolf_ears",
    "unicorn_horn",
    "headphone",
    "military_armor",
    "wings",
    "glasses",
    "hat_2d",
    "mustache_2d",
    "none",
]

VALID_GLASSES_STYLES = [
    "classic_black",
    "woodgrain",
    "gold_luxury",
    "cyber_tint",
]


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
        clamped = max(0.5, min(multiplier, 2.5))
        return ApplicationAction(
            tool="change_filter_scale",
            parameters={"scale": clamped},
            confirmed_speech=f"Adjusted filter scale to {int(clamped * 100)} percent.",
        )

    @staticmethod
    def change_filter_position(dy: float = 0.0, dz: float = 0.0) -> ApplicationAction:
        return ApplicationAction(
            tool="change_filter_position",
            parameters={"heightOffset": dy, "depthOffset": dz},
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
    def stop_speech() -> ApplicationAction:
        return ApplicationAction(
            tool="stop_speech",
            parameters={},
            confirmed_speech="Stopping speech.",
        )
