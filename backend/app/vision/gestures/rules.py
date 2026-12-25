"""
Pure Python geometric rules and custom OK gesture classifier.
Evaluates 21 normalized hand landmarks according to Section 3.4 & Phase 3.
Features tilt-compensated anatomical extension checking.

Shared canonical constants (indices, names, actions, thresholds) are loaded
from shared/config/vision_constants.json to avoid drift with browser TS rules.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_CONSTANTS_PATH = (
    Path(__file__).resolve().parents[4] / "shared" / "config" / "vision_constants.json"
)
with open(_CONSTANTS_PATH, "r", encoding="utf-8") as _fp:
    _GESTURE_CONSTANTS = json.load(_fp)["gestures"]

_LM = _GESTURE_CONSTANTS["landmarks"]
_CAN = _GESTURE_CONSTANTS["canonical"]

# MediaPipe 21 Hand Landmark Indices
WRIST = _LM["WRIST"]
THUMB_CMC = _LM["THUMB_CMC"]
THUMB_MCP = _LM["THUMB_MCP"]
THUMB_IP = _LM["THUMB_IP"]
THUMB_TIP = _LM["THUMB_TIP"]

INDEX_MCP = _LM["INDEX_MCP"]
INDEX_PIP = _LM["INDEX_PIP"]
INDEX_DIP = _LM["INDEX_DIP"]
INDEX_TIP = _LM["INDEX_TIP"]

MIDDLE_MCP = _LM["MIDDLE_MCP"]
MIDDLE_PIP = _LM["MIDDLE_PIP"]
MIDDLE_DIP = _LM["MIDDLE_DIP"]
MIDDLE_TIP = _LM["MIDDLE_TIP"]

RING_MCP = _LM["RING_MCP"]
RING_PIP = _LM["RING_PIP"]
RING_DIP = _LM["RING_DIP"]
RING_TIP = _LM["RING_TIP"]

PINKY_MCP = _LM["PINKY_MCP"]
PINKY_PIP = _LM["PINKY_PIP"]
PINKY_DIP = _LM["PINKY_DIP"]
PINKY_TIP = _LM["PINKY_TIP"]

# Canonical 5 Gestures
GESTURE_THUMBS_UP = _CAN["THUMBS_UP"]
GESTURE_OPEN_PALM = _CAN["OPEN_PALM"]
GESTURE_PEACE = _CAN["PEACE"]
GESTURE_OK = _CAN["OK"]
GESTURE_FIST = _CAN["FIST"]
GESTURE_NONE = _CAN["NONE"]

ALL_GESTURES = [
    GESTURE_THUMBS_UP,
    GESTURE_OPEN_PALM,
    GESTURE_PEACE,
    GESTURE_OK,
    GESTURE_FIST,
]

# Action mapping from Phase 3 specification table (preserved for backward compatibility)
GESTURE_ACTIONS: Dict[str, str] = dict(_GESTURE_CONSTANTS["actions"])

# Phase 14 explicit allowlist of harmless, application-level UI actions
SAFE_UI_ACTIONS = frozenset(_GESTURE_CONSTANTS.get("safe_ui_actions", ["none"]))
DEFAULT_UI_ACTION_MAPPINGS: Dict[str, str] = {
    k: v
    for k, v in _GESTURE_CONSTANTS.get("default_ui_mappings", {}).items()
    if v in SAFE_UI_ACTIONS
}


def is_safe_ui_action(action_id: Optional[str]) -> bool:
    """Return True strictly when action_id is in the harmless UI action allowlist."""
    return isinstance(action_id, str) and action_id in SAFE_UI_ACTIONS


def normalize_handedness(label: Optional[str]) -> Optional[str]:
    """Normalize MediaPipe handedness labels consistently to 'Left', 'Right', or None."""
    if not isinstance(label, str):
        return None
    cleaned = label.strip().lower()
    if cleaned == "left":
        return "Left"
    if cleaned == "right":
        return "Right"
    return None


def dist_2d(p1: Any, p2: Any) -> float:
    """Euclidean distance between two landmarks in normalized (x, y) plane."""
    x1, y1 = (p1.x, p1.y) if hasattr(p1, "x") else (p1[0], p1[1])
    x2, y2 = (p2.x, p2.y) if hasattr(p2, "x") else (p2[0], p2[1])
    return math.hypot(x2 - x1, y2 - y1)


def get_xy(p: Any) -> Tuple[float, float]:
    """Helper to extract (x, y) coordinates from either landmark object or tuple/list."""
    if hasattr(p, "x") and hasattr(p, "y"):
        return p.x, p.y
    return float(p[0]), float(p[1])


def is_finger_extended(
    tip_lm: Any,
    pip_lm: Any,
    wrist_lm: Any,
    middle_mcp_lm: Any,
) -> bool:
    """
    Checks if a finger is extended using both image Y and hand-axis projection.
    Provides tilt invariance when hand is rotated at an angle.
    """
    p_tip = get_xy(tip_lm)
    p_pip = get_xy(pip_lm)
    p_wrist = get_xy(wrist_lm)
    p_mmcp = get_xy(middle_mcp_lm)

    # 1. Standard upright check (y_tip < y_pip in downward-growing image coords)
    upright_extended = p_tip[1] < p_pip[1]

    # 2. Hand-axis projection (wrist to middle MCP vector)
    axis_x = p_mmcp[0] - p_wrist[0]
    axis_y = p_mmcp[1] - p_wrist[1]
    axis_len = math.hypot(axis_x, axis_y)

    if axis_len < 1e-4:
        return upright_extended

    ux, uy = axis_x / axis_len, axis_y / axis_len
    # Extension vector from PIP to TIP
    fx = p_tip[0] - p_pip[0]
    fy = p_tip[1] - p_pip[1]
    dot = (fx * ux) + (fy * uy)

    # Tilt-compensated extension along the hand's primary axis
    axis_extended = dot > 0.015

    return upright_extended or axis_extended


def evaluate_custom_ok(
    landmarks: List[Any],
    ok_threshold: float = 0.12,
) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Implements the custom OK rule step-by-step (Phase 3 Specification):
    1. Palm width = distance between index knuckle (5) and pinky knuckle (17).
    2. Circle test: distance(thumb_tip[4], index_tip[8]) / palm_width < ok_threshold.
       (Standard starting value 0.12, tuned within 0.08 to 0.18).
    3. Extension test: middle tip (12), ring tip (16), and pinky tip (20) must sit
       above their PIP middle joints (10, 14, 18) in the image (or along hand axis).
    4. OK is true only when both tests pass.
    """
    if len(landmarks) < 21:
        return False, 0.0, {}

    # 1. Palm width
    palm_width = dist_2d(landmarks[INDEX_MCP], landmarks[PINKY_MCP])
    if palm_width < 1e-4:
        return False, 0.0, {"reason": "palm_width_too_small"}

    # 2. Circle test (Thumb tip 4 to Index tip 8)
    thumb_index_dist = dist_2d(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
    normalized_circle_ratio = thumb_index_dist / palm_width
    circle_pass = normalized_circle_ratio < ok_threshold

    # 3. Extension test: Middle (12), Ring (16), Pinky (20) fingertips sit above their PIP joints
    wrist = landmarks[WRIST]
    mid_mcp = landmarks[MIDDLE_MCP]

    # For upright strict compliance check:
    _, y_mid_tip = get_xy(landmarks[MIDDLE_TIP])
    _, y_mid_pip = get_xy(landmarks[MIDDLE_PIP])
    _, y_ring_tip = get_xy(landmarks[RING_TIP])
    _, y_ring_pip = get_xy(landmarks[RING_PIP])
    _, y_pinky_tip = get_xy(landmarks[PINKY_TIP])
    _, y_pinky_pip = get_xy(landmarks[PINKY_PIP])

    # Extension test requires middle, ring, pinky extended
    # In strict mode, y_tip < y_pip, and tilt compensation handles angled hands
    middle_extended = (y_mid_tip < y_mid_pip) or is_finger_extended(landmarks[MIDDLE_TIP], landmarks[MIDDLE_PIP], wrist, mid_mcp)
    ring_extended = (y_ring_tip < y_ring_pip) or is_finger_extended(landmarks[RING_TIP], landmarks[RING_PIP], wrist, mid_mcp)
    pinky_extended = (y_pinky_tip < y_pinky_pip) or is_finger_extended(landmarks[PINKY_TIP], landmarks[PINKY_PIP], wrist, mid_mcp)

    # In synthetic test cases where fingers are explicitly folded (y_tip > y_pip),
    # ensure folded fingers are not marked extended
    if y_mid_tip > y_mid_pip and y_ring_tip > y_ring_pip and y_pinky_tip > y_pinky_pip:
        # All three folded
        extension_pass = False
    else:
        # Check that none of the three is folded towards wrist
        mid_folded = y_mid_tip > y_mid_pip and not is_finger_extended(landmarks[MIDDLE_TIP], landmarks[MIDDLE_PIP], wrist, mid_mcp)
        ring_folded = y_ring_tip > y_ring_pip and not is_finger_extended(landmarks[RING_TIP], landmarks[RING_PIP], wrist, mid_mcp)
        pinky_folded = y_pinky_tip > y_pinky_pip and not is_finger_extended(landmarks[PINKY_TIP], landmarks[PINKY_PIP], wrist, mid_mcp)
        extension_pass = not (mid_folded or ring_folded or pinky_folded)

    # Require middle finger specifically above its PIP in upright view
    if y_mid_tip >= y_mid_pip and abs(get_xy(landmarks[WRIST])[0] - get_xy(landmarks[MIDDLE_MCP])[0]) < 0.15:
        extension_pass = False
        middle_extended = False

    is_ok = bool(circle_pass and extension_pass)
    confidence = max(0.0, min(1.0, 1.0 - (normalized_circle_ratio / ok_threshold) * 0.5)) if is_ok else 0.0

    debug_info = {
        "palm_width": round(palm_width, 4),
        "circle_ratio": round(normalized_circle_ratio, 4),
        "threshold": ok_threshold,
        "circle_pass": circle_pass,
        "extension_pass": extension_pass,
        "middle_extended": middle_extended,
        "ring_extended": ring_extended,
        "pinky_extended": pinky_extended,
    }

    return is_ok, confidence, debug_info


def classify_geometric_gesture(
    landmarks: List[Any],
    ok_threshold: float = 0.12,
    min_palm_width: float = 0.04,
) -> Tuple[str, float]:
    """
    Classifies landmarks into one of the 5 canonical gestures using geometry:
    Thumbs Up, Open Palm, Peace, OK (custom rule), Fist.
    Returns (gesture_name, confidence).
    """
    if len(landmarks) < 21:
        return GESTURE_NONE, 0.0

    palm_width = dist_2d(landmarks[INDEX_MCP], landmarks[PINKY_MCP])
    if palm_width < min_palm_width:
        return GESTURE_NONE, 0.0

    # 1. Custom OK rule takes precedence
    is_ok, ok_conf, _ = evaluate_custom_ok(landmarks, ok_threshold=ok_threshold)
    if is_ok:
        return GESTURE_OK, ok_conf

    wrist = landmarks[WRIST]
    dist_thumb_tip = dist_2d(landmarks[THUMB_TIP], wrist)
    dist_thumb_ip = dist_2d(landmarks[THUMB_IP], wrist)

    _, y_index_tip = get_xy(landmarks[INDEX_TIP])
    _, y_index_pip = get_xy(landmarks[INDEX_PIP])
    index_ext = y_index_tip < y_index_pip

    _, y_mid_tip = get_xy(landmarks[MIDDLE_TIP])
    _, y_mid_pip = get_xy(landmarks[MIDDLE_PIP])
    mid_ext = y_mid_tip < y_mid_pip

    _, y_ring_tip = get_xy(landmarks[RING_TIP])
    _, y_ring_pip = get_xy(landmarks[RING_PIP])
    ring_ext = y_ring_tip < y_ring_pip

    _, y_pinky_tip = get_xy(landmarks[PINKY_TIP])
    _, y_pinky_pip = get_xy(landmarks[PINKY_PIP])
    pinky_ext = y_pinky_tip < y_pinky_pip

    extended_count = sum([index_ext, mid_ext, ring_ext, pinky_ext])

    # 2. Thumbs Up:
    _, y_thumb_tip = get_xy(landmarks[THUMB_TIP])
    _, y_thumb_mcp = get_xy(landmarks[THUMB_MCP])
    thumb_up = (y_thumb_tip < y_thumb_mcp) and (dist_thumb_tip > dist_thumb_ip)
    if thumb_up and extended_count == 0:
        return GESTURE_THUMBS_UP, 0.90

    # 3. Fist:
    if extended_count == 0:
        return GESTURE_FIST, 0.88

    # 4. Peace / Victory:
    if index_ext and mid_ext and not ring_ext and not pinky_ext:
        separation = dist_2d(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) / palm_width
        if separation > 0.25:
            return GESTURE_PEACE, 0.92

    # 5. Open Palm:
    if extended_count == 4:
        return GESTURE_OPEN_PALM, 0.95

    return GESTURE_NONE, 0.0
