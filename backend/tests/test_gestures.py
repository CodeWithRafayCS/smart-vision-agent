"""Unit tests for Phase 3 hand tracking, custom OK rule, stability, and actions."""

from typing import List, Tuple
import pytest

from backend.app.vision.gestures.rules import (
    GESTURE_ACTIONS,
    GESTURE_FIST,
    GESTURE_NONE,
    GESTURE_OK,
    GESTURE_OPEN_PALM,
    GESTURE_PEACE,
    GESTURE_THUMBS_UP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    classify_geometric_gesture,
    evaluate_custom_ok,
)
from backend.app.vision.gestures.stability import (
    GestureActionTrigger,
    GestureStabilityTracker,
)


def _create_synthetic_hand() -> List[Tuple[float, float]]:
    """Return a baseline 21-landmark upright hand with coordinates initialized to 0.5."""
    return [[0.5, 0.8] for _ in range(21)]


def test_custom_ok_passes_when_circle_and_extension_valid() -> None:
    """Verify custom OK rule returns True when thumb and index form a circle and 3 fingers extend."""
    pts = _create_synthetic_hand()

    # Palm knuckles: width = 0.20
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]

    # Thumb tip (4) and index tip (8) touch / very close (dist = 0.01 -> ratio = 0.01 / 0.2 = 0.05 < 0.12)
    pts[THUMB_TIP] = [0.45, 0.42]
    pts[INDEX_TIP] = [0.46, 0.42]

    # Middle, Ring, Pinky extended (tip y < pip y)
    pts[MIDDLE_PIP] = [0.50, 0.50]
    pts[MIDDLE_TIP] = [0.50, 0.25]

    pts[RING_PIP] = [0.55, 0.50]
    pts[RING_TIP] = [0.55, 0.26]

    pts[PINKY_PIP] = [0.60, 0.52]
    pts[PINKY_TIP] = [0.60, 0.28]

    is_ok, conf, debug = evaluate_custom_ok(pts, ok_threshold=0.12)
    assert is_ok is True
    assert conf > 0.5
    assert debug["circle_pass"] is True
    assert debug["extension_pass"] is True


def test_custom_ok_fails_when_circle_broken() -> None:
    """Verify custom OK rule fails when thumb and index tip distance exceeds threshold."""
    pts = _create_synthetic_hand()
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]

    # Thumb and index tips far apart (ratio >> 0.12)
    pts[THUMB_TIP] = [0.35, 0.40]
    pts[INDEX_TIP] = [0.45, 0.25]

    # Middle, ring, pinky extended
    pts[MIDDLE_PIP] = [0.50, 0.50]
    pts[MIDDLE_TIP] = [0.50, 0.25]
    pts[RING_PIP] = [0.55, 0.50]
    pts[RING_TIP] = [0.55, 0.26]
    pts[PINKY_PIP] = [0.60, 0.52]
    pts[PINKY_TIP] = [0.60, 0.28]

    is_ok, _, debug = evaluate_custom_ok(pts, ok_threshold=0.12)
    assert is_ok is False
    assert debug["circle_pass"] is False


def test_custom_ok_fails_when_fingers_not_extended() -> None:
    """Verify custom OK rule fails if any of middle, ring, or pinky is folded."""
    pts = _create_synthetic_hand()
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]

    # Circle passes
    pts[THUMB_TIP] = [0.45, 0.42]
    pts[INDEX_TIP] = [0.46, 0.42]

    # Middle finger folded (tip y > pip y)
    pts[MIDDLE_PIP] = [0.50, 0.45]
    pts[MIDDLE_TIP] = [0.50, 0.55]

    pts[RING_PIP] = [0.55, 0.50]
    pts[RING_TIP] = [0.55, 0.26]
    pts[PINKY_PIP] = [0.60, 0.52]
    pts[PINKY_TIP] = [0.60, 0.28]

    is_ok, _, debug = evaluate_custom_ok(pts, ok_threshold=0.12)
    assert is_ok is False
    assert debug["middle_extended"] is False


def test_classify_fist_gesture() -> None:
    """Verify Fist is recognized when all fingers are folded."""
    pts = _create_synthetic_hand()
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]

    # Thumb folded
    pts[THUMB_MCP] = [0.38, 0.62]
    pts[THUMB_IP] = [0.42, 0.60]
    pts[THUMB_TIP] = [0.46, 0.60]

    # All 4 fingertips below their PIP joints (folded)
    for pip_idx, tip_idx in [(INDEX_PIP, INDEX_TIP), (MIDDLE_PIP, MIDDLE_TIP), (RING_PIP, RING_TIP), (PINKY_PIP, PINKY_TIP)]:
        pts[pip_idx] = [0.5, 0.50]
        pts[tip_idx] = [0.5, 0.58]

    gesture, conf = classify_geometric_gesture(pts)
    assert gesture == GESTURE_FIST
    assert conf > 0.8


def test_classify_peace_gesture() -> None:
    """Verify Peace / Victory is recognized when index and middle are separated and extended."""
    pts = _create_synthetic_hand()
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]

    # Thumb folded
    pts[THUMB_MCP] = [0.38, 0.62]
    pts[THUMB_IP] = [0.42, 0.60]
    pts[THUMB_TIP] = [0.45, 0.60]

    # Index and middle extended with tip separation
    pts[INDEX_PIP] = [0.42, 0.50]
    pts[INDEX_TIP] = [0.40, 0.25]

    pts[MIDDLE_PIP] = [0.48, 0.50]
    pts[MIDDLE_TIP] = [0.50, 0.25]

    # Ring and pinky folded
    pts[RING_PIP] = [0.54, 0.50]
    pts[RING_TIP] = [0.54, 0.58]

    pts[PINKY_PIP] = [0.60, 0.52]
    pts[PINKY_TIP] = [0.60, 0.60]

    gesture, conf = classify_geometric_gesture(pts)
    assert gesture == GESTURE_PEACE
    assert conf > 0.8


def test_gesture_stability_tracker() -> None:
    """Verify GestureStabilityTracker requires 5 of last 7 frames."""
    tracker = GestureStabilityTracker(window_size=7, min_hits=5)

    # 4 Peace predictions is not yet stable (needs 5)
    for _ in range(4):
        tracker.update(GESTURE_PEACE)
    assert tracker.stable_gesture == GESTURE_NONE

    # 5th Peace prediction confirms stability
    assert tracker.update(GESTURE_PEACE) == GESTURE_PEACE
    assert tracker.stable_gesture == GESTURE_PEACE

    # Adding a noisy frame does not immediately break stability if 5 of 7 are still Peace
    tracker.update(GESTURE_NONE)
    assert tracker.stable_gesture == GESTURE_PEACE


def test_gesture_action_trigger_and_cooldown() -> None:
    """Verify transition triggers correct action and enforces 600ms cooldown."""
    trigger = GestureActionTrigger(cooldown_seconds=0.60)

    # Transition to Peace at t = 1.0 -> should trigger Switch Next Filter
    action, progress = trigger.process_gesture(GESTURE_PEACE, now=1.00)
    assert action == "Switch Next Filter"
    assert progress < 0.1

    # Same gesture continuous at t = 1.10 -> no new action
    action, _ = trigger.process_gesture(GESTURE_PEACE, now=1.10)
    assert action is None

    # Transition to Thumbs Up too quickly (t = 1.30 < 1.00 + 0.60) -> blocked by cooldown
    action, _ = trigger.process_gesture(GESTURE_THUMBS_UP, now=1.30)
    assert action is None

    # Transition to Thumbs Up after cooldown (t = 1.65 > 1.00 + 0.60) -> triggers Confirm / Snapshot
    action, progress = trigger.process_gesture(GESTURE_THUMBS_UP, now=1.65)
    assert action == "Confirm / Snapshot"
    # Check cooldown recovery at t = 2.30 (> 1.65 + 0.60)
    _, progress_ready = trigger.process_gesture(GESTURE_THUMBS_UP, now=2.30)
    assert progress_ready >= 1.0


@pytest.mark.integration
def test_hand_gesture_processor_contract() -> None:
    """Verify HandGestureProcessor satisfies Section 5.4 start / process / stop contract."""
    import importlib.util
    from pathlib import Path
    import numpy as np
    from backend.app.utils.timing import ModuleResult

    proto_path = Path(__file__).resolve().parent.parent.parent / "prototypes" / "03_hands_gestures.py"
    spec = importlib.util.spec_from_file_location("gesture_proto", proto_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    processor = module.HandGestureProcessor(fps_window=10, mirror=True)
    assert processor.start() is True

    # Process blank synthetic 480x640 frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_frame, result = processor.process(frame, frame_id=1, timestamp_s=1.0)

    assert isinstance(result, ModuleResult)
    assert result.frame_id == 1
    assert result.module == "hand_gesture_detector"
    assert out_frame.shape == (480, 640, 3)

    processor.stop()
    assert processor.is_running is False


def test_detect_gesture_api_endpoint() -> None:
    """Verify POST /detect/gesture API returns expected contract."""
    from fastapi.testclient import TestClient
    from backend.app.main import app

    client = TestClient(app)
    pts = _create_synthetic_hand()
    # Configure custom OK
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]
    pts[THUMB_TIP] = [0.45, 0.42]
    pts[INDEX_TIP] = [0.46, 0.42]
    pts[MIDDLE_PIP] = [0.50, 0.50]
    pts[MIDDLE_TIP] = [0.50, 0.25]
    pts[RING_PIP] = [0.55, 0.50]
    pts[RING_TIP] = [0.55, 0.26]
    pts[PINKY_PIP] = [0.60, 0.52]
    pts[PINKY_TIP] = [0.60, 0.28]

    payload = {
        "landmarks": [{"x": pt[0], "y": pt[1]} for pt in pts],
        "ok_threshold": 0.12,
    }

    response = client.post("/detect/gesture", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["gesture"] == "OK"
    assert data["action"] == "Toggle Push-to-Talk"
    assert data["confidence"] > 0.0
    assert data["allowlisted"] is True
    assert "ui_action" in data
    assert "latency_ms" in data


def test_gesture_allowlist_handedness_and_confidence_gating() -> None:
    """Verify safe UI action allowlisting, handedness normalization, and min_confidence rejection."""
    from fastapi.testclient import TestClient
    from backend.app.main import app
    from backend.app.vision.gestures.rules import (
        DEFAULT_UI_ACTION_MAPPINGS,
        SAFE_UI_ACTIONS,
        is_safe_ui_action,
        normalize_handedness,
    )

    assert "none" in SAFE_UI_ACTIONS
    assert all(is_safe_ui_action(v) for v in DEFAULT_UI_ACTION_MAPPINGS.values())
    assert is_safe_ui_action("run_shell_command") is False
    assert is_safe_ui_action("keyboard_shortcut") is False
    assert is_safe_ui_action(None) is False

    assert normalize_handedness("left") == "Left"
    assert normalize_handedness("RIGHT") == "Right"
    assert normalize_handedness("other") is None
    assert normalize_handedness(None) is None

    client = TestClient(app)
    pts = _create_synthetic_hand()
    pts[INDEX_MCP] = [0.40, 0.60]
    pts[PINKY_MCP] = [0.60, 0.60]
    pts[THUMB_TIP] = [0.45, 0.42]
    pts[INDEX_TIP] = [0.46, 0.42]
    pts[MIDDLE_PIP] = [0.50, 0.50]
    pts[MIDDLE_TIP] = [0.50, 0.25]
    pts[RING_PIP] = [0.55, 0.50]
    pts[RING_TIP] = [0.55, 0.26]
    pts[PINKY_PIP] = [0.60, 0.52]
    pts[PINKY_TIP] = [0.60, 0.28]

    # When min_confidence is higher than OK score, ui_action is gated to "none"
    res = client.post(
        "/detect/gesture",
        json={
            "landmarks": [{"x": pt[0], "y": pt[1]} for pt in pts],
            "handedness": "left",
            "min_confidence": 0.99,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["handedness"] == "Left"
    assert body["ui_action"] == "none"
    assert body["allowlisted"] is True
    assert body["ignored_reason"] == "low_confidence"



