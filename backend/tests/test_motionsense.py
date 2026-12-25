"""Focused tests for MotionSense geometry, wave/raised-hand detection, API status, and voice routing."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.agent.jarvis import JarvisAgent
from backend.app.main import app
from backend.app.vision.motionsense import (
    MotionGestureDetector,
    calculate_angle,
    is_point_above,
    normalized_to_pixel,
)

client = TestClient(app)


def _blank_pose() -> list[tuple[float, float, float]]:
    return [(0.5, 0.7, 0.9) for _ in range(33)]


def test_motion_math_helpers() -> None:
    assert normalized_to_pixel(0.5, 0.25, 640, 480) == (320, 120)
    assert round(calculate_angle((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)), 1) == 90.0
    assert calculate_angle((0.0, 0.0), (0.0, 0.0), (1.0, 0.0)) == 0.0
    assert is_point_above((0.5, 0.2), (0.5, 0.5)) is True
    assert is_point_above((0.5, 0.6), (0.5, 0.5)) is False


def test_hand_raised_and_wave_detection_both_arms() -> None:
    det = MotionGestureDetector(history_length=8, min_delta=2.0)

    # Neutral pose -> None
    p = _blank_pose()
    p[11] = (0.4, 0.5, 0.9)  # left shoulder
    p[12] = (0.6, 0.5, 0.9)  # right shoulder
    p[15] = (0.4, 0.8, 0.9)  # left wrist below
    p[16] = (0.6, 0.8, 0.9)  # right wrist below
    assert det.detect(p) is None

    # Raised right wrist without waving -> Hand Raised
    p[16] = (0.6, 0.2, 0.9)
    assert det.detect(p) == "Hand Raised"

    # Left-right-left waving pattern on raised right wrist -> Wave Detected
    xs = [100.0, 120.0, 95.0, 125.0, 90.0, 120.0, 95.0, 125.0]
    last = None
    for x in xs:
        p[16] = (x, 0.2, 0.9)
        last = det.detect(p)
    assert last == "Wave Detected"

    # Elbow angles helper
    p[13] = (0.4, 0.65, 0.9)
    angles = det.get_elbow_angles(p)
    assert angles["left_elbow_deg"] is not None
    assert angles["right_elbow_deg"] is not None


def test_motionsense_status_endpoint() -> None:
    res = client.get("/vision/motionsense/status")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["palette"]["bone_glow"] == "#00ffff"
    assert body["palette"]["joint_glow"] == "#ff00c8"
    assert "pose_landmarker" in body["components"]
    assert "hand_landmarker" in body["components"]


def test_jarvis_routes_motionsense_voice_commands() -> None:
    agent = JarvisAgent()
    on_resp = agent.process_command("show neon skeleton")
    assert on_resp.action is not None
    assert on_resp.action.tool == "set_motionsense"
    assert on_resp.action.parameters["enabled"] is True

    off_resp = agent.process_command("hide skeleton")
    assert off_resp.action is not None
    assert off_resp.action.tool == "set_motionsense"
    assert off_resp.action.parameters["enabled"] is False
