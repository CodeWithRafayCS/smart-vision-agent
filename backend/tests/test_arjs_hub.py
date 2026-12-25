"""Focused tests for AR.js local asset hub, geospatial math, API status, and voice routing."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.agent.jarvis import JarvisAgent
from backend.app.main import app
from backend.app.vision.arjs_hub import (
    arjs_status,
    calculate_bearing_degrees,
    haversine_distance_meters,
)

client = TestClient(app)


def test_geospatial_helpers() -> None:
    assert haversine_distance_meters(0.0, 0.0, 0.0, 0.0) == 0.0
    # ~111.19 km per degree of latitude
    d = haversine_distance_meters(33.0, 73.0, 34.0, 73.0)
    assert 110_000 < d < 112_500
    # Due north bearing ~ 0 deg, due east ~ 90 deg
    assert calculate_bearing_degrees(0.0, 0.0, 1.0, 0.0) < 1.0
    assert 89.0 < calculate_bearing_degrees(0.0, 0.0, 0.0, 1.0) < 91.0


def test_arjs_status_endpoint_and_local_assets() -> None:
    status = arjs_status()
    assert status["version"] == "3.4.8"
    assert status["capabilities"]["marker_tracking"] is True
    assert status["capabilities"]["nft_image_tracking"] is True
    assert status["capabilities"]["location_based_ar"] is True

    res = client.get("/vision/arjs/status")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["assets"]["marker_hiro_pattern"]["available"] is True
    assert body["assets"]["marker_kanji_pattern"]["available"] is True
    assert body["assets"]["camera_calibration"]["available"] is True


def test_jarvis_routes_location_ar_voice_commands() -> None:
    agent = JarvisAgent()
    on_resp = agent.process_command("start location ar")
    assert on_resp.action is not None
    assert on_resp.action.tool == "set_location_ar"
    assert on_resp.action.parameters["enabled"] is True

    off_resp = agent.process_command("hide ar compass")
    assert off_resp.action is not None
    assert off_resp.action.tool == "set_location_ar"
    assert off_resp.action.parameters["enabled"] is False
