"""Focused tests for AI Vision Control Center status API and JARVIS voice commands."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.agent.jarvis import JarvisAgent
from backend.app.main import app

client = TestClient(app)


def test_control_center_status_endpoint() -> None:
    res = client.get("/vision/control-center/status")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["frames_saved_to_server_disk"] is False
    assert body["storage_mode"] == "browser_download_only"
    assert len(body["brush_palette"]) >= 4
    for key in ("air_drawing", "screenshots", "video_recording"):
        assert key in body["features"]


def test_jarvis_routes_control_center_voice_commands() -> None:
    agent = JarvisAgent()

    on_draw = agent.process_command("start air drawing")
    assert on_draw.action is not None
    assert on_draw.action.tool == "set_air_drawing"
    assert on_draw.action.parameters["enabled"] is True

    off_draw = agent.process_command("stop drawing")
    assert off_draw.action is not None
    assert off_draw.action.tool == "set_air_drawing"
    assert off_draw.action.parameters["enabled"] is False

    clr = agent.process_command("clear drawing")
    assert clr.action is not None and clr.action.tool == "clear_drawing"

    undo = agent.process_command("undo stroke")
    assert undo.action is not None and undo.action.tool == "undo_drawing"

    color = agent.process_command("change brush color")
    assert color.action is not None and color.action.tool == "next_brush_color"

    shot = agent.process_command("take a screenshot")
    assert shot.action is not None and shot.action.tool == "take_screenshot"

    rec_on = agent.process_command("start recording")
    assert rec_on.action is not None
    assert rec_on.action.tool == "set_recording"
    assert rec_on.action.parameters["enabled"] is True

    rec_off = agent.process_command("stop recording")
    assert rec_off.action is not None
    assert rec_off.action.tool == "set_recording"
    assert rec_off.action.parameters["enabled"] is False
