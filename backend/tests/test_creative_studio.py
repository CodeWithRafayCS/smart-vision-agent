"""Focused tests for Creative Studio modes (Air Strings, Air Scribbles, Cat's Cradle, X-Ray Mirror)."""

from __future__ import annotations

from backend.app.agent.jarvis import JarvisAgent
from backend.app.agent.tools import ALLOWED_ASSISTANT_TOOLS, ToolValidator


def test_studio_experience_tool_is_allowlisted() -> None:
    assert "set_studio_experience" in ALLOWED_ASSISTANT_TOOLS
    assert ToolValidator.is_allowed_tool("set_studio_experience") is True


def test_jarvis_routes_creative_studio_and_xray_commands() -> None:
    agent = JarvisAgent()

    cases = (
        ("open air strings", "air_strings"),
        ("start air scribbles", "air_scribbles"),
        ("open cat's cradle", "cats_cradle"),
        ("open x-ray mirror", "xray_mirror"),
        ("close x-ray", "none"),
        ("stop air strings", "none"),
    )
    for phrase, expected in cases:
        res = agent.process_command(phrase)
        assert res.action is not None, f"Expected action for {phrase}"
        assert res.action.tool == "set_studio_experience"
        assert res.action.parameters["experience"] == expected
