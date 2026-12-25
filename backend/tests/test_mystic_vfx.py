"""Focused tests for Unified Mystic VFX Engine JARVIS voice routing and allowlist."""

from __future__ import annotations

from backend.app.agent.jarvis import JarvisAgent
from backend.app.agent.tools import ALLOWED_ASSISTANT_TOOLS, ToolValidator


def test_mystic_tools_are_allowlisted() -> None:
    for tool_name in (
        "set_mystic_mode",
        "cast_mystic_spell",
        "set_mystic_element",
        "clear_mystic_spells",
    ):
        assert tool_name in ALLOWED_ASSISTANT_TOOLS
        assert ToolValidator.is_allowed_tool(tool_name) is True


def test_jarvis_routes_all_required_mystic_voice_commands() -> None:
    agent = JarvisAgent()

    # 1. "JARVIS, activate mystic mode."
    r1 = agent.process_command("JARVIS, activate mystic mode.")
    assert r1.action is not None
    assert r1.action.tool == "set_mystic_mode"
    assert r1.action.parameters["enabled"] is True

    # 2. "Summon the energy shield."
    r2 = agent.process_command("Summon the energy shield.")
    assert r2.action is not None
    assert r2.action.tool == "cast_mystic_spell"
    assert r2.action.parameters["spell"] == "shield"

    # 3. "Switch to ice."
    r3 = agent.process_command("Switch to ice.")
    assert r3.action is not None
    assert r3.action.tool == "set_mystic_element"
    assert r3.action.parameters["element"] == "ice"

    # 4. "Charge energy."
    r4 = agent.process_command("Charge energy.")
    assert r4.action is not None
    assert r4.action.tool == "cast_mystic_spell"
    assert r4.action.parameters["spell"] == "energy_core"

    # 5. "Open portal."
    r5 = agent.process_command("Open portal.")
    assert r5.action is not None
    assert r5.action.tool == "cast_mystic_spell"
    assert r5.action.parameters["spell"] == "portal"

    # 6. "Deactivate all spells."
    r6 = agent.process_command("Deactivate all spells.")
    assert r6.action is not None
    assert r6.action.tool == "clear_mystic_spells"

    # 7. "Activate lightning."
    r7 = agent.process_command("Activate lightning.")
    assert r7.action is not None
    assert r7.action.tool == "cast_mystic_spell"
    assert r7.action.parameters["spell"] == "lightning"


def test_jarvis_routes_additional_spells_and_compound_command() -> None:
    agent = JarvisAgent()

    r_compound = agent.process_command("activate mystic mode and switch to fire and open portal")
    assert r_compound.actions is not None
    tools = [a.tool for a in r_compound.actions]
    assert tools == ["set_mystic_mode", "set_mystic_element", "cast_mystic_spell"]
    assert r_compound.actions[1].parameters["element"] == "fire"
    assert r_compound.actions[2].parameters["spell"] == "portal"

    for phrase, expected_spell in (
        ("show mandala", "mandala"),
        ("fire energy beam", "energy_beam"),
        ("activate repulsor", "repulsor"),
        ("deploy energy web", "web"),
        ("open rune carousel", "carousel"),
        ("show cube assembly", "assembly"),
    ):
        res = agent.process_command(phrase)
        assert res.action is not None, f"Expected action for {phrase}"
        assert res.action.tool == "cast_mystic_spell"
        assert res.action.parameters["spell"] == expected_spell


def test_jarvis_deactivate_mystic_mode() -> None:
    agent = JarvisAgent()
    res = agent.process_command("turn off mystic mode")
    assert res.action is not None
    assert res.action.tool == "set_mystic_mode"
    assert res.action.parameters["enabled"] is False
