"""Unit tests for Jarvis Voice Assistant Commands & Tools."""

from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_command_moustache():
    res = client.post("/agent/command", json={"text": "Put a moustache on my face."})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "set_filter"
    assert data["action"]["parameters"]["filter_id"] == "mustache_3d"
    assert "moustache" in data["speech"].lower()


def test_command_remove_filter():
    res = client.post("/agent/command", json={"text": "Remove the filter."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "remove_filter"
    assert data["action"]["parameters"]["filter_id"] == "none"


def test_command_sunglasses():
    res = client.post("/agent/command", json={"text": "Apply sunglasses."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["parameters"]["filter_id"] in ["glasses3d", "free_sunglasses"]


def test_command_cat_filter_clarification():
    res = client.post("/agent/command", json={"text": "Switch to a cat filter."})
    assert res.status_code == 200
    data = res.json()
    # Cat filter is not installed; assistant clarifies available animal ears
    assert data["action_executed"] is False
    assert "bunny" in data["speech"].lower() or "werewolf" in data["speech"].lower()


def test_command_make_glasses_bigger():
    res = client.post(
        "/agent/command",
        json={"text": "Make my glasses bigger.", "current_filter": "glasses3d", "current_scale": 1.0},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "change_filter_scale"
    assert data["action"]["parameters"]["scale"] > 1.0


def test_command_move_moustache_down():
    res = client.post(
        "/agent/command",
        json={"text": "Move the moustache down a little.", "current_filter": "mustache_3d"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "change_filter_position"
    assert data["action"]["parameters"]["heightOffset"] < 0


def test_command_body_tracking():
    res = client.post("/agent/command", json={"text": "Turn on body tracking."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["parameters"]["mode"] == "body"


def test_command_what_am_i_holding():
    res = client.post("/agent/command", json={"text": "What am I holding?"})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "identify_object"


def test_command_short_glasses():
    """Acceptance Test 1: Short command 'Glasses.'"""
    res = client.post("/agent/command", json={"text": "Glasses."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "set_filter"
    assert data["action"]["parameters"]["filter_id"] == "glasses3d"
    assert "glasses" in data["speech"].lower()


def test_command_short_hat():
    """Acceptance Test 2: Short command 'Hat.'"""
    res = client.post("/agent/command", json={"text": "Hat."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "set_filter"
    assert data["action"]["parameters"]["filter_id"] in ["hat", "cowboy_hat"]
    assert "hat" in data["speech"].lower()


def test_command_contextual_make_them_bigger():
    """Acceptance Test 4: Contextual adjustment 'Make them bigger'"""
    res = client.post(
        "/agent/command",
        json={"text": "Make them bigger.", "current_filter": "glasses3d", "current_scale": 1.0},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "change_filter_scale"
    assert data["action"]["parameters"]["scale"] > 1.0


def test_command_stop_talking():
    """Acceptance Test 6: Stop speaking 'Stop talking.'"""
    res = client.post("/agent/command", json={"text": "Stop talking."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "stop_speech"


def test_command_unavailable_filter_failure_explanation():
    """Acceptance Test 7: Unavailable filter natural explanation"""
    res = client.post("/agent/command", json={"text": "Put on an astronaut helmet."})
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is False
    assert data["action"] is None
    assert "couldn't find that filter" in data["speech"].lower()


def test_command_different_glasses_cycles_variants():
    """Asking for different glasses switches away from the currently active glasses."""
    res1 = client.post(
        "/agent/command",
        json={"text": "Apply different glasses.", "current_filter": "glasses3d"},
    )
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["action_executed"] is True
    assert d1["action"]["tool"] == "set_filter"
    assert d1["action"]["parameters"]["filter_id"] != "glasses3d"
    assert d1["action"]["parameters"]["filter_id"] in ["free_sunglasses", "glasses", "animatronic_eyes"]

    # Asking again switches to yet another glasses variant
    first_next = d1["action"]["parameters"]["filter_id"]
    res2 = client.post(
        "/agent/command",
        json={"text": "Try another pair of glasses.", "current_filter": first_next},
    )
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["action_executed"] is True
    assert d2["action"]["parameters"]["filter_id"] != first_next


def test_command_different_hat_cycles_variants():
    """Asking for a different hat switches between Top Hat, Cowboy Hat, Cap, Beret, Crown, 2D Fedora."""
    seen = set()
    cur = "hat"
    for prompt in ["Apply a different hat", "Switch hat", "Try another hat", "Change hat"]:
        res = client.post("/agent/command", json={"text": prompt, "current_filter": cur})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is True
        assert data["action"]["tool"] == "set_filter"
        next_id = data["action"]["parameters"]["filter_id"]
        assert next_id != cur
        seen.add(next_id)
        cur = next_id
    assert len(seen) >= 4


def test_command_specific_variants_and_styles():
    """Explicitly named variants (military beret, skynd mask, animatronic eyes, gold glasses) resolve accurately."""
    cases = [
        ("Put on the military beret", "set_filter", "filter_id", "military_hat"),
        ("Apply the skynd mask", "set_filter", "filter_id", "skynd_mask"),
        ("Wear cyber animatronic eyes", "set_filter", "filter_id", "animatronic_eyes"),
        ("Put on 2d fedora hat", "set_filter", "filter_id", "hat_2d"),
        ("Apply gold glasses", "set_filter", "style", "gold_luxury"),
    ]
    for text, expected_tool, param_key, expected_val in cases:
        res = client.post("/agent/command", json={"text": text})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is True
        assert data["action"]["tool"] == expected_tool
        assert data["action"]["parameters"][param_key] == expected_val


def test_command_generic_different_stays_aware_of_current_filter():
    """Generic 'try something different' never re-applies the active filter."""
    res = client.post(
        "/agent/command",
        json={"text": "Apply something different", "current_filter": "cowboy_hat"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["action_executed"] is True
    assert data["action"]["tool"] == "set_filter"
    assert data["action"]["parameters"]["filter_id"] != "cowboy_hat"


def test_command_what_do_you_see_triggers_visual_identification():
    """Natural visual questions trigger identify_object with the user's prompt."""
    for phrase in ["What do you see?", "What's in my hand?", "Recognize this object", "What color is this?"]:
        res = client.post("/agent/command", json={"text": phrase})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is True
        assert data["action"]["tool"] == "identify_object"
        assert data["action"]["parameters"]["prompt"] == phrase


def test_agent_tts_endpoint(monkeypatch):
    """Verify POST /agent/tts synthesizes non-empty audio (mocking ElevenLabs to avoid credit usage)."""
    from backend.app.voice.elevenlabs_tts import ElevenLabsTTSService

    monkeypatch.setattr(ElevenLabsTTSService, "is_available", lambda self: False)
    res = client.post("/agent/tts", json={"text": "Putting on your glasses.", "rate": 1.0})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["mime_type"] == "audio/wav"
    assert len(data["audio_base64"]) > 1000


def test_session_isolation_between_clients():
    """Verify independent session_id contexts never overwrite each other's state."""
    from backend.app.agent.jarvis import jarvis_session_manager

    jarvis_session_manager.reset()

    # Session A establishes 'hats' category context
    r_a1 = client.post(
        "/agent/command",
        json={"text": "Put on a cowboy hat", "session_id": "browser-tab-a"},
    )
    assert r_a1.status_code == 200
    assert r_a1.json()["session_id"] == "browser-tab-a"

    # Session B establishes 'glasses' category context
    r_b1 = client.post(
        "/agent/command",
        json={"text": "Apply glasses", "session_id": "browser-tab-b"},
    )
    assert r_b1.status_code == 200
    assert r_b1.json()["session_id"] == "browser-tab-b"

    # Session A asks generically without current_filter -> remembers Session A's 'hats' category, not B's 'glasses'
    r_a2 = client.post(
        "/agent/command",
        json={"text": "Try another", "session_id": "browser-tab-a", "current_filter": "none"},
    )
    assert r_a2.status_code == 200
    assert r_a2.json()["action"]["parameters"]["filter_id"] in {
        "hat",
        "cowboy_hat",
        "cap",
        "military_hat",
        "kings_crown",
        "hat_2d",
    }

    # Session B remembers 'glasses', not A's 'hats'
    r_b2 = client.post(
        "/agent/command",
        json={"text": "Try another", "session_id": "browser-tab-b", "current_filter": "none"},
    )
    assert r_b2.status_code == 200
    assert r_b2.json()["action"]["parameters"]["filter_id"] in {
        "glasses3d",
        "free_sunglasses",
        "glasses",
        "animatronic_eyes",
    }


def test_session_manager_lru_bound_and_ttl_cleanup():
    """Verify JarvisSessionManager bounds session count and prunes expired sessions."""
    from backend.app.agent.jarvis import JarvisSessionManager

    mgr = JarvisSessionManager(max_sessions=2, ttl_seconds=60)
    mgr.process_command("s1", "Put on a cowboy hat")
    mgr.process_command("s2", "Put on glasses")
    assert mgr.session_count() == 2

    # Adding s3 evicts LRU session s1
    mgr.process_command("s3", "Put on a crown")
    assert mgr.session_count() == 2
    assert "s1" not in mgr._sessions

    # Force expiry on s2 and verify cleanup
    mgr._sessions["s2"].last_accessed -= 120.0
    assert mgr.session_count() == 1
    assert "s2" not in mgr._sessions


def test_command_depth_adjustment_and_scale_bounds():
    """Verify forward/back commands propagate depthOffset and scale clamps to [0.5, 2.5]."""
    fwd = client.post("/agent/command", json={"text": "Move it forward", "current_filter": "glasses3d"})
    assert fwd.status_code == 200
    fdata = fwd.json()
    assert fdata["action_executed"] is True
    assert fdata["action"]["tool"] == "change_filter_position"
    assert fdata["action"]["parameters"]["depthOffset"] > 0

    back = client.post("/agent/command", json={"text": "Push back", "current_filter": "glasses3d"})
    assert back.status_code == 200
    bdata = back.json()
    assert bdata["action_executed"] is True
    assert bdata["action"]["tool"] == "change_filter_position"
    assert bdata["action"]["parameters"]["depthOffset"] < 0

    shrink = client.post(
        "/agent/command",
        json={"text": "Make it smaller", "current_filter": "glasses3d", "current_scale": 0.55},
    )
    assert shrink.status_code == 200
    assert shrink.json()["action"]["parameters"]["scale"] == 0.5


def test_queries_do_not_trigger_accidental_filter_actions():
    """Informational questions about eyewear/hats/filters must never apply a filter."""
    for query in [
        "Which sunglasses do you have?",
        "What headwear options are available?",
        "Do you have a cat filter?",
        "List available filters",
    ]:
        res = client.post("/agent/command", json={"text": query, "session_id": "query-test"})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is False
        assert data["action"] is None
        assert data["actions"] == []


def test_conflicting_intents_require_clarification():
    """Contradictory intents in the same request return safe clarification without mutating state."""
    conflicts = [
        "Make my glasses bigger and smaller",
        "Move it up and down",
        "Move it forward and back",
        "Put on cowboy hat and baseball cap",
        "Turn on body tracking and object detection",
        "Put on glasses and remove filter",
    ]
    for cmd in conflicts:
        res = client.post("/agent/command", json={"text": cmd, "session_id": "conflict-test"})
        assert res.status_code == 200, cmd
        data = res.json()
        assert data["action_executed"] is False, cmd
        assert data["action"] is None, cmd


def test_compound_commands_and_unsupported_phrases():
    """Compatible compound intents resolve deterministically; unsupported phrases stay safe."""
    # Compound filter + scale
    r1 = client.post(
        "/agent/command",
        json={"text": "Put on cowboy hat and make it bigger", "current_scale": 1.0, "session_id": "comp-1"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["action_executed"] is True
    assert len(d1["actions"]) == 2
    assert d1["actions"][0]["tool"] == "set_filter"
    assert d1["actions"][0]["parameters"]["filter_id"] == "cowboy_hat"
    assert d1["actions"][1]["tool"] == "change_filter_scale"
    assert d1["actions"][1]["parameters"]["scale"] == 1.15

    # Compound multi-axis position (height + depth)
    r2 = client.post(
        "/agent/command",
        json={"text": "Move it up and forward", "current_filter": "glasses3d", "session_id": "comp-2"},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["action_executed"] is True
    assert d2["action"]["tool"] == "change_filter_position"
    assert d2["action"]["parameters"]["heightOffset"] > 0
    assert d2["action"]["parameters"]["depthOffset"] > 0

    # Sequential removal superseded by new filter replacement
    r3 = client.post(
        "/agent/command",
        json={"text": "Remove the current filter and apply a crown", "session_id": "comp-3"},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["action_executed"] is True
    assert d3["action"]["tool"] == "set_filter"
    assert d3["action"]["parameters"]["filter_id"] == "kings_crown"

    # Unsupported / ambiguous phrase
    r4 = client.post("/agent/command", json={"text": "Fly to the moon", "session_id": "ambig-1"})
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["action_executed"] is False
    assert d4["action"] is None


def test_agent_scale_upper_clamp_and_empty_input():
    """Verify upper scale bound (2.5) and empty command/TTS validation errors."""
    r_up = client.post(
        "/agent/command",
        json={"text": "Make it bigger", "current_filter": "glasses3d", "current_scale": 2.45},
    )
    assert r_up.status_code == 200
    assert r_up.json()["action"]["parameters"]["scale"] == 2.5

    r_empty = client.post("/agent/command", json={"text": "   ", "session_id": "empty-test"})
    assert r_empty.status_code == 200
    assert r_empty.json()["action_executed"] is False

    r_tts_empty = client.post("/agent/tts", json={"text": "   ", "rate": 1.0})
    assert r_tts_empty.status_code == 400


def test_jarvis_distinguishes_ocr_scene_and_object_queries():
    """Verify JARVIS routes OCR, Scene, and Object inspection phrases to distinct tools."""
    for ocr_phrase in ["Read this text", "What does it say?", "Run OCR on this label"]:
        res = client.post("/agent/command", json={"text": ocr_phrase, "session_id": "route-ocr"})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is True
        assert data["action"]["tool"] == "extract_text", ocr_phrase

    for scene_phrase in ["Describe the scene", "Analyze the scene around me", "Explain the spatial layout"]:
        res = client.post("/agent/command", json={"text": scene_phrase, "session_id": "route-scene"})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is True
        assert data["action"]["tool"] == "describe_scene", scene_phrase

    for obj_phrase in ["What am I holding?", "Identify this object", "What color is this?"]:
        res = client.post("/agent/command", json={"text": obj_phrase, "session_id": "route-obj"})
        assert res.status_code == 200
        data = res.json()
        assert data["action_executed"] is True
        assert data["action"]["tool"] == "identify_object", obj_phrase


import sys
import pytest


@pytest.mark.integration
def test_integration_agent_tts_real_windows_sapi(monkeypatch: pytest.MonkeyPatch):
    """Integration: exercise real Windows System.Speech WAV synthesis isolated from ElevenLabs .env."""
    if sys.platform != "win32":
        pytest.skip("Windows SAPI TTS requires win32 host.")
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "elevenlabs_enabled", False)
    monkeypatch.setattr(settings, "elevenlabs_api_key", "")

    res = client.post("/agent/tts", json={"text": "Systems online.", "rate": 1.0})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["mime_type"] == "audio/wav"
    assert len(data["audio_base64"]) > 1000





