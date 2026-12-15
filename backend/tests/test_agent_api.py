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


def test_agent_tts_endpoint():
    """Verify POST /agent/tts synthesizes non-empty WAV audio on Windows."""
    res = client.post("/agent/tts", json={"text": "Putting on your glasses.", "rate": 1.0})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["mime_type"] == "audio/wav"
    assert len(data["audio_base64"]) > 1000

