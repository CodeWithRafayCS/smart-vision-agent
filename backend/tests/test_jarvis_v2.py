"""Focused tests for Phase 16 JARVIS 2.0 NLU, follow-up context, multi-step workflows, and safety."""

from __future__ import annotations

import time
from backend.app.agent.jarvis import JarvisAgent, JarvisSessionManager
from backend.app.agent.tools import MAX_WORKFLOW_STEPS, ToolValidator
from backend.app.vision.object_detection.memory import VisualMemoryManager, visual_memory_manager


def test_tool_allowlist_rejects_unsafe_or_unknown_tools() -> None:
    assert ToolValidator.is_allowed_tool("set_filter") is True
    assert ToolValidator.is_allowed_tool("reset_session") is True
    assert ToolValidator.is_allowed_tool("execute_shell") is False
    assert ToolValidator.is_allowed_tool("delete_file") is False
    assert ToolValidator.is_allowed_tool(None) is False


def test_gesture_help_is_informational_and_never_mutates_mode() -> None:
    agent = JarvisAgent()
    resp = agent.process_command("What gestures can I use?")
    assert resp.action is None
    assert resp.action_executed is False
    assert "Open Palm" in resp.speech
    assert resp.context.get("topic") == "gesture"


def test_clarification_on_ambiguous_followup_without_context() -> None:
    agent = JarvisAgent()
    resp = agent.process_command("Tell me more about it")
    assert resp.action is None
    assert resp.action_executed is False
    assert resp.context.get("clarification_needed") is True


def test_contextual_followup_uses_fresh_document_snapshot_and_expires_cleanly() -> None:
    sid = "p16-doc-followup"
    visual_memory_manager.clear_session(sid)
    mgr = JarvisSessionManager()

    # Seed fresh document snapshot
    visual_memory_manager.record_document_snapshot(
        sid,
        {
            "status": "ok",
            "raw_text": "ACME RECEIPT\nTotal: $19.50\nDate: 12/23/2026",
            "normalized_text": "ACME RECEIPT\nTotal: $19.50\nDate: 12/23/2026",
            "lines": [],
            "paragraphs": [],
            "classification": {
                "type": "receipt",
                "display_name": "Receipt / Invoice",
                "confidence": "high",
                "indicators": ["total_amount_present"],
            },
            "key_info": {
                "headings": ["ACME RECEIPT"],
                "dates": ["12/23/2026"],
                "amounts": ["$19.50"],
                "total_amount": "$19.50",
                "emails": [],
                "phones": [],
                "key_values": [{"label": "Total", "value": "$19.50"}],
            },
            "summary": "Appears to be a Receipt / Invoice with total $19.50.",
            "unreadable_notes": [],
            "interpretation_is_inferred": True,
        },
    )

    # First question establishes document topic
    r1 = mgr.process_command(sid, "What is this document about?")
    assert r1.context.get("topic") == "document"
    assert r1.context.get("source") == "reused_cache"

    # Follow-up resolves against fresh document snapshot
    r2 = mgr.process_command(sid, "Summarize it")
    assert r2.action is not None
    assert r2.action.tool == "answer_document_intelligence"
    assert r2.context.get("source") == "reused_cache"

    # Another isolated session has no document context
    r_other = mgr.process_command("p16-other-session", "Summarize it")
    assert r_other.action is None
    assert r_other.context.get("clarification_needed") is True

    # Reset clears session history and visual memory cleanly
    r_reset = mgr.process_command(sid, "Reset conversation")
    assert r_reset.action is not None
    assert r_reset.action.tool == "reset_session"
    assert r_reset.context.get("session_reset") is True
    assert visual_memory_manager.get_document_snapshot(sid) is None

    # After reset, follow-up asks for clarification instead of leaking old context
    r_after = mgr.process_command(sid, "Tell me more")
    assert r_after.context.get("clarification_needed") is True


def test_spatial_region_reference_and_honest_missing_feedback() -> None:
    sid = "p16-spatial"
    visual_memory_manager.clear_session(sid)
    mgr = JarvisSessionManager()

    # Empty tracking -> honest clarification, never invents an observation
    r_empty = mgr.process_command(sid, "What object is on the left?")
    assert r_empty.context.get("clarification_needed") is True

    # Record tracked object on left side
    visual_memory_manager.update_session(
        sid,
        detections=[
            {
                "label": "person",
                "confidence": 0.91,
                "box": {"x1": 0.1, "y1": 0.2, "x2": 0.3, "y2": 0.8},
            }
        ],
    )

    r_left = mgr.process_command(sid, "Who is the person on the left?")
    assert "person" in r_left.speech.lower()
    assert "91%" in r_left.speech
    assert r_left.context.get("source") == "observed_now"

    r_right = mgr.process_command(sid, "What object is on the right?")
    assert "don't currently see" in r_right.speech.lower()
    visual_memory_manager.clear_session(sid)


def test_multistep_workflow_planning_dedup_limits_and_timeout() -> None:
    sid = "p16-workflow"
    visual_memory_manager.clear_session(sid)
    agent = JarvisAgent()

    # Compound request combining scene + OCR plans bounded deduplicated workflow
    resp = agent.process_command(
        "Describe the scene and read text",
        session_id=sid,
    )
    assert resp.action_executed is True
    assert resp.actions is not None
    assert len(resp.actions) == 2
    assert len(resp.actions) <= MAX_WORKFLOW_STEPS
    tools = [a.tool for a in resp.actions]
    assert "describe_scene" in tools
    assert "extract_text" in tools
    assert len(tools) == len(set(tools))

    # Pre-expired deadline stops workflow cleanly and flags timed_out
    ent = agent._extract_entities("describe the scene and read text", "classic_black")
    timed = agent._plan_vision_workflow(
        "describe the scene and read text",
        "Describe the scene and read text",
        ent,
        sid,
        deadline=time.monotonic() - 1.0,
    )
    assert timed is None


def test_history_items_are_bounded_against_large_document_text() -> None:
    agent = JarvisAgent()
    huge_text = "word " * 500
    agent.process_command(huge_text)
    assert all(len(msg.content) <= 240 for msg in agent.history)
    assert len(agent.history) <= 20


def test_open_and_close_camera_voice_commands() -> None:
    agent = JarvisAgent()

    open_resp = agent.process_command("open camera")
    assert open_resp.action_executed is True
    assert open_resp.action is not None
    assert open_resp.action.tool == "open_camera"

    close_resp = agent.process_command("close camera")
    assert close_resp.action_executed is True
    assert close_resp.action is not None
    assert close_resp.action.tool == "close_camera"

    compound_resp = agent.process_command("open camera and put on cowboy hat")
    assert compound_resp.action_executed is True
    assert compound_resp.actions is not None
    assert [a.tool for a in compound_resp.actions] == ["open_camera", "set_filter"]
    assert compound_resp.actions[1].parameters["filter_id"] == "cowboy_hat"

    conflict_resp = agent.process_command("open and close camera")
    assert conflict_resp.action is None
    assert conflict_resp.action_executed is False


def test_natural_live_camera_questions_route_locally() -> None:
    agent = JarvisAgent()
    for phrase in ("can you see me?", "do you see me", "look at me", "what am I wearing?", "tell me what you see"):
        resp = agent.process_command(phrase)
        assert resp.action is not None, f"Expected local vision tool for: {phrase}"
        assert resp.action.tool in {"identify_object", "describe_scene"}, f"Unexpected tool for {phrase}: {resp.action.tool}"
        assert resp.context.get("source") != "cloud_reasoning"
