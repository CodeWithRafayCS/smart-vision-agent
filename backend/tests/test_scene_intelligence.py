"""Phase 12 tests for unified Scene Intelligence, activity hypotheses, temporal comparison, and JARVIS reuse."""

from __future__ import annotations

import base64
import io
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app.main import app
from backend.app.vision.object_detection import detector as det_mod
from backend.app.vision.object_detection.memory import visual_memory_manager
from backend.app.vision.understanding import ocr as ocr_mod
from backend.app.vision.understanding.scene_intelligence import (
    answer_scene_question,
    compare_scene_snapshots,
    infer_scene_activity,
)
from backend.tests.conftest import FakeBox, FakeYOLOResult


def _obj(label: str, conf: float, x1: float, y1: float, x2: float, y2: float, region: str, tid: int | None = None) -> dict:
    return {
        "label": label,
        "confidence": conf,
        "region": region,
        "track_id": tid,
        "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _make_b64_png(color=(120, 130, 140)) -> str:
    img = Image.new("RGB", (160, 120), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_infer_scene_activity_rules_and_honesty():
    work = infer_scene_activity(
        [
            _obj("laptop", 0.92, 0.2, 0.3, 0.6, 0.7, "middle-center"),
            _obj("keyboard", 0.88, 0.2, 0.7, 0.6, 0.9, "bottom-center"),
        ]
    )
    assert work["label"] == "computer_workstation"
    assert work["is_inferred"] is True
    assert "inferred" in work["hypothesis"].lower()

    study = infer_scene_activity(
        [
            _obj("book", 0.90, 0.1, 0.4, 0.4, 0.7, "middle-left"),
            _obj("cup", 0.85, 0.5, 0.5, 0.7, 0.7, "middle-center"),
        ]
    )
    assert study["label"] == "reading_or_study"

    # Low-confidence / empty -> insufficient evidence (never invents activity)
    empty = infer_scene_activity([])
    assert empty["certainty"] == "insufficient"

    person_only = infer_scene_activity([_obj("person", 0.94, 0.2, 0.1, 0.8, 0.9, "middle-center")])
    assert person_only["label"] == "unspecified_presence"
    assert person_only["certainty"] == "insufficient"


def test_temporal_scene_comparison_and_camera_motion_guard():
    first = compare_scene_snapshots([_obj("book", 0.9, 0.2, 0.4, 0.4, 0.7, "middle-left")], None)
    assert first["has_previous"] is False
    assert first["changed"] is False

    prev = {
        "objects": [
            _obj("book", 0.9, 0.15, 0.35, 0.35, 0.65, "middle-left", tid=1),
            _obj("cup", 0.88, 0.70, 0.40, 0.85, 0.70, "middle-right", tid=2),
        ]
    }
    cur = [
        _obj("book", 0.92, 0.55, 0.35, 0.75, 0.65, "middle-right", tid=1),  # repositioned
        _obj("bottle", 0.85, 0.10, 0.35, 0.25, 0.70, "middle-left", tid=3),  # newly detected
        _obj("scissors", 0.25, 0.40, 0.40, 0.50, 0.60, "middle-center"),     # excluded low-conf
    ]
    diff = compare_scene_snapshots(cur, prev, camera_motion_detected=False)
    assert diff["has_previous"] is True
    assert diff["changed"] is True
    assert [x["label"] for x in diff["newly_detected"]] == ["bottle"]
    assert [x["label"] for x in diff["missing"]] == ["cup"]
    assert [x["label"] for x in diff["repositioned"]] == ["book"]
    assert diff["uncertain_count"] == 1

    # Camera motion suppresses definite change claims
    unstable = compare_scene_snapshots(cur, prev, camera_motion_detected=True)
    assert unstable["uncertain_due_to_camera_motion"] is True
    assert unstable["changed"] is False
    assert unstable["repositioned"] == []
    assert "camera motion" in unstable["summary"].lower()


def test_scene_endpoint_session_comparison_and_jarvis_cache_reuse(monkeypatch: pytest.MonkeyPatch):
    frames = iter(
        [
            # Snapshot 1: laptop + keyboard (desk work)
            [
                FakeBox(63, 0.92, [20.0, 40.0, 80.0, 90.0]),
                FakeBox(66, 0.88, [25.0, 80.0, 85.0, 110.0]),
            ],
            # Snapshot 2: laptop stays, keyboard gone, bottle newly added
            [
                FakeBox(63, 0.93, [20.0, 40.0, 80.0, 90.0]),
                FakeBox(39, 0.89, [105.0, 35.0, 135.0, 95.0]),
            ],
        ]
    )

    class SceneSeqYOLO:
        names_map = {39: "bottle", 63: "laptop", 66: "keyboard"}

        def __init__(self, _path: str) -> None:
            pass

        def __call__(self, img, conf=0.25, iou=0.45, verbose=False):
            if getattr(img, "shape", None) == (320, 320, 3):
                return [FakeYOLOResult(self.names_map, [])]
            return [FakeYOLOResult(self.names_map, next(frames, []))]

    monkeypatch.setattr(det_mod, "YOLO", SceneSeqYOLO)
    ocr_svc = ocr_mod.LocalOCRService.get_instance()
    monkeypatch.setattr(
        ocr_svc,
        "extract_text_bgr",
        lambda _img, language=None: {
            "status": "ok",
            "available": True,
            "engine": "windows_winrt_ocr",
            "language": "en-US",
            "text": "PROJECT GUIDE",
            "lines": ["PROJECT GUIDE"],
            "blocks": [],
            "confidence_supported": False,
        },
    )

    client = TestClient(app)
    sid = "scene-s1"

    # Snapshot 1 (different pixel colors bypass VisualUnderstanding frame cache)
    r1 = client.post("/vision/scene", json={"image": _make_b64_png((100, 120, 140)), "session_id": sid, "include_ocr": True})
    assert r1.status_code == 200
    s1 = r1.json()["scene"]
    assert s1["activity_inference"]["label"] == "computer_workstation"
    assert s1["temporal_changes"]["has_previous"] is False
    assert s1["facts"]["ocr"]["text"] == "PROJECT GUIDE"

    # JARVIS follow-up reuses fresh snapshot without triggering live inference
    j_act = client.post("/agent/command", json={"text": "What is the main activity suggested by visible objects?", "session_id": sid})
    assert j_act.status_code == 200
    assert j_act.json()["action"]["tool"] == "answer_scene_intelligence"
    assert j_act.json()["action"]["parameters"]["needs_live_frame"] is False
    assert "desk or computer work" in j_act.json()["speech"].lower()

    j_txt = client.post("/agent/command", json={"text": "What text is visible in the environment?", "session_id": sid})
    assert j_txt.status_code == 200
    assert j_txt.json()["action"]["tool"] == "answer_scene_intelligence"
    assert "project guide" in j_txt.json()["speech"].lower()

    # Snapshot 2 -> detects newly added bottle & missing keyboard
    r2 = client.post("/vision/scene", json={"image": _make_b64_png((110, 130, 150)), "session_id": sid, "include_ocr": True})
    assert r2.status_code == 200
    changes = r2.json()["scene"]["temporal_changes"]
    assert changes["has_previous"] is True
    assert changes["changed"] is True
    assert [x["label"] for x in changes["newly_detected"]] == ["bottle"]
    assert [x["label"] for x in changes["missing"]] == ["keyboard"]

    j_chg = client.post("/agent/command", json={"text": "Has anything changed since the previous observation?", "session_id": sid})
    assert j_chg.status_code == 200
    assert "bottle" in j_chg.json()["speech"].lower()
    assert "keyboard" in j_chg.json()["speech"].lower()

    # "Describe everything happening in this scene." routes to describe_scene
    j_full = client.post("/agent/command", json={"text": "Describe everything happening in this scene.", "session_id": sid})
    assert j_full.status_code == 200
    assert j_full.json()["action"]["tool"] == "describe_scene"

    # Session isolation: other session has no cached scene snapshot
    j_other = client.post("/agent/command", json={"text": "What is the main activity suggested by visible objects?", "session_id": "scene-s2"})
    assert j_other.json()["action"]["parameters"]["needs_live_frame"] is True
    assert visual_memory_manager.get_scene_snapshot("scene-s2") is None

    # Stale snapshot helper test
    stale_q = answer_scene_question("What is the main activity?", None)
    assert stale_q["needs_live_frame"] is True
