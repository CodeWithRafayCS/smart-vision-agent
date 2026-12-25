"""Phase 11 tests for curated Object Intelligence, Inventory, and Contextual JARVIS Q&A."""

from __future__ import annotations

import base64
import io
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app.main import app
from backend.app.vision.object_detection import detector as det_mod
from backend.app.vision.object_detection.memory import visual_memory_manager
from backend.app.vision.understanding.object_intelligence import (
    answer_object_question,
    build_object_inventory,
    lookup_object_intelligence,
)
from backend.tests.conftest import FakeBox, FakeYOLOResult


def _det(label: str, conf: float, x1: float, y1: float, x2: float, y2: float, track_id: int | None = None) -> dict:
    item = {
        "label": label,
        "confidence": conf,
        "box": {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "pixel_x1": int(x1 * 640),
            "pixel_y1": int(y1 * 480),
            "pixel_x2": int(x2 * 640),
            "pixel_y2": int(y2 * 480),
        },
    }
    if track_id is not None:
        item["track_id"] = track_id
    return item


def _make_b64_png() -> str:
    img = Image.new("RGB", (160, 120), color=(90, 110, 140))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_knowledge_lookup_supported_unsupported_and_certainty():
    known = lookup_object_intelligence("bottle", confidence=0.88, region="middle-center", track_id=1)
    assert known["knowledge_known"] is True
    assert known["display_name"] == "Bottle"
    assert "liquid" in known["known_facts"]["purpose"].lower()
    assert len(known["known_facts"]["characteristics"]) >= 1
    assert known["visual_observation"]["certainty"] == "high"

    low_conf = lookup_object_intelligence("chair", confidence=0.32, region="bottom-left")
    assert low_conf["knowledge_known"] is True
    assert low_conf["visual_observation"]["certainty"] == "uncertain"

    unknown = lookup_object_intelligence("toaster_custom_x", confidence=0.71, region="middle-right")
    assert unknown["knowledge_known"] is False
    assert unknown["known_facts"]["characteristics"] == []
    assert "not available offline" in unknown["known_facts"]["purpose"].lower()

    person = lookup_object_intelligence("person", confidence=0.91, region="middle-center")
    assert "no identity" in person["known_facts"]["purpose"].lower()


def test_inventory_grouping_positions_and_near_pairs():
    items = [
        _det("chair", 0.90, 0.10, 0.40, 0.28, 0.90, track_id=1),
        _det("chair", 0.84, 0.72, 0.42, 0.90, 0.92, track_id=2),
        _det("bottle", 0.92, 0.36, 0.35, 0.46, 0.70, track_id=3),
        _det("laptop", 0.89, 0.42, 0.38, 0.62, 0.72, track_id=4),
    ]
    inv = build_object_inventory(items)
    assert inv["total_count"] == 4
    by_label = {g["label"]: g for g in inv["by_class"]}
    assert by_label["chair"]["count"] == 2
    assert by_label["chair"]["track_ids"] == [1, 2]
    assert set(by_label["chair"]["regions"]) == {"middle-left", "bottom-right"}
    assert by_label["bottle"]["count"] == 1
    assert by_label["bottle"]["regions"] == ["middle-center"]
    assert any("Bottle" in pair and "Laptop" in pair for pair in inv["near_pairs"])


def test_contextual_qa_handles_missing_and_stale_detections_honestly():
    empty_res = answer_object_question("How many chairs can you see?", [], has_live_frame=True)
    assert empty_res["status"] == "empty"
    assert empty_res["needs_live_frame"] is True
    assert "cannot currently see any chair" in empty_res["speech"].lower()

    # Stale departed history only -> never claims currently visible
    stale_only = answer_object_question(
        "Where is the bottle?",
        active_items=[],
        recent_items=[{"label": "bottle", "track_id": 5, "last_region": "middle-left"}],
        has_live_frame=True,
    )
    assert stale_only["status"] == "empty"
    assert "no longer in current view" in stale_only["speech"].lower()


def test_jarvis_contextual_object_questions_via_api(monkeypatch: pytest.MonkeyPatch):
    class MultiClassYOLO:
        names_map = {39: "bottle", 56: "chair", 63: "laptop"}

        def __init__(self, _path: str) -> None:
            pass

        def __call__(self, img, conf=0.25, iou=0.45, verbose=False):
            if getattr(img, "shape", None) == (320, 320, 3):
                return [FakeYOLOResult(self.names_map, [])]
            return [
                FakeYOLOResult(
                    self.names_map,
                    [
                        FakeBox(56, 0.88, [10.0, 50.0, 40.0, 110.0]),   # chair bottom-left
                        FakeBox(56, 0.85, [120.0, 50.0, 150.0, 110.0]), # chair bottom-right
                        FakeBox(39, 0.93, [62.0, 40.0, 78.0, 82.0]),    # bottle middle-center
                        FakeBox(63, 0.90, [74.0, 42.0, 108.0, 86.0]),   # laptop next to bottle
                    ],
                )
            ]

    monkeypatch.setattr(det_mod, "YOLO", MultiClassYOLO)
    client = TestClient(app)
    sid = "phase11-sess"

    # Populate active tracking memory cleanly via /detect/objects
    det_res = client.post("/detect/objects", json={"image": _make_b64_png(), "session_id": sid, "track": True})
    assert det_res.status_code == 200
    det_body = det_res.json()
    assert det_body["inventory"]["total_count"] == 4

    # 1. How many chairs?
    r_count = client.post("/agent/command", json={"text": "How many chairs can you see?", "session_id": sid})
    assert r_count.status_code == 200
    assert r_count.json()["action"]["tool"] == "answer_object_intelligence"
    assert "2 chairs" in r_count.json()["speech"].lower()

    # 2. Where is the bottle?
    r_loc = client.post("/agent/command", json={"text": "Where is the bottle?", "session_id": sid})
    assert r_loc.status_code == 200
    assert "bottle" in r_loc.json()["speech"].lower()
    assert "middle-center" in r_loc.json()["speech"].lower()

    # 3. What objects are visible?
    r_vis = client.post("/agent/command", json={"text": "What objects are visible?", "session_id": sid})
    assert r_vis.status_code == 200
    assert "4 tracked object" in r_vis.json()["speech"].lower()

    # 4. What is this object commonly used for? (specific + primary fallback)
    r_use = client.post("/agent/command", json={"text": "What is the laptop commonly used for?", "session_id": sid})
    assert r_use.status_code == 200
    assert "laptop computer" in r_use.json()["speech"].lower()
    assert "programming" in r_use.json()["speech"].lower()

    # 5. Which objects are near each other?
    r_near = client.post("/agent/command", json={"text": "Which objects are near each other?", "session_id": sid})
    assert r_near.status_code == 200
    assert "bottle" in r_near.json()["speech"].lower()
    assert "laptop" in r_near.json()["speech"].lower()

    # Isolated other session has empty memory and does NOT inherit phase11-sess detections
    r_other = client.post("/agent/command", json={"text": "How many chairs can you see?", "session_id": "other-sess"})
    assert r_other.json()["action"]["parameters"]["status"] == "empty"
    assert visual_memory_manager.query_memory("other-sess", "current_objects")["distinction"] == "none"
