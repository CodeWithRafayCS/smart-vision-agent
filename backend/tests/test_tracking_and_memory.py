"""Phase 6 unit and API integration tests for object tracking, temporal events, and visual memory."""

from __future__ import annotations

import base64
import io
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.app.main import app
from backend.app.vision.object_detection import detector as det_mod
from backend.app.vision.object_detection.memory import VisualMemoryManager, visual_memory_manager
from backend.app.vision.object_detection.tracker import TemporalTracker
from backend.tests.conftest import FakeBox, FakeYOLOResult


def _det(label: str, conf: float, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {
        "label": label,
        "confidence": conf,
        "box": {
            "x1": round(x1, 4),
            "y1": round(y1, 4),
            "x2": round(x2, 4),
            "y2": round(y2, 4),
            "pixel_x1": int(x1 * 640),
            "pixel_y1": int(y1 * 480),
            "pixel_x2": int(x2 * 640),
            "pixel_y2": int(y2 * 480),
        },
    }


def _make_b64_png(w: int = 160, h: int = 120) -> str:
    img = Image.new("RGB", (w, h), color=(45, 70, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_tracker_stable_ids_movement_and_events():
    tracker = TemporalTracker(max_missed_frames=2)

    # Frame 1: bottle appears on left
    f1 = tracker.update([_det("bottle", 0.9, 0.10, 0.30, 0.25, 0.65)], now_mono=1.0, now_epoch=100.0)
    assert len(f1["detections"]) == 1
    tid = f1["detections"][0]["track_id"]
    assert tid == 1
    assert f1["detections"][0]["movement_direction"] == "stationary"
    assert [e["event"] for e in f1["events"]] == ["appeared"]

    # Frame 2: minor jitter -> stays same track_id and stationary
    f2 = tracker.update([_det("bottle", 0.91, 0.11, 0.30, 0.26, 0.65)], now_mono=1.3, now_epoch=100.3)
    assert f2["detections"][0]["track_id"] == tid
    assert f2["detections"][0]["movement_direction"] == "stationary"
    assert f2["events"] == []

    # Frame 3: clear displacement to the right -> same track_id, "right" movement event
    f3 = tracker.update([_det("bottle", 0.92, 0.20, 0.30, 0.35, 0.65)], now_mono=1.6, now_epoch=100.6)
    assert f3["detections"][0]["track_id"] == tid
    assert f3["detections"][0]["movement_direction"] == "right"
    assert any(e["event"] == "moved" and e["track_id"] == tid for e in f3["events"])


def test_tracker_occlusion_reappearance_and_expiration():
    tracker = TemporalTracker(max_missed_frames=2, track_ttl_seconds=10.0)

    f1 = tracker.update([_det("cup", 0.88, 0.40, 0.40, 0.55, 0.65)], now_mono=10.0, now_epoch=1000.0)
    tid = f1["detections"][0]["track_id"]

    # 1 missed frame -> temporarily occluded, NOT disappeared yet
    f2 = tracker.update([], now_mono=10.3, now_epoch=1000.3)
    assert f2["occluded_count"] == 1
    assert f2["events"] == []

    # Reappears within occlusion window -> keeps same ID and emits "reappeared"
    f3 = tracker.update([_det("cup", 0.89, 0.41, 0.40, 0.56, 0.65)], now_mono=10.6, now_epoch=1000.6)
    assert f3["detections"][0]["track_id"] == tid
    assert any(e["event"] == "reappeared" and e["track_id"] == tid for e in f3["events"])

    # Miss 3 frames (> max_missed_frames=2) -> expires into recent_objects with "disappeared"
    tracker.update([], now_mono=11.0, now_epoch=1001.0)
    tracker.update([], now_mono=11.3, now_epoch=1001.3)
    f6 = tracker.update([], now_mono=11.6, now_epoch=1001.6)
    assert any(e["event"] == "disappeared" and e["track_id"] == tid for e in f6["events"])

    # Appearing later must allocate a brand new track ID (no false identity continuity)
    f7 = tracker.update([_det("cup", 0.9, 0.41, 0.40, 0.56, 0.65)], now_mono=12.0, now_epoch=1002.0)
    assert f7["detections"][0]["track_id"] > tid


def test_tracker_prevents_duplicate_associations_for_same_class():
    tracker = TemporalTracker()
    f1 = tracker.update(
        [
            _det("bottle", 0.9, 0.15, 0.30, 0.25, 0.70),
            _det("bottle", 0.85, 0.30, 0.30, 0.40, 0.70),
        ],
        now_mono=1.0,
        now_epoch=100.0,
    )
    ids_f1 = [d["track_id"] for d in f1["detections"]]
    assert ids_f1 == [1, 2]

    # Swap order in detector output -> one-to-one matching preserves distinct identities
    f2 = tracker.update(
        [
            _det("bottle", 0.86, 0.31, 0.30, 0.41, 0.70),
            _det("bottle", 0.91, 0.16, 0.30, 0.26, 0.70),
        ],
        now_mono=1.3,
        now_epoch=100.3,
    )
    assert f2["detections"][0]["track_id"] == 2
    assert f2["detections"][1]["track_id"] == 1


def test_tracker_camera_instability_guard_suppresses_false_movement():
    tracker = TemporalTracker()
    tracker.update(
        [
            _det("bottle", 0.9, 0.15, 0.30, 0.25, 0.70),
            _det("book", 0.9, 0.60, 0.30, 0.78, 0.70),
        ],
        now_mono=1.0,
        now_epoch=100.0,
    )

    # Whole camera pans left -> both unrelated objects shift +0.08 to the right coherently
    res = tracker.update(
        [
            _det("bottle", 0.9, 0.23, 0.30, 0.33, 0.70),
            _det("book", 0.9, 0.68, 0.30, 0.86, 0.70),
        ],
        now_mono=1.3,
        now_epoch=100.3,
    )
    assert res["camera_motion_detected"] is True
    assert all(d["movement_direction"] == "uncertain" for d in res["detections"])
    assert not any(e["event"] == "moved" for e in res["events"])


def test_visual_memory_session_isolation_ttl_and_lru():
    mgr = VisualMemoryManager(max_sessions=2, ttl_seconds=60.0)

    mgr.update_session("tab-A", [_det("bottle", 0.92, 0.2, 0.3, 0.35, 0.7)], now_mono=100.0)
    mgr.update_session("tab-B", [_det("cup", 0.89, 0.5, 0.4, 0.65, 0.7)], now_mono=101.0)
    assert mgr.session_count(now_mono=101.0) == 2

    q_a = mgr.query_memory("tab-A", "current_objects", now_mono=101.5)
    q_b = mgr.query_memory("tab-B", "current_objects", now_mono=101.5)
    assert "bottle" in q_a["speech"].lower()
    assert "cup" not in q_a["speech"].lower()
    assert "cup" in q_b["speech"].lower()

    # Third session evicts LRU (tab-A)
    mgr.update_session("tab-C", [_det("book", 0.9, 0.3, 0.3, 0.5, 0.7)], now_mono=102.0)
    assert mgr.session_count(now_mono=102.0) == 2
    assert mgr.query_memory("tab-A", "current_objects", now_mono=102.0)["distinction"] == "none"

    # Object moved earlier then holds still -> reports "previously moved, now stationary", never "moving stationary"
    mgr.update_session("tab-S", [_det("cup", 0.91, 0.15, 0.35, 0.30, 0.65)], now_mono=200.0)
    mgr.update_session("tab-S", [_det("cup", 0.92, 0.25, 0.35, 0.40, 0.65)], now_mono=200.5)
    mgr.update_session("tab-S", [_det("cup", 0.92, 0.25, 0.35, 0.40, 0.65)], now_mono=201.0)
    q_stat = mgr.query_memory("tab-S", "moved_objects", now_mono=201.1)
    assert "moving stationary" not in q_stat["speech"].lower()
    assert "previously moved, now stationary" in q_stat["speech"].lower()

    # TTL expiration prunes remaining sessions after 60s inactivity
    assert mgr.session_count(now_mono=300.0) == 0


def test_endpoints_and_jarvis_current_vs_historical_queries(monkeypatch: pytest.MonkeyPatch):
    frames = iter(
        [
            # Frame 1: bottle on left (x: 0.125..0.3125, center=0.2188)
            [FakeBox(39, 0.92, [20.0, 40.0, 50.0, 100.0])],
            # Frame 2: bottle shifted +20px right (dx=+0.125, overlapping & within max_center_dist)
            [FakeBox(39, 0.94, [40.0, 40.0, 70.0, 100.0])],
            # Frame 3,4,5,6: empty view -> bottle disappears to historical memory
            [],
            [],
            [],
            [],
        ]
    )

    class SequenceYOLO:
        names_map = {39: "bottle"}

        def __init__(self, _path: str) -> None:
            pass

        def __call__(self, img, conf=0.25, iou=0.45, verbose=False):
            # Ignore detector's internal 320x320 dummy warmup image so synthetic sequence stays aligned
            if getattr(img, "shape", None) == (320, 320, 3):
                return [FakeYOLOResult(self.names_map, [])]
            return [FakeYOLOResult(self.names_map, next(frames, []))]

    monkeypatch.setattr(det_mod, "YOLO", SequenceYOLO)
    client = TestClient(app)
    b64 = _make_b64_png()

    # 1. Detect consecutive frames under session-x
    r1 = client.post("/detect/objects", json={"image": b64, "session_id": "session-x", "track": True})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["detections"][0]["track_id"] == 1
    assert d1["events"][0]["event"] == "appeared"

    r2 = client.post("/detect/objects", json={"image": b64, "session_id": "session-x", "track": True})
    assert r2.status_code == 200
    assert r2.json()["detections"][0]["movement_direction"] == "right"

    # Simulate detector 503 unavailability -> must NOT wipe existing tracking state
    svc = det_mod.ObjectDetectionService.get_instance()
    orig_model = svc.model
    svc.model = None
    svc.status = "missing"
    r503 = client.post("/detect/objects", json={"image": b64, "session_id": "session-x"})
    assert r503.status_code == 503
    snap_after_503 = client.get("/vision/memory?session_id=session-x").json()
    assert len(snap_after_503["active_tracks"]) == 1
    svc.model = orig_model
    svc.status = "ready"

    # Query current objects & moved objects via JARVIS
    j_cur = client.post("/agent/command", json={"text": "What objects can you currently see?", "session_id": "session-x"})
    assert j_cur.status_code == 200
    assert "bottle" in j_cur.json()["speech"].lower()
    assert j_cur.json()["action"]["tool"] == "query_visual_memory"
    assert j_cur.json()["action"]["parameters"]["distinction"] == "current"

    j_moved = client.post("/agent/command", json={"text": "Which objects have moved?", "session_id": "session-x"})
    assert j_moved.status_code == 200
    assert "moving right" in j_moved.json()["speech"].lower()

    # Advance empty frames until bottle expires into session history
    for _ in range(4):
        client.post("/detect/objects", json={"image": b64, "session_id": "session-x"})

    # Now JARVIS distinguishes historical vs current honestly
    j_last = client.post("/agent/command", json={"text": "Where was the last detected object?", "session_id": "session-x"})
    assert j_last.status_code == 200
    assert j_last.json()["action"]["parameters"]["distinction"] == "historical"
    assert "no longer currently visible" in j_last.json()["speech"].lower()

    j_recent = client.post("/agent/command", json={"text": "What appeared recently?", "session_id": "session-x"})
    assert j_recent.status_code == 200
    assert "bottle" in j_recent.json()["speech"].lower()

    # Different session sees no leak
    j_other = client.post("/agent/command", json={"text": "What objects can you currently see?", "session_id": "session-y"})
    assert j_other.json()["action"]["parameters"]["distinction"] == "none"

    # Clear memory via JARVIS command resets session-x
    j_clear = client.post("/agent/command", json={"text": "Clear visual memory", "session_id": "session-x"})
    assert j_clear.status_code == 200
    assert j_clear.json()["action"]["tool"] == "clear_visual_memory"
    assert client.get("/vision/memory?session_id=session-x").json()["active_tracks"] == []
    assert visual_memory_manager.query_memory("session-x", "last_seen_object")["distinction"] == "none"
