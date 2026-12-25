"""
Session-scoped in-memory Visual Memory Manager.
Associates tracked objects and grounded temporal scene events with each JARVIS
browser session, enforcing TTL expiration, LRU session bounds, and explicit clearing.
Never persists frames or visual history to disk.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
import time
from typing import Any, Dict, List, Literal, Optional

from backend.app.core.config import settings
from backend.app.vision.object_detection.tracker import TemporalTracker
from backend.app.vision.understanding.scene_intelligence import (
    compact_scene_objects,
    compare_scene_snapshots,
)

MemoryQueryType = Literal[
    "current_objects",
    "moved_objects",
    "last_seen_object",
    "recent_events",
]


class _VisualMemoryEntry:
    def __init__(self, tracker: TemporalTracker, last_accessed: float) -> None:
        self.tracker = tracker
        self.last_accessed = last_accessed
        self.last_scene_snapshot: Optional[Dict[str, Any]] = None
        self.last_scene_mono: float = 0.0
        self.last_document_snapshot: Optional[Dict[str, Any]] = None
        self.last_document_mono: float = 0.0
        self.lock = threading.Lock()


class VisualMemoryManager:
    """Thread-safe bounded in-memory visual memory isolated per session_id."""

    def __init__(
        self,
        max_sessions: int = 128,
        ttl_seconds: int = 1800,
        track_ttl_seconds: float = 12.0,
        history_ttl_seconds: float = 120.0,
    ) -> None:
        self.max_sessions = max(1, max_sessions)
        self.ttl_seconds = max(60, ttl_seconds)
        self.track_ttl_seconds = max(1.0, track_ttl_seconds)
        self.history_ttl_seconds = max(5.0, history_ttl_seconds)
        self._sessions: OrderedDict[str, _VisualMemoryEntry] = OrderedDict()
        self._lock = threading.Lock()

    def _new_tracker(self) -> TemporalTracker:
        return TemporalTracker(
            track_ttl_seconds=self.track_ttl_seconds,
            history_ttl_seconds=self.history_ttl_seconds,
        )

    def _prune_expired_locked(self, now_mono: float) -> None:
        expired = [
            sid
            for sid, entry in self._sessions.items()
            if (now_mono - entry.last_accessed) > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def _get_entry(
        self,
        session_id: Optional[str],
        now_mono: Optional[float] = None,
    ) -> tuple[str, _VisualMemoryEntry]:
        sid = (session_id or "default").strip()[:128] or "default"
        now = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            entry = self._sessions.get(sid)
            if entry is None:
                while len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                entry = _VisualMemoryEntry(self._new_tracker(), now)
                self._sessions[sid] = entry
            else:
                entry.last_accessed = now
                self._sessions.move_to_end(sid)
            return sid, entry

    def update_session(
        self,
        session_id: Optional[str],
        detections: List[Dict[str, Any]],
        now_mono: Optional[float] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        sid, entry = self._get_entry(session_id, now_mono=now_mono)
        with entry.lock:
            res = entry.tracker.update(detections, now_mono=now_mono, now_epoch=now_epoch)
            res["session_id"] = sid
            return res

    def get_snapshot(
        self,
        session_id: Optional[str],
        now_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        sid, entry = self._get_entry(session_id, now_mono=now_mono)
        with entry.lock:
            snap = entry.tracker.snapshot(now_mono=now_mono)
            snap["session_id"] = sid
            return snap

    def query_memory(
        self,
        session_id: Optional[str],
        query_type: MemoryQueryType,
        now_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Answer temporal visual-memory questions distinguishing current vs historical facts."""
        snap = self.get_snapshot(session_id, now_mono=now_mono)
        active = snap["active_tracks"]
        occluded = snap["occluded_tracks"]
        recent = snap["recent_objects"]
        events = snap["events"]
        unstable = snap["camera_motion_detected"]

        if query_type == "current_objects":
            if active:
                labels = [f"{t['label']} (#{t['track_id']} in {t['region']})" for t in active[:5]]
                speech = f"I can currently see {len(active)} tracked object(s): {', '.join(labels)}."
                distinction = "current"
            elif occluded:
                labels = [f"{t['label']} (#{t['track_id']})" for t in occluded[:3]]
                speech = f"No objects are locked in the latest frame, though {', '.join(labels)} may only be briefly occluded."
                distinction = "uncertain"
            elif recent:
                last_item = recent[-1]
                speech = (
                    f"No objects are currently tracked in active view. Earlier in this session, "
                    f"I saw {last_item['label']} (#{last_item['track_id']}) in {last_item['last_region']}."
                )
                distinction = "historical"
            else:
                speech = (
                    "No tracked objects are in active visual memory yet. Enable Object Recognition or ask me to inspect a frame."
                )
                distinction = "none"
            return {"speech": speech, "distinction": distinction, "snapshot": snap}

        if query_type == "moved_objects":
            if unstable:
                speech = (
                    "Camera motion was detected recently, so I cannot reliably separate object movement from camera shift."
                )
                return {"speech": speech, "distinction": "uncertain", "snapshot": snap}

            moved_active = [t for t in active if t.get("has_moved")]
            moved_past = [r for r in recent if r.get("moved")]
            if moved_active:
                parts = []
                for t in moved_active[:4]:
                    cur_dir = t.get("movement_direction", "stationary")
                    if cur_dir in {"stationary", "uncertain", ""}:
                        parts.append(
                            f"{t['label']} (#{t['track_id']} previously moved, now stationary in {t['region']})"
                        )
                    else:
                        parts.append(
                            f"{t['label']} (#{t['track_id']} moving {cur_dir}, now in {t['region']})"
                        )
                speech = f"Currently tracked object(s) that moved: {', '.join(parts)}."
                distinction = "current"
            elif moved_past:
                last_m = moved_past[-1]
                last_dir = last_m.get("last_direction")
                move_phrase = (
                    f"moved {last_dir}"
                    if last_dir not in {"stationary", "uncertain", "", None}
                    else "changed position"
                )
                speech = (
                    f"No currently visible object has moved, though earlier {last_m['label']} "
                    f"(#{last_m['track_id']}) {move_phrase} before leaving {last_m['last_region']}."
                )
                distinction = "historical"
            elif active or recent:
                speech = "None of the tracked objects have shown significant movement."
                distinction = "current" if active else "historical"
            else:
                speech = "Visual memory has no tracked object movement history yet."
                distinction = "none"
            return {"speech": speech, "distinction": distinction, "snapshot": snap}

        if query_type == "last_seen_object":
            all_seen: List[tuple[float, str, Dict[str, Any]]] = []
            for t in active:
                all_seen.append((t["last_seen_at"], "current", t))
            for r in recent:
                all_seen.append((r["last_seen_at"], "historical", r))

            if not all_seen:
                return {
                    "speech": "No objects have been recorded in visual memory during this session yet.",
                    "distinction": "none",
                    "snapshot": snap,
                }

            _ts, kind, latest = max(all_seen, key=lambda x: x[0])
            if kind == "current":
                speech = (
                    f"The most recently tracked object is currently in view: {latest['label']} "
                    f"(#{latest['track_id']}) in {latest['region']}."
                )
            else:
                speech = (
                    f"The last detected object (no longer currently visible) was a {latest['label']} "
                    f"(#{latest['track_id']}) last seen in {latest['last_region']}."
                )
            return {"speech": speech, "distinction": kind, "snapshot": snap}

        # query_type == "recent_events"
        if events:
            recent_descs = [e["description"] for e in events[-3:]]
            speech = f"Recent scene events: {' '.join(recent_descs)}"
            distinction = "current" if active else "historical"
        else:
            speech = "No temporal scene events have been recorded in this session yet."
            distinction = "none"
        return {"speech": speech, "distinction": distinction, "snapshot": snap}

    def clear_session(self, session_id: Optional[str]) -> str:
        sid = (session_id or "default").strip()[:128] or "default"
        with self._lock:
            self._sessions.pop(sid, None)
        return sid

    def record_scene_snapshot(
        self,
        session_id: Optional[str],
        scene: Dict[str, Any],
        detections: List[Dict[str, Any]],
        now_mono: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compare against the session's previous scene metadata and store the new snapshot in RAM only."""
        mono = now_mono if now_mono is not None else time.monotonic()
        sid, entry = self._get_entry(session_id, now_mono=mono)
        with entry.lock:
            prev_valid = (
                entry.last_scene_snapshot
                if entry.last_scene_snapshot is not None
                and (mono - entry.last_scene_mono) <= self.history_ttl_seconds
                else None
            )
            tracker_snap = entry.tracker.snapshot(now_mono=mono)
            cur_objects = compact_scene_objects(detections)
            changes = compare_scene_snapshots(
                current_objects=cur_objects,
                previous_snapshot=prev_valid,
                camera_motion_detected=bool(tracker_snap.get("camera_motion_detected")),
            )
            scene_copy = dict(scene)
            scene_copy["temporal_changes"] = changes
            facts = scene.get("facts") or {}
            entry.last_scene_snapshot = {
                "session_id": sid,
                "objects": cur_objects,
                "ocr": facts.get("ocr"),
                "scene": scene_copy,
            }
            entry.last_scene_mono = mono
            return changes

    def get_scene_snapshot(
        self,
        session_id: Optional[str],
        max_age_seconds: float = 12.0,
        now_mono: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the latest session scene metadata if still fresh (never returns expired snapshots)."""
        mono = now_mono if now_mono is not None else time.monotonic()
        sid = (session_id or "default").strip()[:128] or "default"
        with self._lock:
            self._prune_expired_locked(mono)
            entry = self._sessions.get(sid)
            if entry is None:
                return None
        with entry.lock:
            if entry.last_scene_snapshot is None:
                return None
            if (mono - entry.last_scene_mono) > max_age_seconds:
                return None
            return dict(entry.last_scene_snapshot)

    def record_document_snapshot(
        self,
        session_id: Optional[str],
        document: Dict[str, Any],
        now_mono: Optional[float] = None,
    ) -> None:
        """Store latest ephemeral document intelligence metadata in RAM only (no raw images or logging)."""
        mono = now_mono if now_mono is not None else time.monotonic()
        sid, entry = self._get_entry(session_id, now_mono=mono)
        with entry.lock:
            entry.last_document_snapshot = {
                "session_id": sid,
                "document": dict(document),
            }
            entry.last_document_mono = mono

    def get_document_snapshot(
        self,
        session_id: Optional[str],
        max_age_seconds: float = 12.0,
        now_mono: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return latest session document snapshot if fresh, otherwise None."""
        mono = now_mono if now_mono is not None else time.monotonic()
        sid = (session_id or "default").strip()[:128] or "default"
        with self._lock:
            self._prune_expired_locked(mono)
            entry = self._sessions.get(sid)
            if entry is None:
                return None
        with entry.lock:
            if entry.last_document_snapshot is None:
                return None
            if (mono - entry.last_document_mono) > max_age_seconds:
                return None
            return dict(entry.last_document_snapshot)

    def session_count(self, now_mono: Optional[float] = None) -> int:
        now = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            return len(self._sessions)

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()


visual_memory_manager = VisualMemoryManager(
    max_sessions=settings.jarvis_max_sessions,
    ttl_seconds=settings.jarvis_session_ttl_seconds,
)
