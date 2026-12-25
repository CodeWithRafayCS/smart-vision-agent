"""
Lightweight frame-to-frame Multi-Object Tracker and Temporal Scene Analyzer.
Uses normalized bounding-box IoU + center proximity with class consistency to
assign short-lived session track IDs without identity recognition or person re-ID.
Detects global camera instability so camera shake is never misreported as object motion.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple


def compute_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Compute Intersection-over-Union between two normalized [0..1] boxes."""
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (float(a["x2"]) - float(a["x1"])) * (float(a["y2"]) - float(a["y1"])))
    area_b = max(1e-6, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])))
    return inter / (area_a + area_b - inter)


def box_center(box: Dict[str, Any]) -> Tuple[float, float]:
    return (
        (float(box["x1"]) + float(box["x2"])) / 2.0,
        (float(box["y1"]) + float(box["y2"])) / 2.0,
    )


def describe_region(box: Dict[str, Any]) -> str:
    cx, cy = box_center(box)
    horiz = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    vert = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "middle")
    return f"{vert}-{horiz}"


def classify_direction(dx: float, dy: float, min_delta: float = 0.035) -> str:
    """Classify normalized displacement into an 8-way direction or 'stationary'."""
    mag = math.hypot(dx, dy)
    if mag < min_delta:
        return "stationary"
    horiz = "right" if dx > min_delta * 0.6 else ("left" if dx < -min_delta * 0.6 else "")
    vert = "down" if dy > min_delta * 0.6 else ("up" if dy < -min_delta * 0.6 else "")
    if vert and horiz:
        return f"{vert}-{horiz}"
    return vert or horiz or "stationary"


@dataclass
class TrackedObjectState:
    track_id: int
    label: str
    confidence: float
    box: Dict[str, Any]
    center: Tuple[float, float]
    region: str
    first_seen_at: float
    last_seen_at: float
    last_seen_mono: float
    age_frames: int = 1
    missed_frames: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)
    movement_direction: str = "stationary"
    has_moved: bool = False
    state: Literal["active", "occluded"] = "active"
    history_regions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "confidence": self.confidence,
            "box": dict(self.box),
            "region": self.region,
            "state": self.state,
            "age_frames": self.age_frames,
            "missed_frames": self.missed_frames,
            "movement_direction": self.movement_direction,
            "has_moved": self.has_moved,
            "velocity": {
                "dx": round(self.velocity[0], 4),
                "dy": round(self.velocity[1], 4),
            },
            "first_seen_at": round(self.first_seen_at, 3),
            "last_seen_at": round(self.last_seen_at, 3),
        }


class TemporalTracker:
    """
    Frame-to-frame multi-object tracker and grounded event detector.
    - Enforces class matching + 1-to-1 greedy association.
    - Expires stale tracks cleanly without long-term person/object re-identification.
    - Suppresses false movement events during global camera motion/jitter.
    """

    def __init__(
        self,
        max_tracks: int = 24,
        max_missed_frames: int = 3,
        track_ttl_seconds: float = 12.0,
        history_ttl_seconds: float = 120.0,
        max_history_items: int = 20,
        max_events: int = 25,
        min_confidence: float = 0.22,
        min_iou: float = 0.18,
        max_center_dist: float = 0.22,
    ) -> None:
        self.max_tracks = max(1, max_tracks)
        self.max_missed_frames = max(0, max_missed_frames)
        self.track_ttl_seconds = max(1.0, track_ttl_seconds)
        self.history_ttl_seconds = max(5.0, history_ttl_seconds)
        self.max_history_items = max(1, max_history_items)
        self.min_confidence = min_confidence
        self.min_iou = min_iou
        self.max_center_dist = max_center_dist

        self._next_track_id = 1
        self._tracks: Dict[int, TrackedObjectState] = {}
        self._recent_departed: Deque[Dict[str, Any]] = deque(maxlen=self.max_history_items)
        self._events: Deque[Dict[str, Any]] = deque(maxlen=max(1, max_events))
        self._last_camera_motion = False

    def _emit_event(
        self,
        event_type: Literal["appeared", "reappeared", "moved", "disappeared", "camera_unstable"],
        label: str,
        track_id: Optional[int],
        description: str,
        certainty: Literal["observed", "uncertain"] = "observed",
        extra: Optional[Dict[str, Any]] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = now_epoch if now_epoch is not None else time.time()
        ev: Dict[str, Any] = {
            "event": event_type,
            "track_id": track_id,
            "label": label,
            "description": description,
            "certainty": certainty,
            "timestamp": round(ts, 3),
        }
        if extra:
            ev.update(extra)
        self._events.append(ev)
        return ev

    def _prune_expired(self, now_mono: float, now_epoch: float) -> List[Dict[str, Any]]:
        expired_events: List[Dict[str, Any]] = []
        expired_ids = [
            tid
            for tid, tr in self._tracks.items()
            if (now_mono - tr.last_seen_mono) > self.track_ttl_seconds
            or tr.missed_frames > self.max_missed_frames
        ]
        for tid in expired_ids:
            tr = self._tracks.pop(tid)
            self._recent_departed.append(
                {
                    "track_id": tr.track_id,
                    "label": tr.label,
                    "last_region": tr.region,
                    "last_box": dict(tr.box),
                    "last_confidence": tr.confidence,
                    "moved": tr.has_moved,
                    "last_direction": tr.movement_direction,
                    "last_seen_at": round(tr.last_seen_at, 3),
                    "last_seen_mono": tr.last_seen_mono,
                }
            )
            expired_events.append(
                self._emit_event(
                    "disappeared",
                    tr.label,
                    tr.track_id,
                    f"{tr.label.capitalize()} (#{tr.track_id}) left the frame from {tr.region}.",
                    certainty="observed",
                    extra={"region": tr.region},
                    now_epoch=now_epoch,
                )
            )

        while (
            self._recent_departed
            and (now_mono - self._recent_departed[0]["last_seen_mono"]) > self.history_ttl_seconds
        ):
            self._recent_departed.popleft()

        return expired_events

    def _detect_camera_instability(
        self, matched_deltas: List[Tuple[int, float, float]]
    ) -> bool:
        """
        Heuristic: if >= 2 tracks move simultaneously in nearly the same direction and
        magnitude (> 0.045), the camera itself shifted or jittered.
        """
        if len(matched_deltas) < 2:
            return False

        moving = [(tid, dx, dy) for tid, dx, dy in matched_deltas if math.hypot(dx, dy) >= 0.04]
        if len(moving) < max(2, math.ceil(len(matched_deltas) * 0.75)):
            return False

        mean_dx = sum(d[1] for d in moving) / len(moving)
        mean_dy = sum(d[2] for d in moving) / len(moving)
        mean_mag = math.hypot(mean_dx, mean_dy)
        if mean_mag < 0.045:
            return False

        aligned = 0
        for _, dx, dy in moving:
            mag = math.hypot(dx, dy)
            cos_sim = ((dx * mean_dx) + (dy * mean_dy)) / max(1e-6, mag * mean_mag)
            if cos_sim >= 0.78:
                aligned += 1
        return aligned >= len(moving)

    def update(
        self,
        detections: List[Dict[str, Any]],
        now_mono: Optional[float] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Update tracker state with a frame's detections and emit grounded temporal events."""
        mono = now_mono if now_mono is not None else time.monotonic()
        epoch = now_epoch if now_epoch is not None else time.time()

        frame_events: List[Dict[str, Any]] = []
        valid_dets = [
            d for d in detections if float(d.get("confidence", 0.0)) >= self.min_confidence
        ]

        # Build candidate 1-to-1 association pairs strictly within matching class labels
        candidates: List[Tuple[float, int, int]] = []
        track_ids = list(self._tracks.keys())
        for t_idx, tid in enumerate(track_ids):
            tr = self._tracks[tid]
            for d_idx, det in enumerate(valid_dets):
                if str(det["label"]).lower() != tr.label.lower():
                    continue
                iou = compute_iou(tr.box, det["box"])
                cx, cy = box_center(det["box"])
                dist = math.hypot(cx - tr.center[0], cy - tr.center[1])
                if iou >= self.min_iou or dist <= self.max_center_dist:
                    # Combined score favors high IoU and small center shift
                    score = (iou * 2.0) + max(0.0, 1.0 - (dist / self.max_center_dist))
                    candidates.append((score, tid, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        det_to_track: Dict[int, TrackedObjectState] = {}
        matched_deltas: List[Tuple[int, float, float]] = []
        prior_snapshots: Dict[int, Tuple[str, Tuple[float, float], int]] = {}

        for _score, tid, d_idx in candidates:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)
            tr = self._tracks[tid]
            prior_snapshots[tid] = (tr.region, tr.center, tr.missed_frames)

            det = valid_dets[d_idx]
            new_center = box_center(det["box"])
            dx = new_center[0] - tr.center[0]
            dy = new_center[1] - tr.center[1]
            matched_deltas.append((tid, dx, dy))

        camera_unstable = self._detect_camera_instability(matched_deltas)
        self._last_camera_motion = camera_unstable

        if camera_unstable:
            frame_events.append(
                self._emit_event(
                    "camera_unstable",
                    "scene",
                    None,
                    "Camera motion detected; object displacement uncertain.",
                    certainty="uncertain",
                    now_epoch=epoch,
                )
            )

        # Apply updates for matched tracks
        for tid, dx, dy in matched_deltas:
            # Find matching det_idx
            d_idx = next(
                idx
                for _, cand_tid, idx in candidates
                if cand_tid == tid and idx in matched_dets
            )
            det = valid_dets[d_idx]
            tr = self._tracks[tid]
            prev_region, _prev_center, prev_missed = prior_snapshots[tid]

            new_center = box_center(det["box"])
            new_region = describe_region(det["box"])
            tr.box = dict(det["box"])
            tr.confidence = float(det["confidence"])
            tr.center = new_center
            tr.region = new_region
            tr.velocity = (dx, dy)
            tr.age_frames += 1
            tr.missed_frames = 0
            tr.state = "active"
            tr.last_seen_at = epoch
            tr.last_seen_mono = mono
            det_to_track[d_idx] = tr

            if prev_missed > 0:
                frame_events.append(
                    self._emit_event(
                        "reappeared",
                        tr.label,
                        tr.track_id,
                        f"{tr.label.capitalize()} (#{tr.track_id}) reappeared in {new_region}.",
                        certainty="observed",
                        extra={"region": new_region},
                        now_epoch=epoch,
                    )
                )

            if camera_unstable:
                tr.movement_direction = "uncertain"
            else:
                direction = classify_direction(dx, dy)
                tr.movement_direction = direction
                disp = math.hypot(dx, dy)
                if direction != "stationary" and (disp >= 0.055 or new_region != prev_region):
                    tr.has_moved = True
                    tr.history_regions.append(new_region)
                    if len(tr.history_regions) > 8:
                        tr.history_regions = tr.history_regions[-8:]
                    frame_events.append(
                        self._emit_event(
                            "moved",
                            tr.label,
                            tr.track_id,
                            f"{tr.label.capitalize()} (#{tr.track_id}) moved {direction} ({prev_region} to {new_region}).",
                            certainty="observed",
                            extra={
                                "direction": direction,
                                "from_region": prev_region,
                                "to_region": new_region,
                            },
                            now_epoch=epoch,
                        )
                    )

        # Increment missed_frames for unmatched tracks (temporary occlusion window)
        for tid in track_ids:
            if tid not in matched_tracks and tid in self._tracks:
                tr = self._tracks[tid]
                tr.missed_frames += 1
                tr.state = "occluded"
                tr.movement_direction = "stationary"

        # Prune expired occluded/stale tracks before allocating new IDs
        frame_events.extend(self._prune_expired(mono, epoch))

        # Allocate fresh track IDs for newly appeared detections (bounded by max_tracks)
        for d_idx, det in enumerate(valid_dets):
            if d_idx in matched_dets:
                continue
            if len(self._tracks) >= self.max_tracks:
                # Evict oldest occluded track first, otherwise oldest active
                oldest_tid = min(
                    self._tracks.keys(),
                    key=lambda k: (0 if self._tracks[k].state == "occluded" else 1, self._tracks[k].last_seen_mono),
                )
                self._tracks.pop(oldest_tid, None)

            tid = self._next_track_id
            self._next_track_id += 1
            new_region = describe_region(det["box"])
            tr = TrackedObjectState(
                track_id=tid,
                label=str(det["label"]),
                confidence=float(det["confidence"]),
                box=dict(det["box"]),
                center=box_center(det["box"]),
                region=new_region,
                first_seen_at=epoch,
                last_seen_at=epoch,
                last_seen_mono=mono,
                history_regions=[new_region],
            )
            self._tracks[tid] = tr
            det_to_track[d_idx] = tr
            frame_events.append(
                self._emit_event(
                    "appeared",
                    tr.label,
                    tr.track_id,
                    f"{tr.label.capitalize()} (#{tr.track_id}) appeared in {new_region}.",
                    certainty="observed",
                    extra={"region": new_region},
                    now_epoch=epoch,
                )
            )

        # Annotate detections with track metadata without breaking original schema
        enriched_detections: List[Dict[str, Any]] = []
        for idx, det in enumerate(detections):
            item = dict(det)
            try:
                v_idx = valid_dets.index(det)
            except ValueError:
                v_idx = -1
            if v_idx in det_to_track:
                tr = det_to_track[v_idx]
                item["track_id"] = tr.track_id
                item["movement_direction"] = tr.movement_direction
                item["track_state"] = tr.state
            enriched_detections.append(item)

        active_tracks = [
            tr.to_dict() for tr in self._tracks.values() if tr.state == "active"
        ]
        return {
            "detections": enriched_detections,
            "tracks": active_tracks,
            "occluded_count": sum(1 for tr in self._tracks.values() if tr.state == "occluded"),
            "events": frame_events,
            "camera_motion_detected": camera_unstable,
        }

    def snapshot(self, now_mono: Optional[float] = None) -> Dict[str, Any]:
        """Return bounded current + historical session state without altering detections."""
        mono = now_mono if now_mono is not None else time.monotonic()
        self._prune_expired(mono, time.time())
        active = [tr.to_dict() for tr in self._tracks.values() if tr.state == "active"]
        occluded = [tr.to_dict() for tr in self._tracks.values() if tr.state == "occluded"]
        departed = [
            {k: v for k, v in item.items() if k != "last_seen_mono"}
            for item in list(self._recent_departed)
        ]
        return {
            "active_tracks": active,
            "occluded_tracks": occluded,
            "recent_objects": departed,
            "events": list(self._events),
            "camera_motion_detected": self._last_camera_motion,
        }
