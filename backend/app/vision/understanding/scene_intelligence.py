"""
Unified local Scene Intelligence helpers:
- Deterministic, explicitly labeled activity hypotheses from co-occurring COCO classes
- Temporal scene comparison against prior session snapshots (camera-motion aware)
- Contextual grounded scene Q&A reusing existing inventory, OCR, and memory state

Never infers personal identity/sensitive attributes, never stores raw frames,
and separates directly observed facts from inferred interpretations.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.vision.understanding.object_intelligence import (
    OBJECT_KNOWLEDGE,
    build_object_inventory,
    describe_region,
)

# Grounded non-identifying activity hypotheses based solely on co-occurring object classes.
# Each rule specifies: (label, hypothesis, required_sets, optional_bonus, min_matches)
_ACTIVITY_RULES: List[Tuple[str, str, Set[str], str]] = [
    (
        "computer_workstation",
        "Desk or computer work is suggested by the visible workstation items.",
        {"laptop", "keyboard", "mouse", "tv"},
        "inferred_moderate",
    ),
    (
        "reading_or_study",
        "Reading, studying, or desk reference activity is suggested by the visible items.",
        {"book", "laptop", "chair", "cup"},
        "inferred_moderate",
    ),
    (
        "dining_or_beverage",
        "Dining or having a beverage is suggested by the visible tableware or food items.",
        {"dining table", "cup", "bottle", "bowl", "wine glass", "fork", "spoon", "knife", "apple", "banana", "orange"},
        "inferred_moderate",
    ),
    (
        "lounge_or_viewing",
        "Relaxing or screen viewing is suggested by the visible seating and display furniture.",
        {"couch", "tv", "remote"},
        "inferred_moderate",
    ),
    (
        "travel_or_commute",
        "Packing, commuting, or travel preparation is suggested by the visible carry gear.",
        {"backpack", "suitcase", "handbag", "umbrella"},
        "inferred_low",
    ),
    (
        "kitchen_prep",
        "Kitchen or food storage context is suggested by the visible appliances.",
        {"microwave", "refrigerator", "bowl", "knife", "bottle"},
        "inferred_low",
    ),
]


def _item_center(item: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    box = item.get("box")
    if not isinstance(box, dict) or not all(k in box for k in ("x1", "y1", "x2", "y2")):
        return None
    return (float(box["x1"]) + float(box["x2"])) / 2.0, (float(box["y1"]) + float(box["y2"])) / 2.0


def infer_scene_activity(
    detections: List[Dict[str, Any]],
    inventory: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Infer a cautious, non-identifying activity hypothesis from visible object classes."""
    confident = [
        d for d in detections
        if float(d.get("confidence", 0.0)) >= 0.45 and str(d.get("label", "")).lower() != "person"
    ]
    if not confident:
        has_person = any(str(d.get("label", "")).lower() == "person" for d in detections)
        if has_person:
            return {
                "label": "unspecified_presence",
                "hypothesis": "A person is visible, but there are not enough distinct object cues to infer an activity.",
                "evidence_classes": [],
                "certainty": "insufficient",
                "is_inferred": True,
            }
        return {
            "label": "insufficient_evidence",
            "hypothesis": "Insufficient object detections to suggest an activity in this scene.",
            "evidence_classes": [],
            "certainty": "insufficient",
            "is_inferred": True,
        }

    present_labels: Set[str] = {str(d.get("label", "")).lower() for d in confident}
    best_match: Optional[Tuple[int, str, str, List[str], str]] = None

    for rule_id, hypothesis, class_set, base_certainty in _ACTIVITY_RULES:
        hits = sorted(present_labels & class_set)
        if len(hits) >= 2:
            score = len(hits)
            if best_match is None or score > best_match[0]:
                best_match = (score, rule_id, hypothesis, hits, base_certainty)

    if best_match is not None:
        _score, rule_id, hypothesis, hits, certainty = best_match
        display_hits = [OBJECT_KNOWLEDGE.get(h, {}).get("name", h.capitalize()) for h in hits]
        return {
            "label": rule_id,
            "hypothesis": f"{hypothesis} (Based on: {', '.join(display_hits)}; inferred, not directly confirmed.)",
            "evidence_classes": hits,
            "certainty": certainty,
            "is_inferred": True,
        }

    # Single clear object -> low-certainty hint only
    inv = inventory or build_object_inventory(confident)
    top_cls = inv["by_class"][0] if inv.get("by_class") else None
    if top_cls and top_cls.get("knowledge_known"):
        return {
            "label": f"single_{top_cls['label'].replace(' ', '_')}",
            "hypothesis": (
                f"Only {top_cls['display_name']} provides clear evidence, which is insufficient to confirm an activity "
                f"(possible general context: {top_cls['purpose']})."
            ),
            "evidence_classes": [top_cls["label"]],
            "certainty": "inferred_low",
            "is_inferred": True,
        }

    return {
        "label": "insufficient_evidence",
        "hypothesis": "Detected objects do not clearly indicate a specific activity.",
        "evidence_classes": sorted(present_labels)[:4],
        "certainty": "insufficient",
        "is_inferred": True,
    }


def compact_scene_objects(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Produce a lightweight JSON-serializable object list for session temporal comparison (no frames)."""
    out: List[Dict[str, Any]] = []
    for d in detections[:16]:
        box = d.get("box") or {}
        region = d.get("region") or (describe_region(box) if "x1" in box else "unknown")
        out.append(
            {
                "label": str(d.get("label", "object")).lower(),
                "confidence": round(float(d.get("confidence", 0.0)), 2),
                "region": region,
                "track_id": d.get("track_id"),
                "box": {
                    k: round(float(box[k]), 4)
                    for k in ("x1", "y1", "x2", "y2")
                    if k in box
                },
            }
        )
    return out


def compare_scene_snapshots(
    current_objects: List[Dict[str, Any]],
    previous_snapshot: Optional[Dict[str, Any]],
    camera_motion_detected: bool = False,
    min_confidence: float = 0.40,
    move_threshold: float = 0.06,
) -> Dict[str, Any]:
    """Compare current scene objects to the prior session snapshot without fabricating definite changes."""
    if previous_snapshot is None:
        return {
            "has_previous": False,
            "changed": False,
            "newly_detected": [],
            "missing": [],
            "repositioned": [],
            "unchanged_count": 0,
            "uncertain_due_to_camera_motion": bool(camera_motion_detected),
            "uncertain_count": sum(1 for o in current_objects if float(o.get("confidence", 0.0)) < min_confidence),
            "summary": "This is the first scene observation in this session; no prior snapshot is available for comparison.",
        }

    if camera_motion_detected:
        return {
            "has_previous": True,
            "changed": False,
            "newly_detected": [],
            "missing": [],
            "repositioned": [],
            "unchanged_count": 0,
            "uncertain_due_to_camera_motion": True,
            "uncertain_count": len(current_objects),
            "summary": (
                "Camera motion was detected, so I cannot confirm whether object positions changed "
                "relative to the previous observation."
            ),
        }

    prev_objs = [
        o for o in (previous_snapshot.get("objects") or [])
        if float(o.get("confidence", 0.0)) >= min_confidence
    ]
    cur_objs = [
        o for o in current_objects
        if float(o.get("confidence", 0.0)) >= min_confidence
    ]
    low_conf_count = len(current_objects) - len(cur_objs)

    # Match 1-to-1 by track_id first, then same class nearest center
    matched_prev: Set[int] = set()
    matched_cur: Set[int] = set()
    repositioned: List[Dict[str, Any]] = []
    unchanged_count = 0

    pairs: List[Tuple[int, int]] = []
    for ci, co in enumerate(cur_objs):
        cid = co.get("track_id")
        if cid is None:
            continue
        for pi, po in enumerate(prev_objs):
            if pi not in matched_prev and po.get("track_id") == cid and po.get("label") == co.get("label"):
                pairs.append((ci, pi))
                matched_cur.add(ci)
                matched_prev.add(pi)
                break

    # Remaining class-based greedy nearest-center matching
    candidates: List[Tuple[float, int, int]] = []
    for ci, co in enumerate(cur_objs):
        if ci in matched_cur:
            continue
        cc = _item_center(co)
        for pi, po in enumerate(prev_objs):
            if pi in matched_prev or po.get("label") != co.get("label"):
                continue
            pc = _item_center(po)
            dist = math.hypot(cc[0] - pc[0], cc[1] - pc[1]) if (cc and pc) else 0.0
            candidates.append((dist, ci, pi))
    candidates.sort(key=lambda x: x[0])
    for _dist, ci, pi in candidates:
        if ci in matched_cur or pi in matched_prev:
            continue
        pairs.append((ci, pi))
        matched_cur.add(ci)
        matched_prev.add(pi)

    for ci, pi in pairs:
        co, po = cur_objs[ci], prev_objs[pi]
        cc, pc = _item_center(co), _item_center(po)
        disp = math.hypot(cc[0] - pc[0], cc[1] - pc[1]) if (cc and pc) else 0.0
        if disp >= move_threshold or co.get("region") != po.get("region"):
            repositioned.append(
                {
                    "label": co["label"],
                    "display_name": OBJECT_KNOWLEDGE.get(co["label"], {}).get("name", co["label"].capitalize()),
                    "from_region": po.get("region", "unknown"),
                    "to_region": co.get("region", "unknown"),
                    "displacement": round(disp, 3),
                }
            )
        else:
            unchanged_count += 1

    newly_detected = [
        {
            "label": cur_objs[i]["label"],
            "display_name": OBJECT_KNOWLEDGE.get(cur_objs[i]["label"], {}).get("name", cur_objs[i]["label"].capitalize()),
            "region": cur_objs[i].get("region", "unknown"),
            "confidence": cur_objs[i].get("confidence", 0.0),
        }
        for i in range(len(cur_objs))
        if i not in matched_cur
    ]
    missing = [
        {
            "label": prev_objs[j]["label"],
            "display_name": OBJECT_KNOWLEDGE.get(prev_objs[j]["label"], {}).get("name", prev_objs[j]["label"].capitalize()),
            "last_region": prev_objs[j].get("region", "unknown"),
        }
        for j in range(len(prev_objs))
        if j not in matched_prev
    ]

    # Check text change when both snapshots recorded OCR availability
    prev_ocr_text = ((previous_snapshot.get("ocr") or {}).get("text") or "").strip()

    parts: List[str] = []
    if newly_detected:
        names = ", ".join(f"{n['display_name']} ({n['region']})" for n in newly_detected[:4])
        parts.append(f"Newly detected: {names}.")
    if missing:
        names = ", ".join(f"{m['display_name']} (was in {m['last_region']})" for m in missing[:4])
        parts.append(f"No longer detected: {names}.")
    if repositioned:
        names = ", ".join(f"{r['display_name']} ({r['from_region']} to {r['to_region']})" for r in repositioned[:4])
        parts.append(f"Repositioned: {names}.")
    if not parts:
        if low_conf_count > 0:
            parts.append("No definite object changes detected since the previous observation (some low-confidence detections were excluded).")
        else:
            parts.append("No significant object changes detected since the previous observation.")

    changed = bool(newly_detected or missing or repositioned)
    return {
        "has_previous": True,
        "changed": changed,
        "newly_detected": newly_detected,
        "missing": missing,
        "repositioned": repositioned,
        "unchanged_count": unchanged_count,
        "uncertain_due_to_camera_motion": False,
        "uncertain_count": low_conf_count,
        "previous_ocr_text": prev_ocr_text or None,
        "summary": " ".join(parts),
    }


def answer_scene_question(
    question: str,
    scene_snapshot: Optional[Dict[str, Any]],
    memory_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Answer contextual scene questions from a fresh cached scene snapshot without duplicate inference."""
    q_lower = (question or "").strip().lower()
    if any(p in q_lower for p in ("main activity", "activity suggested", "what activity", "suggested activity")):
        q_kind = "activity"
    elif any(p in q_lower for p in ("anything changed", "has anything changed", "what changed", "since the previous", "previous observation")):
        q_kind = "changes"
    elif any(p in q_lower for p in ("what text is visible", "text in the environment", "visible text")):
        q_kind = "ocr_text"
    elif any(p in q_lower for p in ("near each other", "positioned near", "close to each other")):
        q_kind = "proximity"
    else:
        q_kind = "summary"

    if scene_snapshot is None:
        # Handle pure temporal change questions from active visual memory if available
        if q_kind == "changes" and memory_snapshot is not None:
            unstable = bool(memory_snapshot.get("camera_motion_detected"))
            events = memory_snapshot.get("events") or []
            if unstable:
                speech = "Camera motion was detected, so I cannot confirm definite environmental changes yet."
                return {"speech": speech, "status": "uncertain", "query_kind": q_kind, "needs_live_frame": False, "scene": None}
            if events:
                descs = " ".join(e["description"] for e in events[-3:])
                speech = f"Recent observed changes from tracking memory: {descs}"
                return {"speech": speech, "status": "ok", "query_kind": q_kind, "needs_live_frame": False, "scene": None}
        return {
            "speech": "No recent scene observation is available yet. Analyzing a live camera frame is required.",
            "status": "empty",
            "query_kind": q_kind,
            "needs_live_frame": True,
            "scene": None,
        }

    scene = scene_snapshot.get("scene") or {}
    facts = scene.get("facts") or {}
    inv = scene.get("inventory") or {}
    activity = scene.get("activity_inference") or {}
    temporal = scene.get("temporal_changes") or {}
    ocr_fact = facts.get("ocr")

    if q_kind == "activity":
        hyp = activity.get("hypothesis") or "Insufficient visual evidence to suggest an activity."
        status = "uncertain" if activity.get("certainty") in {"insufficient", "inferred_low"} else "ok"
        return {"speech": f"Inferred activity: {hyp}", "status": status, "query_kind": q_kind, "needs_live_frame": False, "scene": scene}

    if q_kind == "changes":
        if temporal.get("uncertain_due_to_camera_motion"):
            status = "uncertain"
        elif not temporal.get("has_previous"):
            status = "empty"
        else:
            status = "ok"
        speech = temporal.get("summary") or "No prior scene observation is available for comparison."
        return {"speech": speech, "status": status, "query_kind": q_kind, "needs_live_frame": False, "scene": scene}

    if q_kind == "ocr_text":
        if ocr_fact is None:
            return {
                "speech": "OCR has not been run on the latest scene observation yet.",
                "status": "empty",
                "query_kind": q_kind,
                "needs_live_frame": True,
                "scene": scene,
            }
        text = (ocr_fact.get("text") or "").strip()
        if text:
            return {
                "speech": f"Visible text extracted locally ({ocr_fact.get('engine') or 'local OCR'}): \"{text}\"",
                "status": "ok",
                "query_kind": q_kind,
                "needs_live_frame": False,
                "scene": scene,
            }
        if ocr_fact.get("status") in {"unavailable", "timeout", "error"}:
            return {
                "speech": f"OCR text is unavailable right now (status: {ocr_fact.get('status')}).",
                "status": "unavailable",
                "query_kind": q_kind,
                "needs_live_frame": False,
                "scene": scene,
            }
        return {
            "speech": "No readable text was detected in the latest scene observation.",
            "status": "empty",
            "query_kind": q_kind,
            "needs_live_frame": False,
            "scene": scene,
        }

    if q_kind == "proximity":
        near_pairs = inv.get("near_pairs") or []
        if near_pairs:
            speech = f"Objects positioned near each other: {' '.join(near_pairs[:4])}"
            return {"speech": speech, "status": "ok", "query_kind": q_kind, "needs_live_frame": False, "scene": scene}
        if int(inv.get("total_count", 0)) < 2:
            speech = "Fewer than two objects were detected in the latest scene, so no nearby pairs can be reported."
        else:
            speech = "Detected objects appear separated rather than closely adjacent."
        return {"speech": speech, "status": "empty", "query_kind": q_kind, "needs_live_frame": False, "scene": scene}

    summary = scene.get("summary") or scene.get("inferred_summary") or "No scene summary is available."
    return {"speech": summary, "status": "ok", "query_kind": "summary", "needs_live_frame": False, "scene": scene}
