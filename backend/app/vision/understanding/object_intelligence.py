"""
Curated offline Object Intelligence, structured class-grouped inventory,
spatial proximity reasoning, and grounded Q&A for detected YOLO classes.
Maintains strict separation between cataloged class knowledge and live
bounding-box observations without external APIs or identity inference.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


OBJECT_KNOWLEDGE: Dict[str, Dict[str, Any]] = {
    "person": {
        "name": "Person",
        "category": "human",
        "description": "A human figure visible in front of the camera.",
        "usage": "Active participant in view; no identity or personal attributes are inferred.",
        "characteristics": ["dynamic human presence in frame", "non-identifying bounding region only"],
    },
    "book": {
        "name": "Book",
        "category": "reading",
        "description": "A bound collection of printed or written pages containing text or illustrations.",
        "usage": "Commonly used for reading, studying, note reference, and education.",
        "characteristics": ["rectangular cover or open spine", "often contains printed text scannable via OCR"],
    },
    "cell phone": {
        "name": "Smartphone",
        "category": "electronics",
        "description": "A handheld electronic communication and computing device.",
        "usage": "Commonly used for calls, messaging, web browsing, apps, and photography.",
        "characteristics": ["compact pocket-sized slab", "illuminated glass display surface"],
    },
    "laptop": {
        "name": "Laptop Computer",
        "category": "electronics",
        "description": "A portable hinged computer combining a screen, keyboard, and trackpad.",
        "usage": "Commonly used for programming, document editing, studying, and media tasks.",
        "characteristics": ["clamshell hinged screen and base", "integrated QWERTY keyboard"],
    },
    "bottle": {
        "name": "Bottle",
        "category": "drinkware",
        "description": "A narrow-necked container designed to hold water or other beverages.",
        "usage": "Commonly used for storing, carrying, and pouring liquids.",
        "characteristics": ["cylindrical body with tapered neck or cap", "made of plastic, glass, or insulated metal"],
    },
    "cup": {
        "name": "Cup / Mug",
        "category": "drinkware",
        "description": "An open-top drinking vessel, frequently featuring a side handle.",
        "usage": "Commonly used for drinking hot or cold beverages such as water, tea, or coffee.",
        "characteristics": ["open circular rim", "ceramic, paper, glass, or reusable travel body"],
    },
    "wine glass": {
        "name": "Glass",
        "category": "drinkware",
        "description": "A stemmed drinking glass with a curved bowl.",
        "usage": "Commonly used for serving beverages at meals or gatherings.",
        "characteristics": ["slender stem connecting base to bowl", "transparent glass profile"],
    },
    "bowl": {
        "name": "Bowl",
        "category": "kitchenware",
        "description": "A round, deep vessel for food preparation or serving.",
        "usage": "Commonly used for serving soups, cereals, salads, or mixing ingredients.",
        "characteristics": ["concave open interior", "circular upper rim"],
    },
    "keyboard": {
        "name": "Computer Keyboard",
        "category": "electronics",
        "description": "An input peripheral arranged with tactile alphanumeric and function keys.",
        "usage": "Commonly used for typing text, entering commands, and controlling shortcuts.",
        "characteristics": ["low rectangular desk profile", "grid of distinct keycaps"],
    },
    "mouse": {
        "name": "Computer Mouse",
        "category": "electronics",
        "description": "A handheld pointing device that tracks hand movement across a desk.",
        "usage": "Commonly used to move an on-screen cursor, click controls, and scroll.",
        "characteristics": ["ergonomic palm-sized shell", "left/right click buttons and scroll wheel"],
    },
    "remote": {
        "name": "Remote Control",
        "category": "electronics",
        "description": "A handheld wireless controller featuring push buttons.",
        "usage": "Commonly used to operate televisions, projectors, air conditioners, or media players.",
        "characteristics": ["narrow elongated bar shape", "numeric, directional, and power buttons"],
    },
    "tv": {
        "name": "Monitor / TV Screen",
        "category": "electronics",
        "description": "A large flat-panel electronic display screen.",
        "usage": "Commonly used for viewing computer workspaces, video streams, or presentations.",
        "characteristics": ["wide rectangular bezel and screen", "desk stand or wall-mounted frame"],
    },
    "backpack": {
        "name": "Backpack",
        "category": "bag",
        "description": "A fabric or synthetic carry bag worn with shoulder straps.",
        "usage": "Commonly used for carrying books, laptops, and everyday essentials hands-free.",
        "characteristics": ["zippered main compartments", "dual padded shoulder straps"],
    },
    "handbag": {
        "name": "Handbag / Bag",
        "category": "bag",
        "description": "A portable carry bag held by handles or worn over one shoulder.",
        "usage": "Commonly used for holding personal items such as wallets, keys, and phones.",
        "characteristics": ["flexible pouch or structured tote shape", "top carry handles or shoulder strap"],
    },
    "suitcase": {
        "name": "Suitcase",
        "category": "bag",
        "description": "A structured luggage case designed for packing clothes and travel gear.",
        "usage": "Commonly used for transporting belongings during trips and travel.",
        "characteristics": ["rigid or semi-rigid rectangular body", "telescoping handle or caster wheels"],
    },
    "scissors": {
        "name": "Scissors",
        "category": "tool",
        "description": "A hand tool made of two pivoted metal blades.",
        "usage": "Commonly used for cutting paper, cardboard, fabric, or packaging.",
        "characteristics": ["twin finger-loop handles", "crossing sharpened blades"],
    },
    "chair": {
        "name": "Chair",
        "category": "furniture",
        "description": "A piece of furniture built to support a single seated person.",
        "usage": "Commonly used for sitting at desks, dining tables, or workstations.",
        "characteristics": ["flat seat pan and vertical backrest", "four legs or wheeled pedestal base"],
    },
    "couch": {
        "name": "Couch / Sofa",
        "category": "furniture",
        "description": "A cushioned upholstered bench seat sized for two or more people.",
        "usage": "Commonly used for seating and lounging in living rooms or common areas.",
        "characteristics": ["wide padded seat cushions and backrest", "upholstered armrests"],
    },
    "dining table": {
        "name": "Table / Desk",
        "category": "furniture",
        "description": "A flat horizontal surface raised on legs or a support frame.",
        "usage": "Commonly used as a workspace for laptops, studying, or dining meals.",
        "characteristics": ["broad flat tabletop", "elevated support legs"],
    },
    "bed": {
        "name": "Bed",
        "category": "furniture",
        "description": "A large cushioned frame and mattress used for sleeping or resting.",
        "usage": "Commonly used for sleeping and resting in bedrooms.",
        "characteristics": ["horizontal mattress surface", "pillows, sheets, or headboard"],
    },
    "bench": {
        "name": "Bench",
        "category": "furniture",
        "description": "A long seat designed to hold multiple people side by side.",
        "usage": "Commonly used for seating in hallways, dining areas, or outdoor spaces.",
        "characteristics": ["elongated flat seating plank", "minimal or open frame"],
    },
    "potted plant": {
        "name": "Potted Plant",
        "category": "decor",
        "description": "A live or decorative plant growing in an indoor container.",
        "usage": "Commonly used for interior decoration and bringing greenery indoors.",
        "characteristics": ["foliage or stems above soil", "ceramic, plastic, or terracotta pot"],
    },
    "vase": {
        "name": "Vase",
        "category": "decor",
        "description": "An open vertical decorative vessel.",
        "usage": "Commonly used for holding cut flowers or serving as room decor.",
        "characteristics": ["narrow or flared opening", "ceramic, glass, or metal body"],
    },
    "clock": {
        "name": "Clock / Watch",
        "category": "accessory",
        "description": "A timekeeping instrument with an analog dial or digital display.",
        "usage": "Commonly used for tracking the time of day and managing schedules.",
        "characteristics": ["numbered dial or digital readout", "wall, desk, or wrist form factor"],
    },
    "umbrella": {
        "name": "Umbrella",
        "category": "accessory",
        "description": "A collapsible fabric canopy supported by radial ribs on a shaft.",
        "usage": "Commonly used for shelter from rain or direct sunlight.",
        "characteristics": ["folded cylinder or dome canopy", "curved or straight grip handle"],
    },
    "toothbrush": {
        "name": "Toothbrush",
        "category": "personal_care",
        "description": "A narrow handheld brush fitted with fine bristles at one tip.",
        "usage": "Commonly used for daily oral hygiene and cleaning teeth.",
        "characteristics": ["slender grip handle", "compact bristle head"],
    },
    "fork": {
        "name": "Fork",
        "category": "kitchenware",
        "description": "A dining utensil ending in two or more narrow tines.",
        "usage": "Commonly used for picking up and holding solid food during meals.",
        "characteristics": ["slender handle and multi-prong head", "metallic or reusable utensil profile"],
    },
    "spoon": {
        "name": "Spoon",
        "category": "kitchenware",
        "description": "A dining utensil featuring a shallow oval bowl at the end of a handle.",
        "usage": "Commonly used for eating liquids, soups, cereals, or stirring drinks.",
        "characteristics": ["curved shallow scoop head", "straight handle"],
    },
    "knife": {
        "name": "Knife",
        "category": "kitchenware",
        "description": "A handled cutting tool or table utensil with a flat blade.",
        "usage": "Commonly used for slicing, spreading, or preparing food.",
        "characteristics": ["grip handle joined to a flat blade", "tableware or kitchen prep profile"],
    },
    "apple": {
        "name": "Apple",
        "category": "food",
        "description": "A round edible tree fruit with smooth skin.",
        "usage": "Commonly eaten fresh as a snack or used in baking and cooking.",
        "characteristics": ["spherical slightly tapered fruit", "red, green, or yellow skin"],
    },
    "banana": {
        "name": "Banana",
        "category": "food",
        "description": "A curved elongated tropical fruit enclosed in a yellow peel.",
        "usage": "Commonly eaten fresh as an energy-rich snack or blended in drinks.",
        "characteristics": ["distinctive crescent curve", "smooth peel turning yellow when ripe"],
    },
    "orange": {
        "name": "Orange",
        "category": "food",
        "description": "A round citrus fruit with textured bright orange rind.",
        "usage": "Commonly eaten peeled as fruit or pressed for juice.",
        "characteristics": ["round citrus shape", "dimpled orange skin"],
    },
    "sports ball": {
        "name": "Sports Ball",
        "category": "recreation",
        "description": "A spherical ball used in athletic games and recreation.",
        "usage": "Commonly used for playing sports, tossing, and physical exercise.",
        "characteristics": ["spherical geometry", "stitched leather, rubber, or synthetic panels"],
    },
    "teddy bear": {
        "name": "Stuffed Toy",
        "category": "recreation",
        "description": "A soft plush stuffed bear or companion toy.",
        "usage": "Commonly used as a children's toy or soft bedroom decor.",
        "characteristics": ["soft fabric texture", "rounded limbs and ears"],
    },
    "bicycle": {
        "name": "Bicycle",
        "category": "vehicle",
        "description": "A human-powered two-wheeled pedal vehicle.",
        "usage": "Commonly used for commuting, recreation, and outdoor exercise.",
        "characteristics": ["dual spoked wheels", "triangular frame, saddle, and handlebars"],
    },
    "car": {
        "name": "Car",
        "category": "vehicle",
        "description": "An enclosed four-wheeled passenger motor vehicle.",
        "usage": "Commonly used for road transportation and commuting.",
        "characteristics": ["four tires and glazed cabin", "headlights, doors, and windshields"],
    },
    "dog": {
        "name": "Dog",
        "category": "animal",
        "description": "A domesticated four-legged canine companion animal.",
        "usage": "Commonly kept as a household pet or working animal.",
        "characteristics": ["four-legged posture", "snout, ears, and furry coat"],
    },
    "cat": {
        "name": "Cat",
        "category": "animal",
        "description": "A small domesticated feline companion animal.",
        "usage": "Commonly kept as an indoor or outdoor household pet.",
        "characteristics": ["pointed ears and whiskers", "agile compact feline body"],
    },
    "microwave": {
        "name": "Microwave Oven",
        "category": "appliance",
        "description": "A countertop kitchen box appliance using microwave radiation.",
        "usage": "Commonly used for quickly heating or defrosting prepared food and drinks.",
        "characteristics": ["rectangular metal cabinet", "viewing door and keypad controls"],
    },
    "refrigerator": {
        "name": "Refrigerator",
        "category": "appliance",
        "description": "An insulated tall cooling appliance for perishable food storage.",
        "usage": "Commonly used to preserve groceries, beverages, and fresh ingredients cold.",
        "characteristics": ["tall vertical cabinet doors", "vertical handles in kitchen spaces"],
    },
}

# Preserve backward compatibility for modules importing OBJECT_DESCRIPTIONS
OBJECT_DESCRIPTIONS = OBJECT_KNOWLEDGE

_CLASS_SYNONYMS: Dict[str, str] = {
    "chair": "chair",
    "chairs": "chair",
    "seat": "chair",
    "bottle": "bottle",
    "bottles": "bottle",
    "water bottle": "bottle",
    "cup": "cup",
    "cups": "cup",
    "mug": "cup",
    "mugs": "cup",
    "book": "book",
    "books": "book",
    "phone": "cell phone",
    "phones": "cell phone",
    "cell phone": "cell phone",
    "cell phones": "cell phone",
    "smartphone": "cell phone",
    "smartphones": "cell phone",
    "mobile": "cell phone",
    "laptop": "laptop",
    "laptops": "laptop",
    "computer": "laptop",
    "keyboard": "keyboard",
    "keyboards": "keyboard",
    "mouse": "mouse",
    "mice": "mouse",
    "remote": "remote",
    "remotes": "remote",
    "tv": "tv",
    "monitor": "tv",
    "monitors": "tv",
    "screen": "tv",
    "couch": "couch",
    "sofa": "couch",
    "sofas": "couch",
    "table": "dining table",
    "desk": "dining table",
    "dining table": "dining table",
    "backpack": "backpack",
    "backpacks": "backpack",
    "bag": "handbag",
    "handbag": "handbag",
    "handbags": "handbag",
    "plant": "potted plant",
    "plants": "potted plant",
    "potted plant": "potted plant",
    "bowl": "bowl",
    "bowls": "bowl",
    "person": "person",
    "people": "person",
    "scissors": "scissors",
    "clock": "clock",
    "watch": "clock",
    "umbrella": "umbrella",
    "fork": "fork",
    "spoon": "spoon",
    "knife": "knife",
    "apple": "apple",
    "banana": "banana",
    "orange": "orange",
    "dog": "dog",
    "cat": "cat",
    "car": "car",
    "bicycle": "bicycle",
    "bike": "bicycle",
}


def describe_region(box: Dict[str, Any]) -> str:
    cx = (box["x1"] + box["x2"]) / 2.0
    cy = (box["y1"] + box["y2"]) / 2.0
    horiz = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    vert = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "middle")
    return f"{vert}-{horiz}"


def _box_center(box: Dict[str, Any]) -> Tuple[float, float]:
    return (box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0


def _boxes_overlap(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    return ix2 > ix1 and iy2 > iy1


def _certainty_tier(confidence: Optional[float]) -> str:
    if confidence is None:
        return "uncertain"
    if confidence >= 0.65:
        return "high"
    if confidence >= 0.45:
        return "moderate"
    return "uncertain"


def lookup_object_intelligence(
    label: str,
    confidence: Optional[float] = None,
    region: Optional[str] = None,
    color: Optional[str] = None,
    track_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Return structured curated object facts clearly separated from live visual confidence."""
    norm = (label or "object").strip().lower()
    entry = OBJECT_KNOWLEDGE.get(norm)
    known = entry is not None

    display_name = entry["name"] if entry else norm.capitalize()
    category = entry["category"] if entry else "uncataloged"
    description = (
        entry["description"]
        if entry
        else f"Detected class '{norm}' does not have a detailed entry in the offline object catalog."
    )
    purpose = (
        entry["usage"]
        if entry
        else f"General purpose information for '{norm}' is not available offline."
    )
    characteristics = list(entry["characteristics"]) if entry else []
    certainty = _certainty_tier(confidence)

    return {
        "label": norm,
        "display_name": display_name,
        "category": category,
        "knowledge_known": known,
        "known_facts": {
            "description": description,
            "purpose": purpose,
            "characteristics": characteristics,
        },
        "visual_observation": {
            "confidence": round(float(confidence), 2) if confidence is not None else None,
            "certainty": certainty,
            "region": region,
            "color": color or None,
            "track_id": track_id,
        },
    }


def compute_spatial_relationships(
    detections: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Derive deterministic geometric relationships and proximity links from bounding boxes."""
    if not detections:
        return []

    relations: List[Dict[str, Any]] = []
    top_items = detections[:5]
    for det in top_items:
        bx = det["box"]
        area = max(0.0, (bx["x2"] - bx["x1"]) * (bx["y2"] - bx["y1"]))
        name = OBJECT_KNOWLEDGE.get(str(det["label"]).lower(), {}).get(
            "name", str(det["label"]).capitalize()
        )
        prominence = "foreground" if area >= 0.14 else ("midground" if area >= 0.03 else "background")
        relations.append(
            {
                "subject": name,
                "relation": f"located in {describe_region(bx)} ({prominence})",
                "object": "frame",
                "near": False,
                "description": f"{name} is in the {prominence} ({describe_region(bx)}).",
            }
        )

    for i in range(min(4, len(top_items))):
        for j in range(i + 1, min(5, len(top_items))):
            a, b = top_items[i], top_items[j]
            ax, ay = _box_center(a["box"])
            bx_c, by_c = _box_center(b["box"])
            dist = math.hypot(ax - bx_c, ay - by_c)
            overlaps = _boxes_overlap(a["box"], b["box"])
            is_near = overlaps or dist <= 0.36

            lbl_a = str(a["label"]).lower()
            lbl_b = str(b["label"]).lower()
            name_a = OBJECT_KNOWLEDGE.get(lbl_a, {}).get("name", lbl_a.capitalize())
            name_b = OBJECT_KNOWLEDGE.get(lbl_b, {}).get("name", lbl_b.capitalize())

            if overlaps:
                rel = "overlaps or is next to"
            elif abs(ax - bx_c) >= abs(ay - by_c) and abs(ax - bx_c) > 0.12:
                rel = "is to the left of" if ax < bx_c else "is to the right of"
            elif abs(ay - by_c) > 0.12:
                rel = "is above" if ay < by_c else "is below"
            else:
                rel = "is near"

            relations.append(
                {
                    "subject": name_a,
                    "subject_label": lbl_a,
                    "relation": rel,
                    "object": name_b,
                    "object_label": lbl_b,
                    "near": is_near,
                    "distance": round(dist, 3),
                    "description": f"{name_a} {rel} {name_b}.",
                }
            )
            if len(relations) >= 12:
                return relations

    return relations


def build_object_inventory(detections: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Group live detections or active tracks into structured counts, positions, and intelligence."""
    det_list = list(detections)
    counts_map: Dict[str, Dict[str, Any]] = {}
    enriched_items: List[Dict[str, Any]] = []

    for det in det_list:
        label = str(det.get("label") or "object").strip().lower()
        conf = float(det.get("confidence", 0.0))
        box = det.get("box") or {}
        region = det.get("region") or (describe_region(box) if "x1" in box else "unknown")
        tid = det.get("track_id")
        intel = lookup_object_intelligence(label, confidence=conf, region=region, track_id=tid)

        enriched_items.append(
            {
                "label": label,
                "display_name": intel["display_name"],
                "confidence": round(conf, 2),
                "region": region,
                "track_id": tid,
                "box": box,
                "intelligence": intel,
            }
        )

        grp = counts_map.get(label)
        if grp is None:
            grp = {
                "label": label,
                "display_name": intel["display_name"],
                "count": 0,
                "regions": [],
                "track_ids": [],
                "max_confidence": round(conf, 2),
                "knowledge_known": intel["knowledge_known"],
                "purpose": intel["known_facts"]["purpose"],
                "characteristics": intel["known_facts"]["characteristics"],
            }
            counts_map[label] = grp

        grp["count"] += 1
        grp["max_confidence"] = max(grp["max_confidence"], round(conf, 2))
        if region not in grp["regions"]:
            grp["regions"].append(region)
        if tid is not None and tid not in grp["track_ids"]:
            grp["track_ids"].append(tid)

    by_class = sorted(
        counts_map.values(),
        key=lambda item: (-item["count"], -item["max_confidence"], item["label"]),
    )
    spatial = compute_spatial_relationships(
        [item for item in enriched_items if isinstance(item.get("box"), dict) and "x1" in item["box"]]
    )
    near_pairs = [r["description"] for r in spatial if r.get("near") and r.get("object") != "frame"]

    return {
        "total_count": len(det_list),
        "by_class": by_class,
        "items": enriched_items,
        "near_pairs": near_pairs,
    }


def _extract_target_class(question_lower: str) -> Optional[str]:
    """Match any COCO class noun or plural alias referenced inside a natural-language question."""
    for alias in sorted(_CLASS_SYNONYMS.keys(), key=len, reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", question_lower):
            return _CLASS_SYNONYMS[alias]
    # Also check raw catalog keys directly
    for key in sorted(OBJECT_KNOWLEDGE.keys(), key=len, reverse=True):
        if re.search(r"\b" + re.escape(key) + r"s?\b", question_lower):
            return key
    return None


def _pluralize(name: str, count: int) -> str:
    lower = name.lower()
    if count == 1:
        return lower
    if lower.endswith(("s", "x", "z", "ch", "sh")):
        return lower + "es"
    return lower + "s"


def answer_object_question(
    question: str,
    active_items: List[Dict[str, Any]],
    recent_items: Optional[List[Dict[str, Any]]] = None,
    has_live_frame: bool = False,
) -> Dict[str, Any]:
    """
    Answer contextual questions about currently detected objects:
    - visibility / inventory
    - class-specific or total counts
    - object positions / locations
    - common purpose & characteristics
    - spatial proximity ("near each other" / "near the X")
    """
    q = (question or "").strip()
    q_lower = q.lower()
    target_class = _extract_target_class(q_lower)
    inventory = build_object_inventory(active_items)
    intelligence_items = [item["intelligence"] for item in inventory["items"][:6]]

    is_count = bool(re.search(r"\b(how many|count|number of)\b", q_lower))
    is_location = bool(re.search(r"\b(where is|where are|find the|locate the|location of)\b", q_lower))
    is_proximity = any(
        p in q_lower
        for p in ("near each other", "close to each other", "next to", "beside", "what is near", "which objects are near")
    )
    is_purpose = any(
        p in q_lower
        for p in ("commonly used for", "used for", "purpose", "characteristics", "what does a", "what is this object", "tell me about")
    )

    query_kind = (
        "count"
        if is_count
        else "location"
        if is_location
        else "proximity"
        if is_proximity
        else "purpose"
        if is_purpose
        else "inventory"
    )

    # No active detections currently available in visual memory
    if not active_items:
        # Pure general purpose question naming a specific class can still share curated catalog knowledge honestly
        if is_purpose and target_class:
            intel = lookup_object_intelligence(target_class)
            speech = (
                f"I don't currently see a {intel['display_name'].lower()} in active detections, "
                f"but from offline object knowledge: {intel['known_facts']['purpose']}"
            )
            return {
                "speech": speech,
                "status": "ok",
                "query_kind": query_kind,
                "needs_live_frame": has_live_frame,
                "inventory": inventory,
                "intelligence_items": [intel],
            }

        history_note = ""
        if recent_items:
            last = recent_items[-1]
            history_note = (
                f" Earlier in this session, a {last['label']} (#{last['track_id']}) was seen in {last['last_region']}, "
                "but it is no longer in current view."
            )

        if target_class:
            disp = OBJECT_KNOWLEDGE.get(target_class, {}).get("name", target_class).lower()
            speech = (
                f"I cannot currently see any {disp} because there are no active detections in the current view."
                + history_note
            )
        else:
            speech = (
                "No objects are currently detected in active tracking memory."
                + history_note
                + " Enable Object Recognition or ask with an active camera view."
            )

        return {
            "speech": speech,
            "status": "empty",
            "query_kind": query_kind,
            "needs_live_frame": has_live_frame,
            "inventory": inventory,
            "intelligence_items": [],
        }

    # 1. Count questions
    if is_count:
        if target_class:
            matched = [it for it in inventory["items"] if it["label"] == target_class]
            disp = OBJECT_KNOWLEDGE.get(target_class, {}).get("name", target_class)
            cnt = len(matched)
            noun = _pluralize(disp, cnt)
            if cnt == 0:
                others = ", ".join(f"{c['count']} {_pluralize(c['display_name'], c['count'])}" for c in inventory["by_class"][:4])
                speech = f"I currently see 0 {noun}. Active detections show: {others}."
            else:
                locs = ", ".join(
                    f"{'#' + str(m['track_id']) + ' ' if m['track_id'] is not None else ''}in {m['region']}"
                    for m in matched[:4]
                )
                speech = f"I currently see {cnt} {noun} ({locs})."
        else:
            summary_parts = [
                f"{c['count']} {_pluralize(c['display_name'], c['count'])}"
                for c in inventory["by_class"][:5]
            ]
            speech = f"I currently detect {inventory['total_count']} object(s): {', '.join(summary_parts)}."
        return {
            "speech": speech,
            "status": "ok",
            "query_kind": query_kind,
            "needs_live_frame": False,
            "inventory": inventory,
            "intelligence_items": intelligence_items,
        }

    # 2. Location questions
    if is_location:
        if target_class:
            matched = [it for it in inventory["items"] if it["label"] == target_class]
            disp = OBJECT_KNOWLEDGE.get(target_class, {}).get("name", target_class).lower()
            if not matched:
                recent_match = next(
                    (r for r in reversed(recent_items or []) if str(r.get("label", "")).lower() == target_class),
                    None,
                )
                if recent_match:
                    speech = (
                        f"No {disp} is currently visible, though one (#{recent_match['track_id']}) "
                        f"was last seen in {recent_match['last_region']} before leaving the frame."
                    )
                else:
                    speech = f"I cannot currently see any {disp} in the camera view."
            elif len(matched) == 1:
                m = matched[0]
                tid_str = f" (#{m['track_id']})" if m["track_id"] is not None else ""
                conf_pct = int(round(m["confidence"] * 100))
                speech = f"The {disp}{tid_str} is located in {m['region']} ({conf_pct}% confidence)."
            else:
                locs = "; ".join(
                    f"#{m['track_id']} in {m['region']}" if m["track_id"] is not None else m["region"]
                    for m in matched[:4]
                )
                speech = f"I see {len(matched)} {_pluralize(disp, len(matched))}: {locs}."
        else:
            locs = "; ".join(
                f"{it['display_name']} ({it['region']})" for it in inventory["items"][:5]
            )
            speech = f"Current object locations: {locs}."
        return {
            "speech": speech,
            "status": "ok",
            "query_kind": query_kind,
            "needs_live_frame": False,
            "inventory": inventory,
            "intelligence_items": intelligence_items,
        }

    # 3. Spatial proximity questions
    if is_proximity:
        if inventory["total_count"] < 2:
            speech = "Fewer than two objects are currently detected, so I cannot identify nearby object pairs yet."
        elif target_class:
            target_disp = OBJECT_KNOWLEDGE.get(target_class, {}).get("name", target_class)
            spatial = compute_spatial_relationships(
                [it for it in inventory["items"] if isinstance(it.get("box"), dict) and "x1" in it["box"]]
            )
            rel_hits = [
                r["description"]
                for r in spatial
                if r.get("near")
                and r.get("object") != "frame"
                and (r.get("subject_label") == target_class or r.get("object_label") == target_class)
            ]
            if rel_hits:
                speech = f"Near the {target_disp.lower()}: {' '.join(rel_hits[:3])}"
            else:
                speech = f"No other detected objects appear closely adjacent to the {target_disp.lower()} right now."
        elif inventory["near_pairs"]:
            speech = f"Objects observed near each other: {' '.join(inventory['near_pairs'][:3])}"
        else:
            speech = "Detected objects appear spatially separated across the frame rather than closely adjacent."
        return {
            "speech": speech,
            "status": "ok",
            "query_kind": query_kind,
            "needs_live_frame": False,
            "inventory": inventory,
            "intelligence_items": intelligence_items,
        }

    # 4. Purpose / characteristics intelligence questions
    if is_purpose:
        chosen_item: Optional[Dict[str, Any]] = None
        if target_class:
            chosen_item = next(
                (it for it in inventory["items"] if it["label"] == target_class),
                None,
            )
        if chosen_item is None and not target_class:
            non_person = [it for it in inventory["items"] if it["label"] != "person"]
            candidates = non_person or inventory["items"]
            chosen_item = max(candidates, key=lambda it: it["confidence"])

        if chosen_item is not None:
            intel = chosen_item["intelligence"]
            obs = intel["visual_observation"]
            facts = intel["known_facts"]
            conf_pct = int(round((obs["confidence"] or 0.0) * 100))
            certainty_note = (
                "Visual match certainty is low/uncertain; "
                if obs["certainty"] == "uncertain"
                else ""
            )
            char_note = (
                f" Typical traits: {', '.join(facts['characteristics'])}."
                if facts["characteristics"]
                else ""
            )
            speech = (
                f"{certainty_note}Detected a {intel['display_name']} in {obs['region']} ({conf_pct}% confidence). "
                f"{facts['purpose']}{char_note}"
            )
            return {
                "speech": speech,
                "status": "uncertain" if obs["certainty"] == "uncertain" or not intel["knowledge_known"] else "ok",
                "query_kind": query_kind,
                "needs_live_frame": False,
                "inventory": inventory,
                "intelligence_items": [intel],
            }

        # Asked about a specific un-detected class's purpose -> give honest offline class knowledge
        intel = lookup_object_intelligence(target_class or "object")
        speech = (
            f"No {intel['display_name'].lower()} is currently detected in view, "
            f"though generally: {intel['known_facts']['purpose']}"
        )
        return {
            "speech": speech,
            "status": "ok",
            "query_kind": query_kind,
            "needs_live_frame": False,
            "inventory": inventory,
            "intelligence_items": [intel],
        }

    # 5. General visibility / structured inventory summary
    parts = [
        f"{c['count']} {_pluralize(c['display_name'], c['count'])} ({', '.join(c['regions'][:2])})"
        for c in inventory["by_class"][:5]
    ]
    speech = f"I can currently see {inventory['total_count']} tracked object(s): {'; '.join(parts)}."
    return {
        "speech": speech,
        "status": "ok",
        "query_kind": "inventory",
        "needs_live_frame": False,
        "inventory": inventory,
        "intelligence_items": intelligence_items,
    }
