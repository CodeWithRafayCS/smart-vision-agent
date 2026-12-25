"""
Jarvis Natural Conversational AI Agent for Smart Vision AI.
Structured intent-resolution layer separating entity extraction, query vs action
classification, deterministic conflict handling, and bounded compound-command execution.
All filter definitions and bounds load from the canonical shared/config/filter_catalog.json.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel

from backend.app.agent.gemini_service import gemini_service
from backend.app.agent.tools import (
    ApplicationAction,
    CATALOG_DATA,
    MAX_WORKFLOW_STEPS,
    SCALE_MAX,
    SCALE_MIN,
    ToolValidator,
    WORKFLOW_TIMEOUT_SECONDS,
)
from backend.app.core.config import settings
from backend.app.vision.object_detection.memory import (
    MemoryQueryType,
    visual_memory_manager,
)
from backend.app.vision.understanding.document_intelligence import answer_document_question
from backend.app.vision.understanding.object_intelligence import answer_object_question
from backend.app.vision.understanding.scene_intelligence import answer_scene_question


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant" | "system"
    content: str


class JarvisResponse(BaseModel):
    speech: str
    action: Optional[ApplicationAction] = None
    actions: Optional[List[ApplicationAction]] = None
    action_executed: bool = False
    context: Dict[str, Any] = {}


@dataclass(frozen=True)
class FilterMeta:
    filter_id: str
    display_name: str
    category: str


FILTER_CATALOG: Dict[str, FilterMeta] = {
    item["id"]: FilterMeta(
        item["id"],
        item["name"],
        item["jarvis_category"],
    )
    for item in CATALOG_DATA["filters"]
}

CATEGORY_VARIANTS: Dict[str, List[str]] = {
    k: list(v) for k, v in CATALOG_DATA["category_variants"].items()
}

ALL_FILTER_CYCLE: List[str] = list(CATALOG_DATA["filter_cycle"])

GLASSES_STYLES: List[str] = [item["id"] for item in CATALOG_DATA["glasses_styles"]]
GLASSES_STYLE_NAMES: Dict[str, str] = {
    item["id"]: item["name"] for item in CATALOG_DATA["glasses_styles"]
}

DIFFERENCE_WORDS = (
    "different",
    "another",
    "other",
    "next",
    "new",
    "switch",
    "change",
    "swap",
    "cycle",
    "something else",
    "try another",
    "not this",
    "not these",
    "different one",
    "another one",
)

STOP_SPEECH_PHRASES = (
    "stop talking",
    "stop speaking",
    "be quiet",
    "shut up",
    "silence",
    "hush",
    "cancel speech",
)

OPEN_CAMERA_PHRASES = (
    "open camera",
    "open the camera",
    "open cam",
    "open webcam",
    "open the webcam",
    "start camera",
    "start the camera",
    "start webcam",
    "start the webcam",
    "turn on camera",
    "turn on the camera",
    "turn on webcam",
    "turn on the webcam",
    "show camera",
    "show the camera",
    "enable camera",
    "launch camera",
    "activate camera",
)

CLOSE_CAMERA_PHRASES = (
    "close camera",
    "close the camera",
    "close cam",
    "close webcam",
    "close the webcam",
    "stop camera",
    "stop the camera",
    "stop webcam",
    "stop the webcam",
    "turn off camera",
    "turn off the camera",
    "turn off webcam",
    "turn off the webcam",
    "hide camera",
    "hide the camera",
    "disable camera",
    "deactivate camera",
    "shut down camera",
)

SEGMENT_PHRASES = (
    "segment",
    "segmentation",
    "show masks",
    "show mask",
    "show live masks",
    "live masks",
    "segmentation mask",
    "segmentation masks",
    "highlight objects",
    "outline objects",
    "mask objects",
)

POSE_PHRASES = (
    "pose estimation",
    "body pose",
    "estimate pose",
    "estimate my pose",
    "detect pose",
    "detect my pose",
    "show pose",
    "show my pose",
    "live pose",
    "my pose",
    "check my posture",
    "check posture",
    "show skeleton",
    "show my skeleton",
    "body skeleton",
    "body keypoints",
    "run pose",
    "yolo pose",
)

CLASSIFY_PHRASES = (
    "classify this",
    "classify image",
    "classify the image",
    "classify frame",
    "classify the frame",
    "classify scene",
    "classify the scene",
    "run classification",
    "image classification",
    "top class",
)

YOLO_LIVE_WORDS = ("live", "continuous", "real time", "realtime", "keep showing", "overlay")

YOLO_HELP_PHRASES = (
    "what yolo models",
    "which yolo models",
    "what ultralytics",
    "what is segmentation",
    "what is pose estimation",
    "what can yolo do",
)

BG_BLUR_PHRASES = (
    "blur background",
    "blur my background",
    "blur the background",
    "studio blur",
    "portrait blur",
    "enable blur",
    "turn on blur",
    "background blur",
)

BG_VIOLET_PHRASES = (
    "violet backdrop",
    "violet background",
    "purple backdrop",
    "purple background",
    "dark backdrop",
    "hide background",
    "hide my background",
    "replace background",
)

BG_OFF_PHRASES = (
    "clear background",
    "remove blur",
    "stop blur",
    "turn off blur",
    "disable blur",
    "normal background",
    "background off",
    "no background effect",
    "remove backdrop",
    "clear backdrop",
)

FACE_DETECT_PHRASES = (
    "detect faces",
    "detect face",
    "how many faces",
    "count faces",
    "find faces",
    "blazeface",
)

MOTIONSENSE_ON_PHRASES = (
    "motion sense",
    "motionsense",
    "neon skeleton",
    "start motion tracking",
    "show skeleton",
    "show neon skeleton",
    "enable skeleton",
    "skeleton tracking",
    "glow skeleton",
)

MOTIONSENSE_OFF_PHRASES = (
    "stop motion sense",
    "stop motionsense",
    "hide skeleton",
    "turn off skeleton",
    "turn off neon skeleton",
    "disable skeleton",
    "stop skeleton",
    "remove skeleton",
)

AIR_DRAW_ON_PHRASES = (
    "air draw",
    "air drawing",
    "finger draw",
    "draw in the air",
    "start drawing",
    "enable drawing",
    "turn on drawing",
)

AIR_DRAW_OFF_PHRASES = (
    "stop drawing",
    "stop air drawing",
    "stop air draw",
    "disable drawing",
    "turn off drawing",
    "exit drawing",
)

CLEAR_DRAWING_PHRASES = (
    "clear drawing",
    "clear air drawing",
    "erase drawing",
    "erase all",
    "wipe drawing",
)

UNDO_DRAWING_PHRASES = (
    "undo drawing",
    "undo stroke",
    "undo last stroke",
    "undo draw",
)

NEXT_BRUSH_COLOR_PHRASES = (
    "change brush color",
    "next brush color",
    "change color",
    "next color",
    "switch color",
    "change brush colour",
)

SCREENSHOT_PHRASES = (
    "take screenshot",
    "take a screenshot",
    "capture screenshot",
    "save screenshot",
    "take photo",
    "take a photo",
    "take picture",
    "take a picture",
    "capture photo",
    "snap photo",
    "snap a photo",
)

RECORD_START_PHRASES = (
    "start recording",
    "record video",
    "start video recording",
    "begin recording",
)

RECORD_STOP_PHRASES = (
    "stop recording",
    "end recording",
    "finish recording",
    "stop video recording",
)

LOCATION_AR_ON_PHRASES = (
    "location ar",
    "start location ar",
    "show ar compass",
    "ar compass",
    "enable location ar",
    "gps ar",
)

LOCATION_AR_OFF_PHRASES = (
    "stop location ar",
    "hide ar compass",
    "turn off location ar",
    "disable location ar",
    "stop ar compass",
)

MYSTIC_MODE_ON_PHRASES = (
    "activate mystic mode",
    "enable mystic mode",
    "start mystic mode",
    "turn on mystic mode",
    "open mystic mode",
    "mystic vfx",
    "activate vfx mode",
    "enable vfx mode",
)

MYSTIC_MODE_OFF_PHRASES = (
    "deactivate mystic mode",
    "disable mystic mode",
    "stop mystic mode",
    "turn off mystic mode",
    "exit mystic mode",
    "close mystic mode",
)

MYSTIC_CLEAR_PHRASES = (
    "deactivate all spells",
    "disable all spells",
    "clear all spells",
    "clear spells",
    "stop all spells",
    "cancel all spells",
    "dismiss all spells",
    "clear mystic spells",
)

MYSTIC_SPELL_ALIASES = (
    (("summon the energy shield", "summon energy shield", "energy shield", "hex shield", "activate shield", "summon shield", "raise shield"), "shield"),
    (("open portal", "open the portal", "dimensional portal", "summon portal", "activate portal", "create portal"), "portal"),
    (("charge energy", "charge the energy", "energy core", "charge core", "summon energy core"), "energy_core"),
    (("energy beam", "fire energy beam", "fire beam", "launch beam", "activate beam"), "energy_beam"),
    (("arcane mandala", "summon mandala", "show mandala", "activate mandala", "magic circle", "spell circle"), "mandala"),
    (("palm repulsor", "activate repulsor", "energy repulsor", "repulsor blast", "repulsor"), "repulsor"),
    (("energy web", "web projectile", "shoot web", "activate web", "deploy web"), "web"),
    (("activate lightning", "storm discharge", "summon lightning", "lightning discharge", "cast lightning"), "lightning"),
    (("rune carousel", "open carousel", "show carousel", "floating carousel", "card carousel"), "carousel"),
    (("cube assembly", "3d assembly", "open assembly", "show assembly", "disassemble cube", "assemble cube"), "assembly"),
)

MYSTIC_ELEMENT_ALIASES = (
    (("switch to ice", "ice element", "frost mode", "use ice", "change to ice"), "ice"),
    (("switch to fire", "fire element", "flame mode", "use fire", "change to fire"), "fire"),
    (("switch to lightning", "lightning element", "storm mode", "use lightning", "change to lightning"), "lightning"),
    (("switch to water", "water element", "use water", "change to water"), "water"),
    (("switch to wind", "wind element", "use wind", "change to wind"), "wind"),
    (("switch to arcane", "arcane element", "gold element", "use arcane", "change to arcane"), "arcane"),
)

STUDIO_EXPERIENCE_ALIASES = (
    (("air strings", "air harp", "guitar strings", "string mode"), "air_strings"),
    (("air scribbles", "air scribble", "air synth", "music loop", "sequencer"), "air_scribbles"),
    (("cat's cradle", "cats cradle", "neon cradle", "neon strings"), "cats_cradle"),
    (("x-ray mirror", "xray mirror", "x ray mirror", "anatomy viewer", "xray", "x-ray", "x ray"), "xray_mirror"),
)

STUDIO_EXPERIENCE_OFF_PHRASES = (
    "close air strings",
    "stop air strings",
    "exit air strings",
    "close air scribbles",
    "stop air scribbles",
    "close cat's cradle",
    "close cats cradle",
    "stop cat's cradle",
    "close x-ray",
    "close xray",
    "stop x-ray",
    "stop xray",
    "exit x-ray",
    "exit xray",
    "close anatomy",
)

REMOVE_PHRASES = (
    "remove filter",
    "remove the filter",
    "remove this",
    "remove it",
    "remove them",
    "take it off",
    "take them off",
    "take off",
    "take off sunglasses",
    "take off glasses",
    "take off hat",
    "clear filter",
    "clear filters",
    "clear overlays",
    "clear overlay",
    "no filter",
)

DOCUMENT_QUERY_PHRASES = (
    "what does this document say",
    "what does the document say",
    "summarize this page",
    "summarise this page",
    "summarize this document",
    "summarise this document",
    "what is the document about",
    "what is this document about",
    "what dates are mentioned",
    "what date is mentioned",
    "what is the total amount",
    "total amount shown",
    "amount shown",
    "missing or unreadable",
    "what is unreadable",
    "what information is missing",
)

OCR_QUERY_PHRASES = (
    "read this",
    "read text",
    "read the text",
    "read the title",
    "what does it say",
    "what is written",
    "extract text",
    "scan text",
    "read label",
    "what text is visible",
    "text in the environment",
    "ocr",
)

SCENE_QUERY_PHRASES = (
    "describe the scene",
    "describe everything happening",
    "everything happening in this scene",
    "analyze the scene",
    "analyse the scene",
    "understand the scene",
    "scene summary",
    "explain the scene",
    "spatial layout",
    "what is around me",
    "what is happening",
    "what's happening",
    "whats happening",
    "describe what you see",
    "tell me what you see",
    "show me what you see",
    "check my camera",
    "see my camera",
    "analyze my camera",
    "analyse my camera",
    "look around",
    "what is in the room",
    "what's in the room",
    "whats in the room",
)

SCENE_CONTEXT_FOLLOWUP_PHRASES = (
    "main activity",
    "activity suggested",
    "suggested activity",
    "what activity",
    "has anything changed",
    "anything changed since",
    "changed since the previous",
    "since the previous observation",
    "since last observation",
)

MEMORY_CLEAR_PHRASES = (
    "clear visual memory",
    "reset visual memory",
    "clear tracking memory",
    "reset tracking memory",
    "forget visual memory",
    "clear memory",
    "forget what you saw",
)

MEMORY_CURRENT_OBJECTS_PHRASES = (
    "what objects can you currently see",
    "what objects do you currently see",
    "what objects are currently visible",
    "currently visible objects",
    "currently tracked objects",
    "what are you tracking",
    "which objects are tracked",
)

OBJECT_PROXIMITY_PHRASES = (
    "which objects are near each other",
    "what objects are near each other",
    "objects near each other",
    "objects close to each other",
    "what is near the",
    "what is next to",
    "what is beside",
)

OBJECT_PURPOSE_PHRASES = (
    "commonly used for",
    "what is this object commonly used for",
    "purpose of",
    "characteristics of",
    "tell me about the",
)

OBJECT_VISIBILITY_PHRASES = (
    "what objects are visible",
    "list visible objects",
    "object inventory",
)

MEMORY_MOVED_OBJECTS_PHRASES = (
    "which objects have moved",
    "what objects have moved",
    "what objects moved",
    "which objects moved",
    "what has moved",
    "what moved",
    "has anything moved",
    "did anything move",
)

MEMORY_LAST_OBJECT_PHRASES = (
    "where was the last detected object",
    "where was the last object",
    "what was the last detected object",
    "last detected object",
    "last seen object",
    "where was it last seen",
    "last known location",
)

MEMORY_RECENT_EVENTS_PHRASES = (
    "what appeared recently",
    "what disappeared recently",
    "what changed recently",
    "recent scene events",
    "recent visual events",
    "recent events",
    "what did you see earlier",
    "what was in the scene",
    "what disappeared",
    "what appeared",
)

RESET_SESSION_PHRASES = (
    "reset conversation",
    "reset session",
    "start over",
    "clear chat",
    "clear conversation",
    "forget this chat",
    "new conversation",
)

GESTURE_HELP_PHRASES = (
    "what gestures",
    "which gestures",
    "list gestures",
    "available gestures",
    "gesture help",
    "how do gestures work",
    "supported gestures",
)

FOLLOWUP_PHRASES = (
    "tell me more",
    "more details",
    "explain more",
    "what about it",
    "what about that",
    "what about the document",
    "that object",
    "this object again",
    "the document again",
    "read it again",
    "summarize it",
    "summarise it",
    "what is it used for",
    "where is it",
    "did it move",
)

SPATIAL_REGION_ALIASES: Dict[str, tuple[str, ...]] = {
    "left": ("on the left", "to the left", "left side", "left hand side"),
    "right": ("on the right", "to the right", "right side", "right hand side"),
    "center": ("in the center", "in the centre", "in the middle", "center of"),
    "top": ("at the top", "top of", "upper part"),
    "bottom": ("at the bottom", "bottom of", "lower part"),
}

MAX_HISTORY_ITEM_CHARS = 240

VISUAL_QUESTION_PHRASES = (
    "what am i holding",
    "what is in my hand",
    "whats in my hand",
    "what's in my hand",
    "identify this",
    "identify this object",
    "identify this book",
    "identify object",
    "identify it",
    "identify",
    "recognize this",
    "recognize object",
    "recognise this",
    "what is this",
    "what's this",
    "whats this",
    "what is that",
    "what's that",
    "whats that",
    "what is this object",
    "what object is this",
    "what object is that",
    "what is in front of me",
    "what is in front of the camera",
    "explain this",
    "what is this device used for",
    "what is this object used for",
    "analyze this",
    "analyse this",
    "inspect this",
    "scan object",
    "scan camera",
    "what can you see",
    "what do you see",
    "can you see me",
    "do you see me",
    "can you see",
    "do you see",
    "see me",
    "look at me",
    "look at this",
    "look at that",
    "look at the camera",
    "look through the camera",
    "what am i wearing",
    "what's in front of me",
    "whats in front of me",
    "describe me",
    "check this",
    "check what i",
    "what do you see",
    "what are you seeing",
    "tell me what you see",
    "look at this",
    "check the camera",
    "how many objects",
    "what color is this",
    "what colour is this",
)

INVENTORY_QUERY_MARKERS = (
    "what glasses",
    "which glasses",
    "which sunglasses",
    "what sunglasses",
    "all glasses",
    "multiple glasses",
    "list glasses",
    "what hats",
    "which hats",
    "all hats",
    "multiple hats",
    "list hats",
    "show me all",
    "list filters",
    "available filters",
    "what filters",
    "which filters",
    "show me all available filters",
    "do you have",
    "what options",
    "which options",
    "are available",
    "can i try",
    "can i wear",
)

# Specific filter aliases ordered/scored by phrase specificity (longer matches win deterministically)
SPECIFIC_FILTER_ALIASES: List[tuple[str, str]] = [
    ("cyber animatronic eyes", "animatronic_eyes"),
    ("animatronic eyes", "animatronic_eyes"),
    ("animatronic", "animatronic_eyes"),
    ("cyber eyes", "animatronic_eyes"),
    ("robot eyes", "animatronic_eyes"),
    ("2d sunglasses", "glasses"),
    ("2d glasses", "glasses"),
    ("2d shades", "glasses"),
    ("low-poly sunglasses", "free_sunglasses"),
    ("low poly sunglasses", "free_sunglasses"),
    ("lowpoly", "free_sunglasses"),
    ("low-poly", "free_sunglasses"),
    ("low poly", "free_sunglasses"),
    ("classic 3d glasses", "glasses3d"),
    ("cowboy hat", "cowboy_hat"),
    ("western hat", "cowboy_hat"),
    ("cowboy", "cowboy_hat"),
    ("military beret", "military_hat"),
    ("officer beret", "military_hat"),
    ("military hat", "military_hat"),
    ("officer hat", "military_hat"),
    ("army hat", "military_hat"),
    ("beret", "military_hat"),
    ("baseball cap", "cap"),
    ("cap", "cap"),
    ("king's crown", "kings_crown"),
    ("kings crown", "kings_crown"),
    ("royal crown", "kings_crown"),
    ("crown me", "kings_crown"),
    ("crown", "kings_crown"),
    ("2d fedora hat", "hat_2d"),
    ("2d fedora", "hat_2d"),
    ("fedora hat", "hat_2d"),
    ("fedora", "hat_2d"),
    ("2d hat", "hat_2d"),
    ("classic top hat", "hat"),
    ("top hat", "hat"),
    ("classic hat", "hat"),
    ("2d moustache", "mustache_2d"),
    ("2d mustache", "mustache_2d"),
    ("bubble moustache", "bubble_mustache"),
    ("bubble mustache", "bubble_mustache"),
    ("pubg beard", "pubg_beard"),
    ("tactical s7 beard", "pubg_beard"),
    ("tactical beard", "pubg_beard"),
    ("churs ritual mask", "churs_mask"),
    ("ritual mask", "churs_mask"),
    ("churs", "churs_mask"),
    ("band skynd mask", "skynd_mask"),
    ("skynd mask", "skynd_mask"),
    ("father mask", "skynd_mask"),
    ("skull mask", "skynd_mask"),
    ("skynd", "skynd_mask"),
    ("tactical shemagh helmet", "shemagh_helmet"),
    ("tactical helmet", "shemagh_helmet"),
    ("tactical mask", "shemagh_helmet"),
    ("shemagh", "shemagh_helmet"),
    ("knight visor helmet", "grotesque_helmet"),
    ("grotesque", "grotesque_helmet"),
    ("knight", "grotesque_helmet"),
    ("visor", "grotesque_helmet"),
    ("bunny ears headband", "bunny_ears"),
    ("bunny ears", "bunny_ears"),
    ("bunny", "bunny_ears"),
    ("werewolf ears", "werewolf_ears"),
    ("werewolf", "werewolf_ears"),
    ("magical unicorn horn", "unicorn_horn"),
    ("unicorn horn", "unicorn_horn"),
    ("unicorn", "unicorn_horn"),
    ("deer ear headphones", "headphone"),
    ("gaming headset", "headphone"),
    ("headphones", "headphone"),
    ("headset", "headphone"),
    ("deer ears", "headphone"),
    ("military armor", "military_armor"),
    ("combat armor", "military_armor"),
    ("body armor", "military_armor"),
    ("armor", "military_armor"),
    ("angel wings", "wings"),
    ("wings", "wings"),
]

CATEGORY_ALIASES: Dict[str, tuple[str, ...]] = {
    "glasses": ("glasses", "specs", "spectacles", "sunglasses", "shades", "eyewear"),
    "hats": ("hat", "hats", "headwear"),
    "mustaches": ("moustache", "mustache", "mustaches", "moustaches"),
    "beards": ("beard", "beards", "full beard"),
    "helmets": ("helmet", "helmets"),
    "masks": ("face mask", "medical mask", "mask", "masks"),
    "ears": ("ears", "animal ears", "headband"),
}

CATEGORY_DEFAULT_ID: Dict[str, tuple[str, str]] = {
    "glasses": ("glasses_only", "glasses3d"),
    "hats": ("hats", "hat"),
    "mustaches": ("mustaches", "mustache_3d"),
    "beards": ("beards", "full_beard"),
    "helmets": ("helmets", "shemagh_helmet"),
    "masks": ("masks_only", "face_mask"),
    "ears": ("ears", "bunny_ears"),
}

UNAVAILABLE_FILTER_KEYWORDS = (
    "cat filter",
    "cat ears",
    "astronaut helmet",
    "astronaut",
    "space helmet",
    "iron man",
    "batman",
    "dog filter",
    "puppy ears",
    "pirate hat",
    "spiderman",
    "dinosaur",
)

STYLE_ALIASES: Dict[str, tuple[str, ...]] = {
    "woodgrain": ("woodgrain", "wooden", "wood finish", "brown wood"),
    "gold_luxury": ("gold", "golden", "gold luxury", "polished gold"),
    "cyber_tint": ("cyber", "cyan", "neon", "cyber tint"),
    "classic_black": ("matte black", "classic black", "black frame"),
}

MODE_ALIASES: Dict[str, tuple[str, ...]] = {
    "body": ("body tracking", "turn on body tracking", "enable body tracking", "body mode"),
    "filters": ("face tracking", "filters mode", "turn on filters", "face mode"),
    "objects": ("object detection", "detect objects", "object mode", "turn on object detection"),
    "gestures": ("gesture mode", "hand gestures", "gestures"),
    "preview": ("preview mode", "camera preview"),
}

SCALE_UP_WORDS = (
    "make it bigger",
    "make them bigger",
    "bigger",
    "larger",
    "scale up",
    "increase size",
    "enlarge",
    "make my glasses bigger",
    "make my glasses slightly bigger",
    "make glasses bigger",
    "make the glasses bigger",
    "make hat bigger",
)

SCALE_DOWN_WORDS = (
    "make it smaller",
    "make them smaller",
    "smaller",
    "scale down",
    "decrease size",
    "shrink",
    "tiny",
    "slight smaller",
    "make glasses smaller",
    "make my glasses smaller",
)

MOVE_DOWN_WORDS = (
    "move it down",
    "move them down",
    "move down",
    "move the moustache down a little",
    "move the mustache down a little",
    "down a little",
    "lower it",
    "lower them",
    "lower",
)

MOVE_UP_WORDS = (
    "move it up",
    "move them up",
    "move up",
    "higher",
    "up a little",
    "raise it",
    "raise them",
    "raise",
    "move the glasses up",
)

MOVE_FORWARD_WORDS = (
    "move it forward",
    "move them forward",
    "move forward",
    "bring forward",
    "bring it closer",
    "move closer",
    "closer",
)

MOVE_BACK_WORDS = (
    "move it back",
    "move them back",
    "move back",
    "move backward",
    "push back",
    "further back",
    "farther back",
)


def has_word(pattern: str, text: str) -> bool:
    """Check if whole word or phrase exists in text with word boundaries."""
    return bool(re.search(r"\b" + re.escape(pattern) + r"\b", text, re.IGNORECASE))


def has_any(phrases: tuple[str, ...] | list[str], text: str) -> bool:
    """Return True if any whole word or phrase matches in text."""
    return any(has_word(p, text) for p in phrases)


def clean_input(text: str) -> str:
    """Normalize user speech/text input."""
    t = text.strip()
    t = re.sub(r"^[?.!,;:\s]+|[?.!,;:\s]+$", "", t)
    return t.lower()


def _normalize_filter_id(filter_id: str) -> str:
    fid = (filter_id or "none").lower().strip()
    if fid == "mustache":
        return "mustache_2d"
    return fid


@dataclass
class ExtractedEntities:
    stop_speech: bool = False
    open_camera: bool = False
    close_camera: bool = False
    run_segmentation: bool = False
    run_pose_estimation: bool = False
    classify_scene: bool = False
    yolo_live: bool = False
    is_yolo_help_query: bool = False
    bg_effect: Optional[str] = None
    detect_faces: bool = False
    motionsense: Optional[bool] = None
    air_drawing: Optional[bool] = None
    clear_drawing: bool = False
    undo_drawing: bool = False
    next_brush_color: bool = False
    take_screenshot: bool = False
    recording: Optional[bool] = None
    location_ar: Optional[bool] = None
    mystic_mode: Optional[bool] = None
    mystic_spell: Optional[str] = None
    mystic_element: Optional[str] = None
    clear_mystic_spells: bool = False
    studio_experience: Optional[str] = None
    remove_filter: bool = False
    is_inventory_query: bool = False
    is_ocr_query: bool = False
    is_scene_query: bool = False
    is_scene_followup_query: bool = False
    is_document_query: bool = False
    is_visual_query: bool = False
    is_object_intel_query: bool = False
    memory_query_type: Optional[MemoryQueryType] = None
    clear_visual_memory: bool = False
    reset_session: bool = False
    is_gesture_help_query: bool = False
    is_followup_query: bool = False
    spatial_region_hint: Optional[str] = None
    want_different: bool = False
    explicit_filters: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    style: Optional[str] = None
    modes: List[str] = field(default_factory=list)
    scale_up: bool = False
    scale_down: bool = False
    move_up: bool = False
    move_down: bool = False
    move_forward: bool = False
    move_back: bool = False
    unavailable_hint: Optional[str] = None
    smalltalk: Optional[Literal["greeting", "thanks", "identity"]] = None


class JarvisAgent:
    def __init__(self, name: str = "Jarvis"):
        self.name = name
        self.history: List[ChatMessage] = []
        self.last_category: Optional[str] = None
        self.last_by_category: Dict[str, str] = {}
        self.last_topic: Optional[str] = None
        self.last_object_label: Optional[str] = None
        self.last_region_hint: Optional[str] = None

    def reset(self) -> None:
        """Clear session-scoped conversational context cleanly."""
        self.history = []
        self.last_category = None
        self.last_by_category = {}
        self.last_topic = None
        self.last_object_label = None
        self.last_region_hint = None

    def _record_turn(
        self,
        user_text: str,
        resp: JarvisResponse,
        topic: Optional[str] = None,
    ) -> JarvisResponse:
        # Keep stored chat snippets bounded to avoid retaining large sensitive OCR dumps
        safe_user = user_text.strip()[:MAX_HISTORY_ITEM_CHARS]
        safe_reply = resp.speech.strip()[:MAX_HISTORY_ITEM_CHARS]
        self.history.append(ChatMessage(role="user", content=safe_user))
        self.history.append(ChatMessage(role="assistant", content=safe_reply))
        if len(self.history) > 20:
            self.history = self.history[-20:]
        if topic:
            self.last_topic = topic
            resp.context = {**resp.context, "topic": topic}
        return resp

    def _apply_filter_response(
        self,
        filter_id: str,
        speech: str,
        style: Optional[str] = None,
    ) -> JarvisResponse:
        meta = FILTER_CATALOG.get(filter_id)
        if meta:
            self.last_category = meta.category
            self.last_by_category[meta.category] = filter_id
        action = ToolValidator.set_filter(filter_id, style=style)
        return JarvisResponse(
            speech=speech,
            action=action,
            actions=[action] if action else None,
            action_executed=action is not None,
            context={"filter_id": filter_id, "category": meta.category if meta else None},
        )

    def _pick_variant(
        self,
        pool_key: str,
        current_filter: str,
        want_different: bool,
        default_id: str,
    ) -> str:
        """Select either default_id or a genuinely different variant when cycling/repeating."""
        pool = CATEGORY_VARIANTS[pool_key]
        cur = _normalize_filter_id(current_filter)

        if want_different or cur == default_id:
            if cur in pool:
                return pool[(pool.index(cur) + 1) % len(pool)]
            cat = FILTER_CATALOG[default_id].category
            last_used = self.last_by_category.get(cat)
            if want_different and last_used in pool:
                return pool[(pool.index(last_used) + 1) % len(pool)]
            if want_different and len(pool) > 1 and pool[0] == default_id:
                return pool[1]
        return default_id

    def _detect_glasses_style(self, raw_cmd: str, current_style: str, want_different: bool) -> Optional[str]:
        for style_id, keywords in STYLE_ALIASES.items():
            if has_any(keywords, raw_cmd):
                return style_id
        if want_different and has_any(["style", "finish", "color", "colour", "tint", "frame"], raw_cmd):
            cur = current_style if current_style in GLASSES_STYLES else "classic_black"
            return GLASSES_STYLES[(GLASSES_STYLES.index(cur) + 1) % len(GLASSES_STYLES)]
        return None

    def _extract_entities(self, clause: str, current_style: str) -> ExtractedEntities:
        ent = ExtractedEntities()
        ent.stop_speech = has_any(STOP_SPEECH_PHRASES, clause) or (
            clause == "quiet" or re.search(r"\b(?:be|stay)\s+quiet\b", clause) is not None
        )
        ent.open_camera = has_any(OPEN_CAMERA_PHRASES, clause)
        ent.close_camera = has_any(CLOSE_CAMERA_PHRASES, clause)
        ent.is_yolo_help_query = has_any(YOLO_HELP_PHRASES, clause) or (
            re.search(r"\b(what|which|how|explain)\b", clause) is not None
            and any(k in clause for k in ("segmentation", "yolo", "ultralytics", "pose estimation"))
            and not has_any(("run ", "start ", "show ", "enable ", "turn on "), clause)
        )
        if not ent.is_yolo_help_query:
            ent.run_segmentation = has_any(SEGMENT_PHRASES, clause)
            ent.run_pose_estimation = has_any(POSE_PHRASES, clause)
            ent.classify_scene = has_any(CLASSIFY_PHRASES, clause)
            ent.yolo_live = has_any(YOLO_LIVE_WORDS, clause)
        if has_any(BG_OFF_PHRASES, clause):
            ent.bg_effect = "off"
        elif has_any(BG_VIOLET_PHRASES, clause):
            ent.bg_effect = "violet"
        elif has_any(BG_BLUR_PHRASES, clause):
            ent.bg_effect = "blur"
        ent.detect_faces = has_any(FACE_DETECT_PHRASES, clause)
        if has_any(MOTIONSENSE_OFF_PHRASES, clause):
            ent.motionsense = False
        elif has_any(MOTIONSENSE_ON_PHRASES, clause):
            ent.motionsense = True
        if has_any(AIR_DRAW_OFF_PHRASES, clause):
            ent.air_drawing = False
        elif has_any(AIR_DRAW_ON_PHRASES, clause):
            ent.air_drawing = True
        ent.clear_drawing = has_any(CLEAR_DRAWING_PHRASES, clause)
        ent.undo_drawing = has_any(UNDO_DRAWING_PHRASES, clause)
        ent.next_brush_color = has_any(NEXT_BRUSH_COLOR_PHRASES, clause)
        ent.take_screenshot = has_any(SCREENSHOT_PHRASES, clause)
        if has_any(RECORD_STOP_PHRASES, clause):
            ent.recording = False
        elif has_any(RECORD_START_PHRASES, clause):
            ent.recording = True
        if has_any(LOCATION_AR_OFF_PHRASES, clause):
            ent.location_ar = False
        elif has_any(LOCATION_AR_ON_PHRASES, clause):
            ent.location_ar = True
        if has_any(MYSTIC_MODE_OFF_PHRASES, clause):
            ent.mystic_mode = False
        elif has_any(MYSTIC_MODE_ON_PHRASES, clause):
            ent.mystic_mode = True
        if has_any(MYSTIC_CLEAR_PHRASES, clause):
            ent.clear_mystic_spells = True
        for aliases, spell_id in MYSTIC_SPELL_ALIASES:
            if has_any(aliases, clause):
                ent.mystic_spell = spell_id
                break
        for aliases, el_id in MYSTIC_ELEMENT_ALIASES:
            if has_any(aliases, clause):
                ent.mystic_element = el_id
                break
        if has_any(STUDIO_EXPERIENCE_OFF_PHRASES, clause):
            ent.studio_experience = "none"
        else:
            for aliases, exp_id in STUDIO_EXPERIENCE_ALIASES:
                if has_any(aliases, clause):
                    ent.studio_experience = exp_id
                    break
        if re.search(
            r"\b(?:camera|webcam|video|feed)\b", clause
        ) and (
            re.search(r"\b(?:open|start|turn on|enable|launch|show)\b", clause)
            and re.search(r"\b(?:close|stop|turn off|disable|hide|shut down)\b", clause)
        ):
            ent.open_camera = True
            ent.close_camera = True
        ent.remove_filter = has_any(REMOVE_PHRASES, clause) or clause == "clear"
        ent.want_different = has_any(DIFFERENCE_WORDS, clause)

        # Query detection distinguishes informational questions from filter-apply commands
        has_question_stem = bool(
            re.search(r"\b(what|which|list|available|do you have|are there|can you list|tell me what)\b", clause)
        )
        ent.clear_visual_memory = has_any(MEMORY_CLEAR_PHRASES, clause)
        ent.reset_session = has_any(RESET_SESSION_PHRASES, clause)
        ent.is_gesture_help_query = has_any(GESTURE_HELP_PHRASES, clause)
        ent.is_followup_query = has_any(FOLLOWUP_PHRASES, clause)
        for region_key, region_phrases in SPATIAL_REGION_ALIASES.items():
            if has_any(region_phrases, clause):
                ent.spatial_region_hint = region_key
                break
        if has_any(MEMORY_CURRENT_OBJECTS_PHRASES, clause):
            ent.memory_query_type = "current_objects"
        elif has_any(MEMORY_MOVED_OBJECTS_PHRASES, clause):
            ent.memory_query_type = "moved_objects"
        elif has_any(MEMORY_LAST_OBJECT_PHRASES, clause):
            ent.memory_query_type = "last_seen_object"
        elif has_any(MEMORY_RECENT_EVENTS_PHRASES, clause):
            ent.memory_query_type = "recent_events"

        has_object_count_q = bool(re.search(r"\b(how many|count)\b", clause))
        has_object_loc_q = bool(re.search(r"\b(where is|where are|find the|locate the)\b", clause))
        has_object_intel_phrase = (
            has_any(OBJECT_PROXIMITY_PHRASES, clause)
            or has_any(OBJECT_PURPOSE_PHRASES, clause)
            or has_any(OBJECT_VISIBILITY_PHRASES, clause)
            or (re.search(r"\bwhat is (?:a|an|the) .+ used for\b", clause) is not None)
        )
        # Filter-related "how many glasses / hats do you have" remains inventory query
        is_filter_noun = has_any(
            ["glasses", "sunglasses", "shades", "hat", "hats", "headwear", "filter", "filters", "mask", "masks", "helmet", "helmets", "mustache", "beard", "ears"],
            clause,
        )
        ent.is_object_intel_query = (
            ent.memory_query_type is None
            and not ent.clear_visual_memory
            and not is_filter_noun
            and (has_object_count_q or has_object_loc_q or has_object_intel_phrase)
        )

        ent.is_document_query = (
            ent.memory_query_type is None
            and not ent.clear_visual_memory
            and not ent.is_object_intel_query
            and has_any(DOCUMENT_QUERY_PHRASES, clause)
        )
        ent.is_ocr_query = not ent.is_document_query and has_any(OCR_QUERY_PHRASES, clause)
        ent.is_scene_followup_query = (
            ent.memory_query_type is None
            and not ent.clear_visual_memory
            and not ent.is_object_intel_query
            and not ent.is_document_query
            and has_any(SCENE_CONTEXT_FOLLOWUP_PHRASES, clause)
        )
        ent.is_scene_query = (
            ent.memory_query_type is None
            and not ent.is_object_intel_query
            and not ent.is_document_query
            and not ent.is_scene_followup_query
            and (has_any(SCENE_QUERY_PHRASES, clause) or "describe what you see" in clause)
        )
        ent.is_visual_query = (
            ent.memory_query_type is None
            and not ent.is_object_intel_query
            and not ent.is_document_query
            and not ent.is_scene_followup_query
            and not ent.is_ocr_query
            and not ent.is_scene_query
            and has_any(VISUAL_QUESTION_PHRASES, clause)
        )
        if (
            ent.memory_query_type is None
            and not ent.clear_visual_memory
            and not ent.is_object_intel_query
            and not ent.is_document_query
            and not ent.is_scene_followup_query
            and not ent.is_visual_query
            and not ent.is_ocr_query
            and not ent.is_scene_query
        ):
            ent.is_inventory_query = has_any(INVENTORY_QUERY_MARKERS, clause) or (
                has_question_stem
                and has_any(
                    [
                        "glasses",
                        "sunglasses",
                        "shades",
                        "hat",
                        "hats",
                        "headwear",
                        "filter",
                        "filters",
                        "mask",
                        "masks",
                        "helmet",
                        "helmets",
                        "mustache",
                        "beard",
                        "ears",
                    ],
                    clause,
                )
                and not has_any(["put on", "apply", "wear", "equip", "try on", "switch to", "give me"], clause)
            )

        # Match explicit filters longest-first without overlapping spans
        covered_spans: List[tuple[int, int]] = []
        for alias, fid in sorted(SPECIFIC_FILTER_ALIASES, key=lambda pair: len(pair[0]), reverse=True):
            pattern = re.compile(r"\b" + re.escape(alias) + r"\b", re.IGNORECASE)
            match = pattern.search(clause)
            if not match:
                continue
            start, end = match.span()
            if any(not (end <= cs or start >= ce) for cs, ce in covered_spans):
                continue
            covered_spans.append((start, end))
            if fid not in ent.explicit_filters:
                ent.explicit_filters.append(fid)

        # Match category tokens not already consumed by explicit filters
        for cat_key, keywords in CATEGORY_ALIASES.items():
            for kw in keywords:
                for match in re.finditer(r"\b" + re.escape(kw) + r"\b", clause, re.IGNORECASE):
                    s, e = match.span()
                    if any(not (e <= cs or s >= ce) for cs, ce in covered_spans):
                        continue
                    if cat_key not in ent.categories:
                        ent.categories.append(cat_key)
                    break

        ent.style = self._detect_glasses_style(clause, current_style, ent.want_different)

        for mode_id, keywords in MODE_ALIASES.items():
            if has_any(keywords, clause):
                ent.modes.append(mode_id)

        ent.scale_up = has_any(SCALE_UP_WORDS, clause)
        ent.scale_down = has_any(SCALE_DOWN_WORDS, clause)
        ent.move_down = has_any(MOVE_DOWN_WORDS, clause) or (
            has_word("down", clause) and not ent.scale_down
        )
        ent.move_up = has_any(MOVE_UP_WORDS, clause) or (
            has_word("up", clause) and not ent.scale_up
        )
        ent.move_forward = has_any(MOVE_FORWARD_WORDS, clause) or has_word("forward", clause)
        ent.move_back = has_any(MOVE_BACK_WORDS, clause) or has_any(["back", "backward"], clause)

        if has_any(["cat filter", "cat ears"], clause):
            ent.unavailable_hint = "cat"
        elif has_any(UNAVAILABLE_FILTER_KEYWORDS, clause):
            ent.unavailable_hint = "unsupported"

        if has_any(["hello", "hi", "hey"], clause):
            ent.smalltalk = "greeting"
        elif has_any(["thank you", "thanks"], clause):
            ent.smalltalk = "thanks"
        elif has_any(["who are you", "your name"], clause):
            ent.smalltalk = "identity"

        return ent

    def _split_clauses(self, raw_cmd: str, full_entities: ExtractedEntities) -> List[str]:
        """Split compound user inputs into independent action clauses when appropriate."""
        if (
            full_entities.is_visual_query
            or full_entities.is_ocr_query
            or full_entities.is_scene_query
            or full_entities.is_inventory_query
        ):
            return [raw_cmd]

        parts = [
            p.strip()
            for p in re.split(r"\s*(?:;|,\s*(?:and\s+)?|\band\s+then\b|\bthen\b|\band\b)\s*", raw_cmd)
            if p and p.strip()
        ]
        return parts if parts else [raw_cmd]

    def _answer_inventory_query(self, raw_cmd: str, ent: ExtractedEntities) -> Optional[JarvisResponse]:
        if ent.unavailable_hint == "cat":
            return JarvisResponse(
                speech=(
                    "I don't have a cat filter installed in the asset registry, "
                    "but I have bunny ears and werewolf ears. Would you like to try one of those?"
                ),
                action=None,
                action_executed=False,
            )
        if ent.unavailable_hint == "unsupported":
            return JarvisResponse(
                speech=(
                    "I couldn't find that filter in your collection. You can choose from multiple glasses, "
                    "hats, crowns, masks, helmets, beards, mustaches, bunny ears, wings, or armor."
                ),
                action=None,
                action_executed=False,
            )
        if "glasses" in ent.categories or any(f in CATEGORY_VARIANTS["glasses"] for f in ent.explicit_filters):
            return JarvisResponse(
                speech=(
                    "I have multiple eyewear options: Classic 3D Glasses (with Matte Black, Woodgrain, "
                    "Polished Gold, and Cyber Cyan finishes), Low-Poly Sunglasses, 2D Sunglasses, and Cyber Animatronic Eyes."
                ),
                action=None,
                action_executed=False,
            )
        if "hats" in ent.categories or any(f in CATEGORY_VARIANTS["hats"] for f in ent.explicit_filters):
            return JarvisResponse(
                speech=(
                    "I have several hats and headwear options: Classic Top Hat, Cowboy Hat, Baseball Cap, "
                    "Military Officer Beret, King's Crown, and 2D Fedora Hat."
                ),
                action=None,
                action_executed=False,
            )
        if has_any(["show me all", "list filters", "available filters", "what filters", "which filters", "what options"], raw_cmd):
            return JarvisResponse(
                speech=(
                    "Available filters include multiple Hats (Top Hat, Cowboy Hat, Baseball Cap, Military Beret, "
                    "King's Crown, 2D Fedora), multiple Glasses (Classic 3D Glasses in 4 finishes, Low-Poly Sunglasses, "
                    "2D Sunglasses, Animatronic Eyes), Masks & Helmets, Beards & Mustaches, Animal Ears, Body Armor, and Angel Wings."
                ),
                action=None,
                action_executed=False,
            )
        return None

    def _detect_conflict(self, full_ent: ExtractedEntities, clause_entities: List[ExtractedEntities]) -> Optional[str]:
        """Detect contradictory intents within the same turn."""
        if full_ent.scale_up and full_ent.scale_down:
            return "You asked to make the filter both bigger and smaller. Let me know which size adjustment you'd like."
        if full_ent.move_up and full_ent.move_down:
            return "You asked to move the filter both up and down. Please specify one vertical direction."
        if full_ent.move_forward and full_ent.move_back:
            return "You asked to move the filter both forward and back. Please specify one depth direction."

        unique_modes = list(dict.fromkeys(full_ent.modes))
        if len(unique_modes) > 1:
            return f"Only one camera mode can be active at a time ({', '.join(unique_modes)}). Please choose one mode."

        # Detect incompatible target filters requested simultaneously (exclude style-only refs when single filter intended)
        selected_targets = list(dict.fromkeys(full_ent.explicit_filters))
        if len(selected_targets) > 1:
            names = [FILTER_CATALOG[f].display_name for f in selected_targets if f in FILTER_CATALOG]
            return f"Only one AR filter can be active at a time, and you mentioned both {' and '.join(names[:2])}. Which one would you like?"

        # Detect apply followed by remove in the same command ("put on glasses and take them off")
        apply_idx = next(
            (i for i, ce in enumerate(clause_entities) if ce.explicit_filters or ce.categories),
            None,
        )
        remove_idx = next((i for i, ce in enumerate(clause_entities) if ce.remove_filter), None)
        if apply_idx is not None and remove_idx is not None and apply_idx < remove_idx:
            return "You asked to apply and also remove the filter in the same request. Please tell me which one you want."

        return None

    def _resolve_filter_choice(
        self,
        ent: ExtractedEntities,
        raw_cmd: str,
        cur_filter: str,
        cur_style: str,
    ) -> Optional[JarvisResponse]:
        # Check if clause requests applying/switching a filter rather than referring anaphorically
        # to the currently active filter inside a scale or position adjustment (e.g. "Make my glasses bigger").
        is_pure_adjustment = (
            cent_is_adjustment := (
                ent.scale_up
                or ent.scale_down
                or ent.move_up
                or ent.move_down
                or ent.move_forward
                or ent.move_back
            )
        ) and not has_any(
            ["put on", "apply", "wear", "equip", "try on", "switch to", "change to", "give me", "add"],
            raw_cmd,
        )
        if cent_is_adjustment and is_pure_adjustment:
            return None
        if ent.unavailable_hint == "cat":
            return JarvisResponse(
                speech=(
                    "I don't have a cat filter installed in the asset registry, "
                    "but I have bunny ears and werewolf ears. Would you like to try one of those?"
                ),
                action=None,
                action_executed=False,
            )
        if ent.unavailable_hint == "unsupported":
            return JarvisResponse(
                speech=(
                    "I couldn't find that filter in your collection. You can choose from multiple glasses, "
                    "hats, crowns, masks, helmets, beards, mustaches, bunny ears, wings, or armor."
                ),
                action=None,
                action_executed=False,
            )

        # Explicit named filter (longest match already resolved into explicit_filters[0])
        if ent.explicit_filters:
            fid = ent.explicit_filters[0]
            name = FILTER_CATALOG[fid].display_name
            if fid == "glasses3d" and ent.style:
                style_label = GLASSES_STYLE_NAMES[ent.style]
                return self._apply_filter_response(
                    "glasses3d",
                    f"Putting on Classic 3D Glasses in {style_label}.",
                    style=ent.style,
                )
            speech_map = {
                "animatronic_eyes": "Applying the Cyber Animatronic Eyes.",
                "glasses": "Applying the 2D Sunglasses overlay.",
                "free_sunglasses": "Sure, putting on the Low-Poly Sunglasses for you.",
                "cowboy_hat": "Sure, putting on the Cowboy Hat for you.",
                "military_hat": "Applying the Military Officer Beret.",
                "cap": "Putting on the Baseball Cap for you.",
                "kings_crown": "Fitting the King's Crown onto your head.",
                "hat_2d": "Applying the 2D Fedora Hat.",
                "hat": "Putting on the Classic Top Hat.",
                "mustache_2d": "Applying the 2D Mustache.",
                "bubble_mustache": "Of course. Applying the Bubble Moustache.",
                "pubg_beard": "Of course. Applying the Tactical S7 Beard filter.",
                "churs_mask": "Applying the Churs Ritual Mask.",
                "skynd_mask": "Applying the Band SKYND Mask.",
                "shemagh_helmet": "Applying the Tactical Shemagh Helmet.",
                "grotesque_helmet": "Applying the Knight Visor Helmet.",
                "bunny_ears": "Applying the Bunny Ears Headband.",
                "werewolf_ears": "Applying the Werewolf Ears.",
                "unicorn_horn": "Applying the Magical Unicorn Horn.",
                "headphone": "Putting on the Deer Ear Headphones.",
                "military_armor": "Equipping Combat Body Armor.",
                "wings": "Equipping the Angel Wings to your back now.",
            }
            return self._apply_filter_response(fid, speech_map.get(fid, f"Applying the {name}."))

        # Category selection with multi-variant cycling
        if ent.categories:
            cat = ent.categories[0]
            if cat == "glasses":
                if ent.style and not ent.want_different:
                    style_label = GLASSES_STYLE_NAMES[ent.style]
                    return self._apply_filter_response(
                        "glasses3d",
                        f"Putting on Classic 3D Glasses in {style_label}.",
                        style=ent.style,
                    )
                if ent.style and ent.want_different and cur_filter == "glasses3d":
                    style_label = GLASSES_STYLE_NAMES[ent.style]
                    act = ToolValidator.set_glasses_style(ent.style)
                    return JarvisResponse(
                        speech=f"Switching your glasses finish to {style_label}.",
                        action=act,
                        actions=[act] if act else None,
                        action_executed=act is not None,
                        context={"style": ent.style},
                    )
                chosen = self._pick_variant("glasses_only", cur_filter, ent.want_different, default_id="glasses3d")
                name = FILTER_CATALOG[chosen].display_name
                if chosen == "glasses3d":
                    speech = (
                        f"Switching to a different pair — {name}."
                        if cur_filter in CATEGORY_VARIANTS["glasses"] and cur_filter != chosen
                        else ("Sure, putting on your sunglasses." if ("sunglass" in raw_cmd or "shades" in raw_cmd) else "Sure, putting on your glasses.")
                    )
                else:
                    speech = f"Switching to a different pair of eyewear — {name}."
                return self._apply_filter_response(chosen, speech, style=ent.style)

            pool_key, default_id = CATEGORY_DEFAULT_ID[cat]
            chosen = self._pick_variant(pool_key, cur_filter, ent.want_different, default_id=default_id)
            name = FILTER_CATALOG[chosen].display_name
            if cat == "hats":
                speech = (
                    "There you go. I've added the Classic Top Hat for you."
                    if chosen == "hat" and not (cur_filter in CATEGORY_VARIANTS["hats"] and cur_filter != chosen)
                    else f"Switching to a different hat — {name}."
                )
            elif cat == "mustaches":
                speech = (
                    "Of course. Applying the moustache filter."
                    if chosen == "mustache_3d" and cur_filter != "mustache_3d"
                    else f"Switching to a different style — {name}."
                )
            elif cat == "beards":
                speech = (
                    "Of course. Applying the Full 3D Beard filter."
                    if chosen == "full_beard" and cur_filter != "full_beard"
                    else f"Switching to a different beard — {name}."
                )
            elif cat == "helmets":
                speech = f"Equipping the {name}."
            else:
                speech = f"Applying the {name}."
            return self._apply_filter_response(chosen, speech)

        # Style-only request ("apply gold finish", "switch finish")
        if ent.style:
            style_label = GLASSES_STYLE_NAMES[ent.style]
            if cur_filter == "glasses3d":
                act = ToolValidator.set_glasses_style(ent.style)
                return JarvisResponse(
                    speech=f"Changing your glasses style to {style_label}.",
                    action=act,
                    actions=[act] if act else None,
                    action_executed=act is not None,
                    context={"style": ent.style},
                )
            return self._apply_filter_response(
                "glasses3d",
                f"Applying Classic 3D Glasses with the {style_label} finish.",
                style=ent.style,
            )

        # Generic "different / another / surprise me" without a named category
        if ent.want_different or has_any(["surprise me", "random filter", "something cool"], raw_cmd):
            cur_meta = FILTER_CATALOG.get(cur_filter)
            prefer_same_cat = (
                cur_meta is not None
                and not has_any(["filter", "filters", "something else", "random", "surprise"], raw_cmd)
                and cur_meta.category in CATEGORY_VARIANTS
                and len(CATEGORY_VARIANTS[cur_meta.category]) > 1
            )
            if prefer_same_cat and cur_meta is not None:
                pool_key = "glasses_only" if cur_meta.category == "glasses" else cur_meta.category
                chosen = self._pick_variant(pool_key, cur_filter, True, cur_filter)
            elif cur_filter in ALL_FILTER_CYCLE:
                chosen = ALL_FILTER_CYCLE[(ALL_FILTER_CYCLE.index(cur_filter) + 1) % len(ALL_FILTER_CYCLE)]
            elif self.last_category and self.last_category in CATEGORY_VARIANTS:
                pool = CATEGORY_VARIANTS[self.last_category]
                last_id = self.last_by_category.get(self.last_category, pool[0])
                chosen = pool[(pool.index(last_id) + 1) % len(pool)] if last_id in pool else pool[0]
            else:
                chosen = "cowboy_hat" if cur_filter != "cowboy_hat" else "glasses3d"

            name = FILTER_CATALOG[chosen].display_name
            return self._apply_filter_response(chosen, f"Switching to a different filter — {name}.")

        return None

    def process_command(
        self,
        text: str,
        current_filter: str = "none",
        current_scale: float = 1.0,
        current_mode: str = "filters",
        current_style: str = "classic_black",
        session_id: Optional[str] = None,
        reasoning_mode: Literal["local", "auto", "gemini"] = "auto",
        cloud_consent: bool = False,
    ) -> JarvisResponse:
        """Process typed or spoken natural language via structured intent & entity resolution."""
        raw_cmd = clean_input(text)
        cur_filter = _normalize_filter_id(current_filter)
        cur_style = current_style if current_style in GLASSES_STYLES else "classic_black"
        effective_sid = (session_id or "default").strip()[:128] or "default"

        if not raw_cmd:
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="I didn't catch a command. Please ask me to apply a filter or inspect the camera.",
                    action=None,
                    action_executed=False,
                ),
            )

        full_ent = self._extract_entities(raw_cmd, cur_style)

        # 1. Highest priority: stop speech
        if full_ent.stop_speech:
            act = ToolValidator.stop_speech()
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Stopping speech.",
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "conversation"},
                ),
            )

        # 1a. Camera open/close voice commands (highest priority direct control)
        if full_ent.open_camera and full_ent.close_camera:
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="You asked to both open and close the camera. Which would you like me to do?",
                    action=None,
                    action_executed=False,
                    context={"source": "clarification", "clarification_needed": True, "engine": "local"},
                ),
            )
        if full_ent.close_camera:
            act = ToolValidator.close_camera()
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "camera_control", "engine": "local"},
                ),
                topic="camera",
            )
        if full_ent.open_camera:
            # Support compound commands like "open camera and put on cowboy hat" or "open camera and run segmentation"
            extra_cmd = any(
                [
                    full_ent.explicit_filters,
                    full_ent.categories,
                    full_ent.modes,
                    full_ent.run_segmentation,
                    full_ent.run_pose_estimation,
                    full_ent.classify_scene,
                ]
            )
            open_act = ToolValidator.open_camera()
            if not extra_cmd:
                return self._record_turn(
                    text,
                    JarvisResponse(
                        speech=open_act.confirmed_speech,
                        action=open_act,
                        actions=[open_act],
                        action_executed=True,
                        context={"source": "camera_control", "engine": "local"},
                    ),
                    topic="camera",
                )

        # 1a-iv. MotionSense neon skeleton toggle (takes priority over generic pose phrase)
        if full_ent.motionsense is not None:
            act = ToolValidator.set_motionsense(full_ent.motionsense)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "motionsense", "topic": "motionsense", "engine": "local"},
                ),
                topic="motionsense",
            )

        # 1a-iv-b. AI Vision Control Center actions (air drawing, undo/clear, brush, screenshot, recording)
        for flag, act in (
            (full_ent.take_screenshot, ToolValidator.take_screenshot()),
            (full_ent.clear_drawing, ToolValidator.clear_drawing()),
            (full_ent.undo_drawing, ToolValidator.undo_drawing()),
            (full_ent.next_brush_color, ToolValidator.next_brush_color()),
        ):
            if flag:
                return self._record_turn(
                    text,
                    JarvisResponse(
                        speech=act.confirmed_speech,
                        action=act,
                        actions=[act],
                        action_executed=True,
                        context={"source": "control_center", "topic": "control_center", "engine": "local"},
                    ),
                    topic="control_center",
                )
        if full_ent.air_drawing is not None:
            act = ToolValidator.set_air_drawing(full_ent.air_drawing)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "control_center", "topic": "control_center", "engine": "local"},
                ),
                topic="control_center",
            )
        if full_ent.recording is not None:
            act = ToolValidator.set_recording(full_ent.recording)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "control_center", "topic": "control_center", "engine": "local"},
                ),
                topic="control_center",
            )
        if full_ent.location_ar is not None:
            act = ToolValidator.set_location_ar(full_ent.location_ar)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "arjs", "topic": "arjs", "engine": "local"},
                ),
                topic="arjs",
            )

        # 1a-iv-c. Unified Mystic VFX Engine commands (single SpellController shared with gestures)
        if full_ent.clear_mystic_spells:
            act = ToolValidator.clear_mystic_spells()
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "mystic_vfx", "topic": "mystic_vfx", "engine": "local"},
                ),
                topic="mystic_vfx",
            )
        if (
            full_ent.mystic_mode is not None
            or full_ent.mystic_spell is not None
            or full_ent.mystic_element is not None
        ):
            mystic_actions: List[ApplicationAction] = []
            mystic_speeches: List[str] = []
            if full_ent.open_camera:
                open_act = ToolValidator.open_camera()
                mystic_actions.append(open_act)
                mystic_speeches.append(open_act.confirmed_speech)
            if full_ent.mystic_mode is not None:
                m_act = ToolValidator.set_mystic_mode(full_ent.mystic_mode)
                mystic_actions.append(m_act)
                mystic_speeches.append(m_act.confirmed_speech)
            if full_ent.mystic_element is not None:
                e_act = ToolValidator.set_mystic_element(full_ent.mystic_element)
                mystic_actions.append(e_act)
                mystic_speeches.append(e_act.confirmed_speech)
            if full_ent.mystic_spell is not None:
                s_act = ToolValidator.cast_mystic_spell(full_ent.mystic_spell)
                mystic_actions.append(s_act)
                mystic_speeches.append(s_act.confirmed_speech)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=" ".join(mystic_speeches),
                    action=mystic_actions[0],
                    actions=mystic_actions,
                    action_executed=True,
                    context={"source": "mystic_vfx", "topic": "mystic_vfx", "engine": "local"},
                ),
                topic="mystic_vfx",
            )

        # 1a-iv-d. Interactive Studio modes (Air Strings, Air Scribbles, Cat's Cradle, X-Ray Mirror)
        if full_ent.studio_experience is not None:
            exp_actions: List[ApplicationAction] = []
            exp_speeches: List[str] = []
            if full_ent.open_camera and full_ent.studio_experience != "none":
                open_act = ToolValidator.open_camera()
                exp_actions.append(open_act)
                exp_speeches.append(open_act.confirmed_speech)
            exp_act = ToolValidator.set_studio_experience(full_ent.studio_experience)
            exp_actions.append(exp_act)
            exp_speeches.append(exp_act.confirmed_speech)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=" ".join(exp_speeches),
                    action=exp_actions[0],
                    actions=exp_actions,
                    action_executed=True,
                    context={"source": "creative_studio", "topic": "creative_studio", "engine": "local"},
                ),
                topic="creative_studio",
            )

        # 1a-v. Ultralytics YOLO26 help queries (informational only — never trigger actions)
        if full_ent.is_yolo_help_query:
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "I have four local Ultralytics YOLO26 models ready: "
                        "YOLO26n for object detection, YOLO26n-seg for instance segmentation masks, "
                        "YOLO26n-pose for 17-point body pose estimation, and YOLO26n-cls for ImageNet classification. "
                        "Say 'run segmentation', 'show my pose', or 'classify this' with the camera open."
                    ),
                    action=None,
                    actions=[],
                    action_executed=False,
                    context={"source": "ultralytics_help", "topic": "yolo26", "engine": "local"},
                ),
                topic="yolo26",
            )

        # 1a-iii. Direct Ultralytics YOLO26 task commands (supports open_camera compound)
        if full_ent.run_segmentation or full_ent.run_pose_estimation or full_ent.classify_scene:
            yolo_actions: List[ApplicationAction] = []
            if full_ent.open_camera:
                yolo_actions.append(ToolValidator.open_camera())
            if full_ent.run_segmentation:
                yolo_actions.append(ToolValidator.run_segmentation(live=full_ent.yolo_live))
            elif full_ent.run_pose_estimation:
                yolo_actions.append(ToolValidator.run_pose_estimation(live=full_ent.yolo_live))
            elif full_ent.classify_scene:
                yolo_actions.append(ToolValidator.classify_scene())

            lead = yolo_actions[-1]
            speech = (
                f"Opening the camera and {lead.confirmed_speech[0].lower() + lead.confirmed_speech[1:]}"
                if full_ent.open_camera
                else lead.confirmed_speech
            )
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=speech,
                    action=yolo_actions[0],
                    actions=yolo_actions,
                    action_executed=True,
                    context={"source": "ultralytics", "topic": "yolo26", "engine": "local"},
                ),
                topic="yolo26",
            )

        # 1a-iv. MediaPipe background effects & BlazeFace detection
        if full_ent.bg_effect is not None:
            act = ToolValidator.set_background_effect(full_ent.bg_effect)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "mediapipe", "topic": "mediapipe", "engine": "local"},
                ),
                topic="mediapipe",
            )
        if full_ent.detect_faces:
            act = ToolValidator.detect_faces()
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "mediapipe", "topic": "mediapipe", "engine": "local"},
                ),
                topic="mediapipe",
            )

        # 1b. Session reset ("reset conversation", "start over")
        if full_ent.reset_session:
            self.reset()
            visual_memory_manager.clear_session(effective_sid)
            act = ToolValidator.reset_session()
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "conversation", "session_reset": True},
                ),
            )

        # 1c. Gesture help (informational; never mutates mode)
        if full_ent.is_gesture_help_query:
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "In Hand Gestures mode (when Gesture Control is enabled), supported safe UI gestures are: "
                        "Open Palm, Peace, Fist, Thumbs Up, and OK. You can remap each gesture to allowlisted "
                        "in-app actions such as switching tabs, toggling Settings, scrolling, pausing preview, or clearing overlays."
                    ),
                    action=None,
                    action_executed=False,
                    context={"source": "conversation"},
                ),
                topic="gesture",
            )

        # 1d. Spatial region reference lookup ("the person on the left", "what's on the right")
        if (
            full_ent.spatial_region_hint is not None
            and not full_ent.explicit_filters
            and not full_ent.categories
            and not full_ent.is_inventory_query
            and any(w in raw_cmd for w in ("what", "who", "which", "person", "object", "thing", "item", "see"))
        ):
            target_region = full_ent.spatial_region_hint
            self.last_region_hint = target_region
            snap = visual_memory_manager.get_snapshot(effective_sid)
            active_tracks = snap.get("active_tracks", [])
            matches = [
                t for t in active_tracks
                if target_region in str(t.get("region", "")).lower()
            ]
            if matches:
                labels = [
                    f"{str(m.get('label', 'object')).replace('_', ' ')} ({int(round(float(m.get('confidence', 0)) * 100))}%)"
                    for m in matches[:3]
                ]
                self.last_object_label = str(matches[0].get("label", "")) or self.last_object_label
                speech = (
                    f"In the current tracked view on the {target_region}, I can see: {', '.join(labels)}."
                )
                return self._record_turn(
                    text,
                    JarvisResponse(
                        speech=speech,
                        action=None,
                        action_executed=False,
                        context={
                            "source": "observed_now",
                            "region": target_region,
                            "match_count": len(matches),
                        },
                    ),
                    topic="object",
                )
            if active_tracks:
                return self._record_turn(
                    text,
                    JarvisResponse(
                        speech=(
                            f"I don't currently see a tracked object specifically on the {target_region}. "
                            "You can ask what objects are visible overall."
                        ),
                        action=None,
                        action_executed=False,
                        context={"source": "observed_now", "region": target_region, "match_count": 0},
                    ),
                    topic="object",
                )
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        f"I don't have fresh object tracking data to check the {target_region}. "
                        "Start the camera or switch to Object Recognition first."
                    ),
                    action=None,
                    action_executed=False,
                    context={"source": "clarification", "clarification_needed": True},
                ),
                topic="object",
            )

        # 1e. Bounded multi-step vision workflow (e.g., "describe the scene and read any text")
        multi_workflow = self._plan_vision_workflow(raw_cmd, text, full_ent, effective_sid)
        if multi_workflow is not None:
            return self._record_turn(
                text,
                multi_workflow,
                topic=str(multi_workflow.context.get("topic") or "scene"),
            )

        # 1f. Context-aware follow-up resolution ("tell me more", "summarize it", "that object")
        if (
            full_ent.is_followup_query
            and not full_ent.explicit_filters
            and not full_ent.categories
            and not full_ent.is_document_query
            and not full_ent.is_ocr_query
            and not full_ent.is_scene_query
        ):
            followup_resp = self._handle_contextual_followup(text, raw_cmd, effective_sid)
            if followup_resp is not None:
                return self._record_turn(
                    text,
                    followup_resp,
                    topic=str(followup_resp.context.get("topic") or self.last_topic or "conversation"),
                )

        # 2. Ephemeral visual-memory control and temporal queries (session-scoped)
        if full_ent.clear_visual_memory:
            visual_memory_manager.clear_session(effective_sid)
            act = ToolValidator.clear_visual_memory()
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=act.confirmed_speech,
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "conversation"},
                ),
                topic="memory",
            )

        if full_ent.memory_query_type is not None:
            mem_res = visual_memory_manager.query_memory(effective_sid, full_ent.memory_query_type)
            act = ToolValidator.query_visual_memory(
                query_type=full_ent.memory_query_type,
                speech=mem_res["speech"],
                distinction=mem_res["distinction"],
                snapshot=mem_res["snapshot"],
            )
            source_tag = (
                "observed_now" if mem_res["distinction"] == "current" else "remembered_history"
            )
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=mem_res["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"memory_distinction": mem_res["distinction"], "source": source_tag},
                ),
                topic="memory",
            )

        # 3. Contextual Object Intelligence & Inventory questions
        if full_ent.is_object_intel_query:
            snap = visual_memory_manager.get_snapshot(effective_sid)
            active_tracks = snap.get("active_tracks", [])
            if active_tracks:
                self.last_object_label = str(active_tracks[0].get("label", "")) or self.last_object_label
            qa = answer_object_question(
                question=text,
                active_items=active_tracks,
                recent_items=snap.get("recent_objects", []),
                has_live_frame=not bool(active_tracks),
            )
            act = ToolValidator.answer_object_intelligence(
                question=text,
                query_kind=qa["query_kind"],
                status=qa["status"],
                speech=qa["speech"],
                inventory=qa["inventory"],
                intelligence_items=qa["intelligence_items"],
                needs_live_frame=bool(qa.get("needs_live_frame")),
            )
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=qa["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={
                        "object_query_kind": qa["query_kind"],
                        "status": qa["status"],
                        "source": "reused_cache" if active_tracks else "observed_now",
                    },
                ),
                topic="object",
            )

        # 4. Pure informational filter inventory queries (never mutate filter state on questions)
        if full_ent.is_inventory_query:
            q_resp = self._answer_inventory_query(raw_cmd, full_ent)
            if q_resp is not None:
                return self._record_turn(text, q_resp)

        # 3. OCR, Scene Understanding & Visual Object Identification queries
        if full_ent.is_document_query:
            fresh_doc = visual_memory_manager.get_document_snapshot(effective_sid)
            qa = answer_document_question(text, fresh_doc)
            act = ToolValidator.answer_document_intelligence(
                question=text,
                query_kind=qa["query_kind"],
                status=qa["status"],
                speech=qa["speech"],
                document=qa["document"],
                needs_live_frame=bool(qa.get("needs_live_frame")),
            )
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=qa["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={
                        "document_query_kind": qa["query_kind"],
                        "status": qa["status"],
                        "source": "reused_cache" if fresh_doc is not None else "observed_now",
                    },
                ),
                topic="document",
            )

        if full_ent.is_scene_followup_query:
            fresh_scene = visual_memory_manager.get_scene_snapshot(effective_sid)
            mem_snap = visual_memory_manager.get_snapshot(effective_sid)
            qa = answer_scene_question(text, fresh_scene, memory_snapshot=mem_snap)
            act = ToolValidator.answer_scene_intelligence(
                question=text,
                query_kind=qa["query_kind"],
                status=qa["status"],
                speech=qa["speech"],
                scene=qa["scene"],
                needs_live_frame=bool(qa.get("needs_live_frame")),
            )
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=qa["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={
                        "scene_query_kind": qa["query_kind"],
                        "status": qa["status"],
                        "source": "reused_cache" if fresh_scene is not None else "observed_now",
                    },
                ),
                topic="scene",
            )

        if full_ent.is_ocr_query:
            # Reuse fresh cached OCR observation when user asks "what text is visible"
            if any(p in raw_cmd for p in ("what text is visible", "text in the environment")):
                fresh_scene = visual_memory_manager.get_scene_snapshot(effective_sid)
                ocr_fact = ((fresh_scene or {}).get("ocr") if fresh_scene else None)
                if ocr_fact is not None:
                    qa = answer_scene_question(text, fresh_scene)
                    act = ToolValidator.answer_scene_intelligence(
                        question=text,
                        query_kind=qa["query_kind"],
                        status=qa["status"],
                        speech=qa["speech"],
                        scene=qa["scene"],
                        needs_live_frame=bool(qa.get("needs_live_frame")),
                    )
                    return self._record_turn(
                        text,
                        JarvisResponse(
                            speech=qa["speech"],
                            action=act,
                            actions=[act],
                            action_executed=True,
                            context={
                                "scene_query_kind": qa["query_kind"],
                                "reused_cache": True,
                                "source": "reused_cache",
                            },
                        ),
                        topic="ocr",
                    )
            act = ToolValidator.extract_text(prompt=text)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Scanning the frame for visible text.",
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "observed_now"},
                ),
                topic="ocr",
            )

        if full_ent.is_scene_query:
            act = ToolValidator.describe_scene(prompt=text)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Analyzing objects, spatial layout, and visible text in the scene.",
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "observed_now"},
                ),
                topic="scene",
            )

        if full_ent.is_visual_query:
            act = ToolValidator.identify_object(prompt=text)
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Scanning the camera feed now.",
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"source": "observed_now"},
                ),
                topic="object",
            )

        # 4. Split clauses & check deterministic conflicts
        clauses = self._split_clauses(raw_cmd, full_ent)
        clause_entities = [self._extract_entities(c, cur_style) for c in clauses]

        conflict_msg = self._detect_conflict(full_ent, clause_entities)
        if conflict_msg is not None:
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=conflict_msg,
                    action=None,
                    actions=None,
                    action_executed=False,
                ),
            )

        # 5. Execute structured intent pipeline across clauses (handles single & compound commands)
        running_filter = cur_filter
        running_scale = max(SCALE_MIN, min(float(current_scale), SCALE_MAX))
        running_style = cur_style

        actions: List[ApplicationAction] = []
        speeches: List[str] = []
        agg_dy = 0.0
        agg_dz = 0.0
        saw_position = False
        unexecuted_response: Optional[JarvisResponse] = None

        # Combine filter + style if style appeared in a companion clause (e.g. "glasses ... in gold finish")
        combined_style = full_ent.style

        for idx, cent in enumerate(clause_entities):
            clause_str = clauses[idx]

            # Explicit mode switch
            if cent.modes and not (cent.explicit_filters or cent.categories):
                mode_target = cent.modes[0]
                act = ToolValidator.toggle_mode(mode_target)
                actions.append(act)
                mode_speech = {
                    "body": "Turning on full-body tracking.",
                    "filters": "Activating AR face filters.",
                    "objects": "Activating real-time object detection.",
                    "gestures": "Activating hand gesture control.",
                    "preview": "Switching to clean camera preview.",
                }.get(mode_target, f"Switched mode to {mode_target}.")
                speeches.append(mode_speech)
                continue

            # Explicit removal (only if no subsequent filter replacement supersedes it in this command)
            has_later_filter = any(
                later.explicit_filters or later.categories
                for later in clause_entities[idx + 1 :]
            )
            if cent.remove_filter and not (cent.explicit_filters or cent.categories):
                running_filter = "none"
                if not has_later_filter:
                    act = ToolValidator.remove_filter()
                    actions.append(act)
                    speeches.append("All right, I've removed the filter.")
                continue

            # Filter / category / style selection (merging companion style into glasses3d when applicable)
            if cent.style is None and combined_style and (
                "glasses3d" in cent.explicit_filters or "glasses" in cent.categories
            ):
                cent.style = combined_style

            # Avoid duplicate style-only action if it was already merged into the glasses3d filter clause
            if (
                cent.style
                and not (cent.explicit_filters or cent.categories)
                and any(
                    a.tool == "set_filter" and a.parameters.get("style") == cent.style
                    for a in actions
                )
            ):
                continue

            filter_resp = self._resolve_filter_choice(cent, clause_str, running_filter, running_style)
            if filter_resp is not None:
                if filter_resp.action is None:
                    unexecuted_response = filter_resp
                else:
                    # Deduplicate redundant set_mode when filter itself sets mode ("body" for wings/armor)
                    fid = filter_resp.action.parameters.get("filter_id")
                    if fid in ("wings", "military_armor"):
                        actions = [a for a in actions if not (a.tool == "set_mode" and a.parameters.get("mode") == "body")]
                        speeches = [s for s in speeches if "full-body tracking" not in s.lower()]
                    elif fid and fid != "none":
                        actions = [a for a in actions if not (a.tool == "set_mode" and a.parameters.get("mode") == "filters")]
                        speeches = [s for s in speeches if "ar face filters" not in s.lower()]

                    actions.append(filter_resp.action)
                    speeches.append(filter_resp.speech)
                    if fid:
                        running_filter = fid
                    if filter_resp.action.parameters.get("style"):
                        running_style = filter_resp.action.parameters["style"]
                continue

            # Scale adjustments
            if cent.scale_up:
                running_scale = round(min(SCALE_MAX, running_scale + 0.15), 2)
                act = ToolValidator.change_filter_scale(running_scale)
                actions.append(act)
                if running_filter and running_filter != "none":
                    fname = FILTER_CATALOG.get(
                        running_filter,
                        FilterMeta(running_filter, running_filter.replace("_", " "), ""),
                    ).display_name
                    speeches.append(f"Sure, increasing the size of your {fname}.")
                else:
                    speeches.append("Increasing the filter scale for you.")
                continue

            if cent.scale_down:
                running_scale = round(max(SCALE_MIN, running_scale - 0.15), 2)
                act = ToolValidator.change_filter_scale(running_scale)
                actions.append(act)
                if running_filter and running_filter != "none":
                    fname = FILTER_CATALOG.get(
                        running_filter,
                        FilterMeta(running_filter, running_filter.replace("_", " "), ""),
                    ).display_name
                    speeches.append(f"Sure, making your {fname} smaller.")
                else:
                    speeches.append("Making the filter smaller for you.")
                continue

            # Position / Depth adjustments (accumulated into single change_filter_position action)
            if cent.move_down:
                agg_dy -= 0.04
                saw_position = True
            if cent.move_up:
                agg_dy += 0.04
                saw_position = True
            if cent.move_forward:
                agg_dz += 0.04
                saw_position = True
            if cent.move_back:
                agg_dz -= 0.04
                saw_position = True

        if saw_position:
            act = ToolValidator.change_filter_position(dy=agg_dy, dz=agg_dz)
            actions.append(act)
            if agg_dy < 0 and agg_dz == 0:
                speeches.append("Moving it down a little for you.")
            elif agg_dy > 0 and agg_dz == 0:
                speeches.append("Moving it up a little for you.")
            elif agg_dz > 0 and agg_dy == 0:
                speeches.append("Bringing it slightly forward for you.")
            elif agg_dz < 0 and agg_dy == 0:
                speeches.append("Moving it slightly back for you.")
            else:
                speeches.append("Adjusting the filter position for you.")

        if actions:
            if full_ent.open_camera and not any(a.tool == "open_camera" for a in actions):
                open_act = ToolValidator.open_camera()
                actions.insert(0, open_act)
                speeches.insert(0, open_act.confirmed_speech)
            combined_speech = " ".join(dict.fromkeys(s for s in speeches if s))
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=combined_speech,
                    action=actions[0],
                    actions=actions,
                    action_executed=True,
                    context={
                        "filter_id": running_filter,
                        "action_count": len(actions),
                    },
                ),
            )

        if unexecuted_response is not None:
            return self._record_turn(text, unexecuted_response)

        # 6. General conversational smalltalk & safe fallback (with optional Gemini hybrid reasoning)
        if full_ent.smalltalk == "greeting":
            local_resp = JarvisResponse(
                speech="Hello! What would you like to do?",
                action=None,
                action_executed=False,
                context={"engine": "local", "source": "conversation"},
            )
            if reasoning_mode == "gemini":
                local_resp = self._maybe_use_gemini(
                    text, local_resp, reasoning_mode, cloud_consent, effective_sid
                )
            return self._record_turn(text, local_resp)
        if full_ent.smalltalk == "thanks":
            local_resp = JarvisResponse(
                speech="You're welcome!",
                action=None,
                action_executed=False,
                context={"engine": "local", "source": "conversation"},
            )
            return self._record_turn(text, local_resp)
        if full_ent.smalltalk == "identity":
            local_resp = JarvisResponse(
                speech=(
                    "I am Jarvis, your real-time Vision AI assistant. I can switch between multiple "
                    "3D and 2D AR filters, track your body and gestures, or identify objects in your camera."
                ),
                action=None,
                action_executed=False,
                context={"engine": "local", "source": "conversation"},
            )
            if reasoning_mode == "gemini":
                local_resp = self._maybe_use_gemini(
                    text, local_resp, reasoning_mode, cloud_consent, effective_sid
                )
            return self._record_turn(text, local_resp)

        local_fallback = JarvisResponse(
            speech=(
                f"I understood: '{text}'. You can ask me to apply or switch between different glasses, hats, "
                "masks, beards, or ask 'What am I holding?' to identify objects."
            ),
            action=None,
            action_executed=False,
            context={"source": "clarification", "clarification_needed": True, "engine": "local"},
        )
        final_resp = self._maybe_use_gemini(
            text, local_fallback, reasoning_mode, cloud_consent, effective_sid
        )
        return self._record_turn(text, final_resp)

    def _build_consented_context(
        self,
        session_id: str,
        cloud_consent: bool,
    ) -> Optional[str]:
        """Return a minimal, bounded text-only context summary ONLY when the user explicitly consents."""
        if not cloud_consent:
            return None
        parts: List[str] = []
        if self.last_topic:
            parts.append(f"Last topic: {self.last_topic}")
        snap = visual_memory_manager.get_snapshot(session_id)
        active = snap.get("active_tracks", [])
        if active:
            labels = sorted({str(t.get("label", "object")).replace("_", " ") for t in active[:6]})
            parts.append(f"Currently tracked objects: {', '.join(labels)}")
        doc = visual_memory_manager.get_document_snapshot(session_id)
        if doc and isinstance(doc.get("classification"), dict):
            cls_name = doc["classification"].get("display_name", "Document")
            parts.append(f"Latest local document classification: {cls_name}")
        return "; ".join(parts) if parts else None

    def _maybe_use_gemini(
        self,
        prompt: str,
        local_resp: JarvisResponse,
        reasoning_mode: Literal["local", "auto", "gemini"],
        cloud_consent: bool,
        session_id: str,
    ) -> JarvisResponse:
        """Invoke optional Gemini text reasoning safely with automatic local fallback."""
        if reasoning_mode == "local":
            return JarvisResponse(
                speech=local_resp.speech,
                action=None,
                action_executed=False,
                context={**local_resp.context, "engine": "local", "reasoning_mode": "local"},
            )

        ctx_summary = self._build_consented_context(session_id, cloud_consent)
        result = gemini_service.reason(
            prompt=prompt,
            context_summary=ctx_summary,
            allow_visual_context=bool(cloud_consent and ctx_summary),
        )
        if result.ok:
            return JarvisResponse(
                speech=result.text,
                action=None,
                actions=None,
                action_executed=False,
                context={
                    "engine": "gemini",
                    "reasoning_mode": reasoning_mode,
                    "model": result.model,
                    "fallback_used": False,
                    "cloud_consent_used": bool(cloud_consent and ctx_summary),
                    "cloud_latency_ms": result.latency_ms,
                    "source": "cloud_reasoning",
                },
            )

        # Graceful local fallback on missing key, disabled, rate limit, timeout, malformed JSON, or network error
        return JarvisResponse(
            speech=local_resp.speech,
            action=local_resp.action,
            actions=local_resp.actions,
            action_executed=local_resp.action_executed,
            context={
                **local_resp.context,
                "engine": "local",
                "reasoning_mode": reasoning_mode,
                "fallback_used": True,
                "cloud_error": result.error_code,
                "cloud_notice": result.error_message,
            },
        )

    def _plan_vision_workflow(
        self,
        raw_cmd: str,
        original_text: str,
        ent: ExtractedEntities,
        session_id: str,
        deadline: Optional[float] = None,
    ) -> Optional[JarvisResponse]:
        """Plan a bounded, deduplicated multi-step vision workflow when >=2 vision goals are requested."""
        # Evaluate independent vision flags directly from raw_cmd so compound phrases
        # like "identify this and read text" or "describe the scene and read text" are not masked
        want_scene = (
            ent.is_scene_query
            or ent.is_scene_followup_query
            or has_any(SCENE_QUERY_PHRASES, raw_cmd)
            or has_any(SCENE_CONTEXT_FOLLOWUP_PHRASES, raw_cmd)
            or "describe what you see" in raw_cmd
        )
        want_doc = ent.is_document_query or has_any(DOCUMENT_QUERY_PHRASES, raw_cmd)
        want_ocr = ent.is_ocr_query or has_any(OCR_QUERY_PHRASES, raw_cmd)
        want_object = (
            ent.is_object_intel_query
            or ent.is_visual_query
            or has_any(VISUAL_QUESTION_PHRASES, raw_cmd)
        )
        want_memory = ent.memory_query_type is not None

        # Only trigger multi-step planner when the user clearly combines two or more distinct vision tasks
        # (guard against phrases like "what text is visible" matching both ocr + visual heuristics)
        has_conjunction = bool(re.search(r"\b(and|then|also|plus)\b|[,;]", raw_cmd))
        requested_count = sum([want_scene, want_ocr or want_doc, want_object, want_memory])
        if requested_count < 2 or not has_conjunction:
            return None

        start = time.monotonic()
        budget_end = deadline if deadline is not None else (start + WORKFLOW_TIMEOUT_SECONDS)

        planned: List[ApplicationAction] = []
        speeches: List[str] = []
        seen_tools: set[str] = set()
        reused_cache = False
        timed_out = False
        truncated = False

        def add_step(act: Optional[ApplicationAction], line: str) -> bool:
            nonlocal truncated, timed_out
            if time.monotonic() > budget_end:
                timed_out = True
                return False
            if act is None or not ToolValidator.is_allowed_tool(act.tool):
                return False
            if act.tool in seen_tools:
                return False
            if len(planned) >= MAX_WORKFLOW_STEPS:
                truncated = True
                return False
            seen_tools.add(act.tool)
            planned.append(act)
            if line:
                speeches.append(line)
            return True

        try:
            if want_memory and ent.memory_query_type is not None:
                mem_res = visual_memory_manager.query_memory(session_id, ent.memory_query_type)
                reused_cache = True
                add_step(
                    ToolValidator.query_visual_memory(
                        query_type=ent.memory_query_type,
                        speech=mem_res["speech"],
                        distinction=mem_res["distinction"],
                        snapshot=mem_res["snapshot"],
                    ),
                    mem_res["speech"],
                )

            if want_object:
                snap = visual_memory_manager.get_snapshot(session_id)
                active_tracks = snap.get("active_tracks", [])
                if active_tracks:
                    reused_cache = True
                    qa = answer_object_question(
                        question=original_text,
                        active_items=active_tracks,
                        recent_items=snap.get("recent_objects", []),
                        has_live_frame=False,
                    )
                    add_step(
                        ToolValidator.answer_object_intelligence(
                            question=original_text,
                            query_kind=qa["query_kind"],
                            status=qa["status"],
                            speech=qa["speech"],
                            inventory=qa["inventory"],
                            intelligence_items=qa["intelligence_items"],
                            needs_live_frame=False,
                        ),
                        qa["speech"],
                    )
                else:
                    add_step(
                        ToolValidator.identify_object(prompt=original_text),
                        "Checking visible objects.",
                    )

            if want_scene:
                fresh_scene = visual_memory_manager.get_scene_snapshot(session_id)
                if fresh_scene is not None:
                    reused_cache = True
                    mem_snap = visual_memory_manager.get_snapshot(session_id)
                    qa = answer_scene_question(original_text, fresh_scene, memory_snapshot=mem_snap)
                    add_step(
                        ToolValidator.answer_scene_intelligence(
                            question=original_text,
                            query_kind=qa["query_kind"],
                            status=qa["status"],
                            speech=qa["speech"],
                            scene=qa["scene"],
                            needs_live_frame=False,
                        ),
                        qa["speech"],
                    )
                else:
                    add_step(
                        ToolValidator.describe_scene(prompt=original_text),
                        "Analyzing the scene layout.",
                    )

            if want_doc:
                fresh_doc = visual_memory_manager.get_document_snapshot(session_id)
                if fresh_doc is not None:
                    reused_cache = True
                    qa = answer_document_question(original_text, fresh_doc)
                    add_step(
                        ToolValidator.answer_document_intelligence(
                            question=original_text,
                            query_kind=qa["query_kind"],
                            status=qa["status"],
                            speech=qa["speech"],
                            document=qa["document"],
                            needs_live_frame=False,
                        ),
                        qa["speech"],
                    )
                else:
                    add_step(
                        ToolValidator.extract_text(prompt=original_text),
                        "Reading text from the document.",
                    )
            elif want_ocr:
                add_step(
                    ToolValidator.extract_text(prompt=original_text),
                    "Extracting visible text.",
                )
        except Exception:
            if not planned:
                return JarvisResponse(
                    speech="I hit a temporary issue while planning those visual checks. Please try asking for one task at a time.",
                    action=None,
                    action_executed=False,
                    context={"source": "conversation", "partial_failure": True},
                )

        if not planned:
            return None

        topic = "document" if want_doc else "ocr" if want_ocr else "scene" if want_scene else "object"
        summary = " ".join(dict.fromkeys(speeches))
        if timed_out:
            summary = f"{summary} (Stopped remaining steps after reaching the time limit.)".strip()
        elif truncated:
            summary = f"{summary} (Capped at {MAX_WORKFLOW_STEPS} steps.)".strip()

        return JarvisResponse(
            speech=summary,
            action=planned[0],
            actions=planned,
            action_executed=True,
            context={
                "topic": topic,
                "workflow_steps": [a.tool for a in planned],
                "step_count": len(planned),
                "reused_cache": reused_cache,
                "timed_out": timed_out,
                "truncated_steps": truncated,
                "source": "reused_cache" if reused_cache else "observed_now",
            },
        )

    def _handle_contextual_followup(
        self,
        original_text: str,
        raw_cmd: str,
        session_id: str,
    ) -> Optional[JarvisResponse]:
        """Resolve anaphoric follow-ups using last_topic and fresh session snapshots; clarify if ambiguous."""
        if not self.last_topic:
            return JarvisResponse(
                speech=(
                    "Could you clarify what you'd like me to inspect — an object, the current scene, "
                    "a document/text, or an AR filter?"
                ),
                action=None,
                action_executed=False,
                context={"source": "clarification", "clarification_needed": True, "topic": None},
            )

        if self.last_topic in ("document", "ocr") or "document" in raw_cmd or "read it" in raw_cmd or "summarize it" in raw_cmd:
            fresh_doc = visual_memory_manager.get_document_snapshot(session_id)
            if fresh_doc is not None:
                qa = answer_document_question(original_text, fresh_doc)
                act = ToolValidator.answer_document_intelligence(
                    question=original_text,
                    query_kind=qa["query_kind"],
                    status=qa["status"],
                    speech=qa["speech"],
                    document=qa["document"],
                    needs_live_frame=False,
                )
                return JarvisResponse(
                    speech=qa["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"topic": "document", "source": "reused_cache"},
                )
            return JarvisResponse(
                speech=(
                    "The previous document scan has expired or isn't available anymore. "
                    "Ask me to 'read text' to scan the current view."
                ),
                action=None,
                action_executed=False,
                context={"topic": "document", "source": "clarification", "clarification_needed": True},
            )

        if self.last_topic == "scene":
            fresh_scene = visual_memory_manager.get_scene_snapshot(session_id)
            if fresh_scene is not None:
                mem_snap = visual_memory_manager.get_snapshot(session_id)
                qa = answer_scene_question(original_text, fresh_scene, memory_snapshot=mem_snap)
                act = ToolValidator.answer_scene_intelligence(
                    question=original_text,
                    query_kind=qa["query_kind"],
                    status=qa["status"],
                    speech=qa["speech"],
                    scene=qa["scene"],
                    needs_live_frame=False,
                )
                return JarvisResponse(
                    speech=qa["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={"topic": "scene", "source": "reused_cache"},
                )
            return JarvisResponse(
                speech="My previous scene snapshot is no longer fresh. Ask me to 'describe the scene' to inspect it again.",
                action=None,
                action_executed=False,
                context={"topic": "scene", "source": "clarification", "clarification_needed": True},
            )

        if self.last_topic == "object":
            snap = visual_memory_manager.get_snapshot(session_id)
            active_tracks = snap.get("active_tracks", [])
            recent_items = snap.get("recent_objects", [])
            if active_tracks or recent_items:
                label_hint = self.last_object_label or (
                    str(active_tracks[0].get("label", "")) if active_tracks else str(recent_items[-1].get("label", ""))
                )
                augmented_q = f"{original_text} {label_hint}".strip() if label_hint else original_text
                qa = answer_object_question(
                    question=augmented_q,
                    active_items=active_tracks,
                    recent_items=recent_items,
                    has_live_frame=not bool(active_tracks),
                )
                act = ToolValidator.answer_object_intelligence(
                    question=augmented_q,
                    query_kind=qa["query_kind"],
                    status=qa["status"],
                    speech=qa["speech"],
                    inventory=qa["inventory"],
                    intelligence_items=qa["intelligence_items"],
                    needs_live_frame=bool(qa.get("needs_live_frame")),
                )
                return JarvisResponse(
                    speech=qa["speech"],
                    action=act,
                    actions=[act],
                    action_executed=True,
                    context={
                        "topic": "object",
                        "source": "observed_now" if active_tracks else "remembered_history",
                    },
                )
            return JarvisResponse(
                speech="I don't have a fresh object observation to follow up on. Ask me 'what am I holding?' to scan again.",
                action=None,
                action_executed=False,
                context={"topic": "object", "source": "clarification", "clarification_needed": True},
            )

        return JarvisResponse(
            speech=(
                "I'm not sure which item you're referring to. Please mention whether you mean "
                "an object, the scene, a document, or a filter."
            ),
            action=None,
            action_executed=False,
            context={"source": "clarification", "clarification_needed": True},
        )


class _SessionEntry:
    def __init__(self, agent: JarvisAgent, last_accessed: float) -> None:
        self.agent = agent
        self.last_accessed = last_accessed
        self.lock = threading.Lock()


class JarvisSessionManager:
    """Thread-safe, bounded session store isolating JARVIS context across browser tabs/clients."""

    def __init__(
        self,
        max_sessions: int = 128,
        ttl_seconds: int = 1800,
    ) -> None:
        self.max_sessions = max(1, max_sessions)
        self.ttl_seconds = max(60, ttl_seconds)
        self._sessions: OrderedDict[str, _SessionEntry] = OrderedDict()
        self._lock = threading.Lock()

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, entry in self._sessions.items()
            if (now - entry.last_accessed) > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_entry(self, session_id: Optional[str]) -> tuple[str, _SessionEntry]:
        sid = (session_id or "default").strip()[:128] or "default"
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            entry = self._sessions.get(sid)
            if entry is None:
                while len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                entry = _SessionEntry(JarvisAgent(), now)
                self._sessions[sid] = entry
            else:
                entry.last_accessed = now
                self._sessions.move_to_end(sid)
            return sid, entry

    def process_command(
        self,
        session_id: Optional[str],
        text: str,
        current_filter: str = "none",
        current_scale: float = 1.0,
        current_mode: str = "filters",
        current_style: str = "classic_black",
        reasoning_mode: Literal["local", "auto", "gemini"] = "auto",
        cloud_consent: bool = False,
    ) -> JarvisResponse:
        sid, entry = self.get_entry(session_id)
        with entry.lock:
            resp = entry.agent.process_command(
                text=text,
                current_filter=current_filter,
                current_scale=current_scale,
                current_mode=current_mode,
                current_style=current_style,
                session_id=sid,
                reasoning_mode=reasoning_mode,
                cloud_consent=cloud_consent,
            )
            resp.context = {**resp.context, "session_id": sid}
            return resp

    def reset_session(self, session_id: Optional[str]) -> str:
        sid = (session_id or "default").strip()[:128] or "default"
        with self._lock:
            entry = self._sessions.get(sid)
            if entry is not None:
                with entry.lock:
                    entry.agent.reset()
                    entry.last_accessed = time.monotonic()
        visual_memory_manager.clear_session(sid)
        return sid

    def session_count(self) -> int:
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            return len(self._sessions)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id.strip(), None)

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()


jarvis_session_manager = JarvisSessionManager(
    max_sessions=settings.jarvis_max_sessions,
    ttl_seconds=settings.jarvis_session_ttl_seconds,
)
jarvis_instance = JarvisAgent()
