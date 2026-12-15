"""
Jarvis Natural Conversational AI Agent for Smart Vision AI.
Parses natural language / voice input, understands multi-variant filter categories,
routes application tool commands, maintains conversational context, and triggers
real-time visual object understanding.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

from backend.app.agent.tools import ApplicationAction, ToolValidator


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant" | "system"
    content: str


class JarvisResponse(BaseModel):
    speech: str
    action: Optional[ApplicationAction] = None
    action_executed: bool = False
    context: Dict[str, Any] = {}


@dataclass(frozen=True)
class FilterMeta:
    filter_id: str
    display_name: str
    category: str


FILTER_CATALOG: Dict[str, FilterMeta] = {
    # Glasses & Eyes
    "glasses3d": FilterMeta("glasses3d", "Classic 3D Glasses", "glasses"),
    "free_sunglasses": FilterMeta("free_sunglasses", "Low-Poly Sunglasses", "glasses"),
    "glasses": FilterMeta("glasses", "2D Sunglasses", "glasses"),
    "animatronic_eyes": FilterMeta("animatronic_eyes", "Cyber Animatronic Eyes", "glasses"),
    # Hats, Caps & Crowns
    "hat": FilterMeta("hat", "Classic Top Hat", "hats"),
    "cowboy_hat": FilterMeta("cowboy_hat", "Cowboy Hat", "hats"),
    "cap": FilterMeta("cap", "Baseball Cap", "hats"),
    "military_hat": FilterMeta("military_hat", "Military Officer Beret", "hats"),
    "kings_crown": FilterMeta("kings_crown", "King's Crown", "hats"),
    "hat_2d": FilterMeta("hat_2d", "2D Fedora Hat", "hats"),
    # Masks & Helmets
    "face_mask": FilterMeta("face_mask", "Medical Face Mask", "masks"),
    "churs_mask": FilterMeta("churs_mask", "Churs Ritual Mask", "masks"),
    "skynd_mask": FilterMeta("skynd_mask", "Band SKYND Mask", "masks"),
    "shemagh_helmet": FilterMeta("shemagh_helmet", "Tactical Shemagh Helmet", "masks"),
    "grotesque_helmet": FilterMeta("grotesque_helmet", "Knight Visor Helmet", "masks"),
    # Mustaches
    "mustache_3d": FilterMeta("mustache_3d", "Classic 3D Mustache", "mustaches"),
    "bubble_mustache": FilterMeta("bubble_mustache", "Bubble Moustache", "mustaches"),
    "mustache_2d": FilterMeta("mustache_2d", "2D Mustache", "mustaches"),
    # Beards
    "full_beard": FilterMeta("full_beard", "Full 3D Beard", "beards"),
    "pubg_beard": FilterMeta("pubg_beard", "Tactical S7 Beard", "beards"),
    # Ears & Headgear
    "bunny_ears": FilterMeta("bunny_ears", "Bunny Ears Headband", "ears"),
    "werewolf_ears": FilterMeta("werewolf_ears", "Werewolf Ears", "ears"),
    "unicorn_horn": FilterMeta("unicorn_horn", "Magical Unicorn Horn", "ears"),
    "headphone": FilterMeta("headphone", "Deer Ear Headphones", "ears"),
    # Full Body
    "wings": FilterMeta("wings", "Angel Wings", "body"),
    "military_armor": FilterMeta("military_armor", "Combat Body Armor", "body"),
}

CATEGORY_VARIANTS: Dict[str, List[str]] = {
    "glasses": ["glasses3d", "free_sunglasses", "glasses", "animatronic_eyes"],
    "glasses_only": ["glasses3d", "free_sunglasses", "glasses"],
    "hats": ["hat", "cowboy_hat", "cap", "military_hat", "kings_crown", "hat_2d"],
    "masks": ["face_mask", "churs_mask", "skynd_mask", "shemagh_helmet", "grotesque_helmet"],
    "masks_only": ["face_mask", "churs_mask", "skynd_mask"],
    "helmets": ["shemagh_helmet", "grotesque_helmet"],
    "mustaches": ["mustache_3d", "bubble_mustache", "mustache_2d"],
    "beards": ["full_beard", "pubg_beard"],
    "ears": ["bunny_ears", "werewolf_ears", "unicorn_horn", "headphone"],
    "body": ["wings", "military_armor"],
}

ALL_FILTER_CYCLE: List[str] = list(FILTER_CATALOG.keys())

GLASSES_STYLES: List[str] = ["classic_black", "woodgrain", "gold_luxury", "cyber_tint"]
GLASSES_STYLE_NAMES: Dict[str, str] = {
    "classic_black": "Matte Black",
    "woodgrain": "Woodgrain",
    "gold_luxury": "Polished Gold",
    "cyber_tint": "Cyber Cyan",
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


class JarvisAgent:
    def __init__(self, name: str = "Jarvis"):
        self.name = name
        self.history: List[ChatMessage] = []
        self.last_category: Optional[str] = None
        self.last_by_category: Dict[str, str] = {}

    def _record_turn(self, user_text: str, resp: JarvisResponse) -> JarvisResponse:
        self.history.append(ChatMessage(role="user", content=user_text))
        self.history.append(ChatMessage(role="assistant", content=resp.speech))
        if len(self.history) > 20:
            self.history = self.history[-20:]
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
        if has_any(["woodgrain", "wooden", "wood finish", "brown wood"], raw_cmd):
            return "woodgrain"
        if has_any(["gold", "golden", "gold luxury", "polished gold"], raw_cmd):
            return "gold_luxury"
        if has_any(["cyber", "cyan", "neon", "cyber tint"], raw_cmd):
            return "cyber_tint"
        if has_any(["matte black", "classic black", "black frame"], raw_cmd):
            return "classic_black"
        if want_different and has_any(["style", "finish", "color", "colour", "tint", "frame"], raw_cmd):
            cur = current_style if current_style in GLASSES_STYLES else "classic_black"
            return GLASSES_STYLES[(GLASSES_STYLES.index(cur) + 1) % len(GLASSES_STYLES)]
        return None

    def process_command(
        self,
        text: str,
        current_filter: str = "none",
        current_scale: float = 1.0,
        current_mode: str = "filters",
        current_style: str = "classic_black",
    ) -> JarvisResponse:
        """Process typed or spoken natural language and produce an actionable, natural response."""
        raw_cmd = clean_input(text)
        cur_filter = _normalize_filter_id(current_filter)
        want_different = has_any(DIFFERENCE_WORDS, raw_cmd)

        # 1. Stop Speech / Silence Commands (Highest priority)
        if has_any(
            [
                "stop talking",
                "stop speaking",
                "be quiet",
                "shut up",
                "quiet",
                "silence",
                "hush",
                "cancel speech",
            ],
            raw_cmd,
        ):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Stopping speech.",
                    action=ToolValidator.stop_speech(),
                    action_executed=True,
                ),
            )

        # 2. Filter Removal / Clear Commands
        if has_any(
            [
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
            ],
            raw_cmd,
        ) or raw_cmd == "clear":
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="All right, I've removed the filter.",
                    action=ToolValidator.remove_filter(),
                    action_executed=True,
                ),
            )

        # 3. Category / Inventory Questions (before visual identification so "what hats..." isn't treated as camera scan)
        if has_any(["what glasses", "which glasses", "all glasses", "multiple glasses", "list glasses"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "I have multiple eyewear options: Classic 3D Glasses (with Matte Black, Woodgrain, "
                        "Polished Gold, and Cyber Cyan finishes), Low-Poly Sunglasses, 2D Sunglasses, and Cyber Animatronic Eyes."
                    ),
                    action=None,
                    action_executed=False,
                ),
            )

        if has_any(["what hats", "which hats", "all hats", "multiple hats", "list hats"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "I have several hats and headwear options: Classic Top Hat, Cowboy Hat, Baseball Cap, "
                        "Military Officer Beret, King's Crown, and 2D Fedora Hat."
                    ),
                    action=None,
                    action_executed=False,
                ),
            )

        if has_any(
            [
                "show me all",
                "list filters",
                "available filters",
                "what filters",
                "show me all available filters",
            ],
            raw_cmd,
        ):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "Available filters include multiple Hats (Top Hat, Cowboy Hat, Baseball Cap, Military Beret, "
                        "King's Crown, 2D Fedora), multiple Glasses (Classic 3D Glasses in 4 finishes, Low-Poly Sunglasses, "
                        "2D Sunglasses, Animatronic Eyes), Masks & Helmets, Beards & Mustaches, Animal Ears, Body Armor, and Angel Wings."
                    ),
                    action=None,
                    action_executed=False,
                ),
            )

        # 4. Visual Understanding, Object Identification, Counting, Color & OCR
        if has_any(
            [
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
                "read this",
                "read text",
                "read the title",
                "what does it say",
                "what is this device used for",
                "what is this object used for",
                "analyze this",
                "analyse this",
                "inspect this",
                "scan object",
                "scan camera",
                "what can you see",
                "what do you see",
                "what are you seeing",
                "describe what you see",
                "describe the scene",
                "tell me what you see",
                "look at this",
                "check the camera",
                "how many objects",
                "what color is this",
                "what colour is this",
            ],
            raw_cmd,
        ):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Scanning the camera feed now.",
                    action=ToolValidator.identify_object(prompt=text),
                    action_executed=True,
                ),
            )

        # 5. Contextual Fine-Tuning: Scale (Bigger / Smaller)
        if has_any(
            [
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
            ],
            raw_cmd,
        ):
            new_scale = round(min(2.5, current_scale + 0.15), 2)
            action = ToolValidator.change_filter_scale(new_scale)
            if cur_filter and cur_filter != "none":
                filter_name = FILTER_CATALOG.get(cur_filter, FilterMeta(cur_filter, cur_filter.replace("_", " "), "")).display_name
                speech = f"Sure, increasing the size of your {filter_name}."
            else:
                speech = "Increasing the filter scale for you."
            return self._record_turn(text, JarvisResponse(speech=speech, action=action, action_executed=True))

        if has_any(
            [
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
            ],
            raw_cmd,
        ):
            new_scale = round(max(0.4, current_scale - 0.15), 2)
            action = ToolValidator.change_filter_scale(new_scale)
            if cur_filter and cur_filter != "none":
                filter_name = FILTER_CATALOG.get(cur_filter, FilterMeta(cur_filter, cur_filter.replace("_", " "), "")).display_name
                speech = f"Sure, making your {filter_name} smaller."
            else:
                speech = "Making the filter smaller for you."
            return self._record_turn(text, JarvisResponse(speech=speech, action=action, action_executed=True))

        # 6. Contextual Fine-Tuning: Position (Move Up / Move Down)
        if has_any(
            [
                "move it down",
                "move them down",
                "move down",
                "move the moustache down a little",
                "move the mustache down a little",
                "down a little",
                "lower it",
                "lower them",
                "lower",
            ],
            raw_cmd,
        ):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Moving it down a little for you.",
                    action=ToolValidator.change_filter_position(dy=-0.04),
                    action_executed=True,
                ),
            )

        if has_any(
            [
                "move it up",
                "move them up",
                "move up",
                "higher",
                "up a little",
                "raise it",
                "raise them",
                "raise",
                "move the glasses up",
            ],
            raw_cmd,
        ):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Moving it up a little for you.",
                    action=ToolValidator.change_filter_position(dy=0.04),
                    action_executed=True,
                ),
            )

        # 7. Mode Switching Commands
        if has_any(["body tracking", "turn on body tracking", "enable body tracking", "body mode"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Turning on full-body tracking.",
                    action=ToolValidator.toggle_mode("body"),
                    action_executed=True,
                ),
            )

        if has_any(["face tracking", "filters mode", "turn on filters", "face mode"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Activating AR face filters.",
                    action=ToolValidator.toggle_mode("filters"),
                    action_executed=True,
                ),
            )

        if has_any(["object detection", "detect objects", "object mode", "turn on object detection"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Activating real-time object detection.",
                    action=ToolValidator.toggle_mode("objects"),
                    action_executed=True,
                ),
            )

        if has_any(["gesture mode", "hand gestures", "gestures"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Activating hand gesture control.",
                    action=ToolValidator.toggle_mode("gestures"),
                    action_executed=True,
                ),
            )

        # 8. Explicit Unavailable Filters
        if has_any(["cat filter", "cat ears"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "I don't have a cat filter installed in the asset registry, "
                        "but I have bunny ears and werewolf ears. Would you like to try one of those?"
                    ),
                    action=None,
                    action_executed=False,
                ),
            )

        if has_any(
            [
                "astronaut helmet",
                "astronaut",
                "space helmet",
                "iron man",
                "batman",
                "dog filter",
                "puppy ears",
                "pirate hat",
                "spiderman",
            ],
            raw_cmd,
        ):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "I couldn't find that filter in your collection. You can choose from multiple glasses, "
                        "hats, crowns, masks, helmets, beards, mustaches, bunny ears, wings, or armor."
                    ),
                    action=None,
                    action_executed=False,
                ),
            )

        # 9. Specific & Multi-Variant Filter Selection

        # A. Glasses / Sunglasses / Eyes / Finishes
        requested_style = self._detect_glasses_style(raw_cmd, current_style, want_different)
        if has_any(["animatronic", "cyber eyes", "robot eyes", "animatronic eyes"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("animatronic_eyes", "Applying the Cyber Animatronic Eyes."),
            )

        if has_any(["2d glasses", "2d sunglasses", "2d shades"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("glasses", "Applying the 2D Sunglasses overlay."),
            )

        if "lowpoly" in raw_cmd or "low-poly" in raw_cmd or "low poly" in raw_cmd:
            return self._record_turn(
                text,
                self._apply_filter_response("free_sunglasses", "Sure, putting on the Low-Poly Sunglasses for you."),
            )

        if has_any(["glasses", "specs", "spectacles", "sunglasses", "shades"], raw_cmd):
            # Style-only switch on Classic 3D Glasses when explicitly requested
            if requested_style and not want_different:
                style_label = GLASSES_STYLE_NAMES[requested_style]
                return self._record_turn(
                    text,
                    self._apply_filter_response(
                        "glasses3d",
                        f"Putting on Classic 3D Glasses in {style_label}.",
                        style=requested_style,
                    ),
                )

            if requested_style and want_different and cur_filter == "glasses3d":
                style_label = GLASSES_STYLE_NAMES[requested_style]
                return self._record_turn(
                    text,
                    JarvisResponse(
                        speech=f"Switching your glasses finish to {style_label}.",
                        action=ToolValidator.set_glasses_style(requested_style),
                        action_executed=True,
                        context={"style": requested_style},
                    ),
                )

            chosen = self._pick_variant("glasses_only", cur_filter, want_different, default_id="glasses3d")
            name = FILTER_CATALOG[chosen].display_name
            if chosen == "glasses3d":
                speech = (
                    f"Switching to a different pair — {name}."
                    if cur_filter in CATEGORY_VARIANTS["glasses"] and cur_filter != chosen
                    else ("Sure, putting on your sunglasses." if ("sunglass" in raw_cmd or "shades" in raw_cmd) else "Sure, putting on your glasses.")
                )
            else:
                speech = f"Switching to a different pair of eyewear — {name}."
            return self._record_turn(text, self._apply_filter_response(chosen, speech))

        if requested_style:
            style_label = GLASSES_STYLE_NAMES[requested_style]
            if cur_filter == "glasses3d":
                return self._record_turn(
                    text,
                    JarvisResponse(
                        speech=f"Changing your glasses style to {style_label}.",
                        action=ToolValidator.set_glasses_style(requested_style),
                        action_executed=True,
                        context={"style": requested_style},
                    ),
                )
            return self._record_turn(
                text,
                self._apply_filter_response(
                    "glasses3d",
                    f"Applying Classic 3D Glasses with the {style_label} finish.",
                    style=requested_style,
                ),
            )

        # B. Hats, Caps & Crowns (explicit sub-types first, then generic/different hat)
        if has_any(["cowboy hat", "cowboy", "western hat"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("cowboy_hat", "Sure, putting on the Cowboy Hat for you."),
            )

        if has_any(["military beret", "officer beret", "military hat", "officer hat", "army hat", "beret"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("military_hat", "Applying the Military Officer Beret."),
            )

        if has_any(["baseball cap", "cap"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("cap", "Putting on the Baseball Cap for you."),
            )

        if has_any(["crown", "king's crown", "kings crown", "crown me", "royal crown"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("kings_crown", "Fitting the King's Crown onto your head."),
            )

        if has_any(["2d hat", "2d fedora", "fedora", "fedora hat"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("hat_2d", "Applying the 2D Fedora Hat."),
            )

        if has_any(["top hat", "classic hat"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("hat", "Putting on the Classic Top Hat."),
            )

        if has_any(["hat", "hats", "headwear"], raw_cmd):
            chosen = self._pick_variant("hats", cur_filter, want_different, default_id="hat")
            name = FILTER_CATALOG[chosen].display_name
            if chosen == "hat" and not (cur_filter in CATEGORY_VARIANTS["hats"] and cur_filter != chosen):
                speech = "There you go. I've added the Classic Top Hat for you."
            else:
                speech = f"Switching to a different hat — {name}."
            return self._record_turn(text, self._apply_filter_response(chosen, speech))

        # C. Mustaches
        if has_any(["2d mustache", "2d moustache"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("mustache_2d", "Applying the 2D Mustache."),
            )

        if "bubble" in raw_cmd and has_any(["moustache", "mustache"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("bubble_mustache", "Of course. Applying the Bubble Moustache."),
            )

        if has_any(["moustache", "mustache", "mustaches", "moustaches"], raw_cmd):
            chosen = self._pick_variant("mustaches", cur_filter, want_different, default_id="mustache_3d")
            name = FILTER_CATALOG[chosen].display_name
            speech = (
                "Of course. Applying the moustache filter."
                if chosen == "mustache_3d" and cur_filter != "mustache_3d"
                else f"Switching to a different style — {name}."
            )
            return self._record_turn(text, self._apply_filter_response(chosen, speech))

        # D. Beards
        if "pubg" in raw_cmd or ("tactical" in raw_cmd and has_any(["beard"], raw_cmd)):
            return self._record_turn(
                text,
                self._apply_filter_response("pubg_beard", "Of course. Applying the Tactical S7 Beard filter."),
            )

        if has_any(["beard", "beards", "full beard"], raw_cmd):
            chosen = self._pick_variant("beards", cur_filter, want_different, default_id="full_beard")
            name = FILTER_CATALOG[chosen].display_name
            speech = (
                "Of course. Applying the Full 3D Beard filter."
                if chosen == "full_beard" and cur_filter != "full_beard"
                else f"Switching to a different beard — {name}."
            )
            return self._record_turn(text, self._apply_filter_response(chosen, speech))

        # E. Masks and Helmets
        if "churs" in raw_cmd or "ritual mask" in raw_cmd:
            return self._record_turn(
                text,
                self._apply_filter_response("churs_mask", "Applying the Churs Ritual Mask."),
            )

        if has_any(["skynd", "skull mask", "father mask"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("skynd_mask", "Applying the Band SKYND Mask."),
            )

        if "shemagh" in raw_cmd or "tactical mask" in raw_cmd or "tactical helmet" in raw_cmd:
            return self._record_turn(
                text,
                self._apply_filter_response("shemagh_helmet", "Applying the Tactical Shemagh Helmet."),
            )

        if "knight" in raw_cmd or "grotesque" in raw_cmd or "visor" in raw_cmd:
            return self._record_turn(
                text,
                self._apply_filter_response("grotesque_helmet", "Applying the Knight Visor Helmet."),
            )

        if has_any(["helmet", "helmets"], raw_cmd):
            chosen = self._pick_variant("helmets", cur_filter, want_different, default_id="shemagh_helmet")
            name = FILTER_CATALOG[chosen].display_name
            return self._record_turn(text, self._apply_filter_response(chosen, f"Equipping the {name}."))

        if has_any(["face mask", "medical mask", "mask", "masks"], raw_cmd):
            chosen = self._pick_variant("masks_only", cur_filter, want_different, default_id="face_mask")
            name = FILTER_CATALOG[chosen].display_name
            return self._record_turn(text, self._apply_filter_response(chosen, f"Applying the {name}."))

        # F. Animal Ears, Horns & Headphones
        if has_any(["bunny ears", "bunny"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("bunny_ears", "Applying the Bunny Ears Headband."),
            )

        if has_any(["werewolf ears", "werewolf"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("werewolf_ears", "Applying the Werewolf Ears."),
            )

        if has_any(["unicorn horn", "unicorn"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("unicorn_horn", "Applying the Magical Unicorn Horn."),
            )

        if has_any(["headphones", "headset", "gaming headset", "deer ears"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("headphone", "Putting on the Deer Ear Headphones."),
            )

        if has_any(["ears", "animal ears", "headband"], raw_cmd):
            chosen = self._pick_variant("ears", cur_filter, want_different, default_id="bunny_ears")
            name = FILTER_CATALOG[chosen].display_name
            return self._record_turn(text, self._apply_filter_response(chosen, f"Applying the {name}."))

        # G. Full Body Accessories
        if has_any(["armor", "body armor", "combat armor", "military armor"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("military_armor", "Equipping Combat Body Armor."),
            )

        if has_any(["wings", "angel wings"], raw_cmd):
            return self._record_turn(
                text,
                self._apply_filter_response("wings", "Equipping the Angel Wings to your back now."),
            )

        # H. Generic "different / another / next / switch" without a named category
        if want_different or has_any(["surprise me", "random filter", "something cool"], raw_cmd):
            # If user says "another one" / "different one" while inside a multi-variant category, stay in category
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
            return self._record_turn(
                text,
                self._apply_filter_response(chosen, f"Switching to a different filter — {name}."),
            )

        # 10. General Conversation & Assistance
        if has_any(["hello", "hi", "hey"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech="Hello! What would you like to do?",
                    action=None,
                    action_executed=False,
                ),
            )

        if has_any(["thank you", "thanks"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(speech="You're welcome!", action=None, action_executed=False),
            )

        if has_any(["who are you", "your name"], raw_cmd):
            return self._record_turn(
                text,
                JarvisResponse(
                    speech=(
                        "I am Jarvis, your real-time Vision AI assistant. I can switch between multiple "
                        "3D and 2D AR filters, track your body and gestures, or identify objects in your camera."
                    ),
                    action=None,
                    action_executed=False,
                ),
            )

        return self._record_turn(
            text,
            JarvisResponse(
                speech=(
                    f"I understood: '{text}'. You can ask me to apply or switch between different glasses, hats, "
                    "masks, beards, or ask 'What am I holding?' to identify objects."
                ),
                action=None,
                action_executed=False,
            ),
        )


jarvis_instance = JarvisAgent()
