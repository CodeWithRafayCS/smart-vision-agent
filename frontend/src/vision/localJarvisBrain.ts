/**
 * 100% Client-Side JARVIS Natural-Language Brain.
 * Resolves camera controls, 3D/2D filters, calibration, Mystic VFX, Creative Studio,
 * Vision Labs, visual memory queries, OCR/document/scene intelligence, and conversation
 * directly in the browser when running without a Python FastAPI backend.
 */

import type { ApplicationActionPayload, JarvisCommandResponse } from "../api/client";
import { browserGetVisualMemorySnapshot } from "./browserVisionEngine";

interface FilterPattern {
  id: string;
  label: string;
  patterns: RegExp[];
}

const FILTER_PATTERNS: FilterPattern[] = [
  { id: "cowboy_hat", label: "Cowboy Hat", patterns: [/\bcowboy\s*hat\b/, /\bcowboy\b/] },
  { id: "military_hat", label: "Military Hat", patterns: [/\bmilitary\s*hat\b/, /\barmy\s*hat\b/] },
  { id: "hat_2d", label: "2D Top Hat", patterns: [/\b2d\s*hat\b/, /\btop\s*hat\b/] },
  { id: "cap", label: "Baseball Cap", patterns: [/\bbaseball\s*cap\b/, /\bcap\b/] },
  { id: "hat", label: "Classic Hat", patterns: [/\bclassic\s*hat\b/, /\bhat\b/] },
  { id: "kings_crown", label: "King's Crown", patterns: [/\bcrown\b/, /\bking'?s?\s*crown\b/] },
  { id: "free_sunglasses", label: "Low-Poly Sunglasses", patterns: [/\blow[-\s]?poly\s*sunglasses\b/, /\bshades\b/] },
  { id: "glasses", label: "2D Sunglasses", patterns: [/\b2d\s*(?:sun)?glasses\b/] },
  { id: "glasses3d", label: "3D Classic Glasses", patterns: [/\b(?:3d\s*)?(?:sunglasses|glasses|eyewear)\b/] },
  { id: "animatronic_eyes", label: "Animatronic Eyes", patterns: [/\banimatronic\b/, /\bcyber\s*eyes\b/] },
  { id: "churs_mask", label: "Churs Mask", patterns: [/\bchurs\b/] },
  { id: "shemagh_helmet", label: "Tactical Helmet", patterns: [/\bshemagh\b/, /\btactical\s*helmet\b/] },
  { id: "grotesque_helmet", label: "Grotesque Helmet", patterns: [/\bgrotesque\b/] },
  { id: "skynd_mask", label: "Skynd Mask", patterns: [/\bskynd\b/] },
  { id: "face_mask", label: "3D Face Mask", patterns: [/\b(?:face\s*)?mask\b/, /\bhelmet\b/] },
  { id: "bubble_mustache", label: "Bubble Mustache", patterns: [/\bbubble\s*mustache\b/] },
  { id: "mustache_2d", label: "2D Mustache", patterns: [/\b2d\s*mustache\b/] },
  { id: "mustache_3d", label: "3D Mustache", patterns: [/\bmustache\b/, /\bmoustache\b/] },
  { id: "pubg_beard", label: "PUBG Tactical Beard", patterns: [/\bpubg\s*beard\b/, /\btactical\s*beard\b/] },
  { id: "full_beard", label: "Full 3D Beard", patterns: [/\bbeard\b/] },
  { id: "bunny_ears", label: "Bunny Ears", patterns: [/\bbunny\s*ears?\b/, /\brabbit\b/] },
  { id: "werewolf_ears", label: "Werewolf Ears", patterns: [/\bwerewolf\b/, /\bwolf\s*ears?\b/] },
  { id: "unicorn_horn", label: "Unicorn Horn", patterns: [/\bunicorn\b/] },
  { id: "headphone", label: "3D Headphones", patterns: [/\bheadphone(?:s)?\b/] },
  { id: "military_armor", label: "Military Armor", patterns: [/\bmilitary\s*armor\b/, /\barmor\b/] },
  { id: "wings", label: "Angel Wings", patterns: [/\bwings\b/] },
];

export function resolveLocalJarvisCommand(
  rawText: string,
  currentFilter: string = "none",
  currentScale: number = 1.0,
  currentMode: string = "filters",
  currentStyle: string = "classic_black"
): JarvisCommandResponse {
  const t0 = performance.now();
  const text = rawText.trim();
  const lower = text.toLowerCase();

  const actions: ApplicationActionPayload[] = [];
  const speeches: string[] = [];

  const pushAction = (
    tool: string,
    parameters: Record<string, any>,
    confirmed_speech: string
  ) => {
    actions.push({ tool, parameters, confirmed_speech });
    if (confirmed_speech) speeches.push(confirmed_speech);
  };

  // Stop speech immediately
  if (/\b(?:stop\s+speaking|shut\s+up|be\s+quiet|silence|mute\s+voice)\b/.test(lower)) {
    pushAction("stop_speech", {}, "");
    return {
      status: "ok",
      speech: "Standing by.",
      action: actions[0],
      actions,
      action_executed: true,
      context: { engine: "local", mode: currentMode },
      latency_ms: Number((performance.now() - t0).toFixed(1)),
    };
  }

  // Questions asking about options rather than applying filters
  if (/\bwhich\b.*\b(?:sunglasses|glasses|eyewear)\b|\bwhat\s+(?:glasses|filters|hats)\s+do\s+you\s+have\b/.test(lower)) {
    return {
      status: "ok",
      speech:
        "I have multiple eyewear options: 3D Classic Glasses (Black, Woodgrain, Gold, Cyber Tint), Low-Poly Sunglasses, and 2D Sunglasses, plus hats, crowns, masks, ears, and wings.",
      action: null,
      actions: [],
      action_executed: false,
      context: { engine: "local", mode: currentMode },
      latency_ms: Number((performance.now() - t0).toFixed(1)),
    };
  }

  // Camera commands
  if (/\b(?:open|start|turn\s+on|enable|show)\s+(?:the\s+)?camera\b/.test(lower)) {
    pushAction("open_camera", {}, "Opening the camera now.");
  } else if (/\b(?:close|stop|turn\s+off|disable|shut\s+down)\s+(?:the\s+)?camera\b/.test(lower)) {
    pushAction("close_camera", {}, "Closing the camera.");
  }

  // Creative Studios (Air Strings, Air Scribbles, Cat's Cradle, X-Ray Mirror)
  if (/\b(?:air\s*strings?|harp\s*mode|laser\s*strings?)\b/.test(lower)) {
    pushAction("set_studio_experience", { experience: "air_strings" }, "Activating Air Strings harp studio.");
  } else if (/\b(?:air\s*scribbles?|musical\s*scribbles?|draw\s*music)\b/.test(lower)) {
    pushAction("set_studio_experience", { experience: "air_scribbles" }, "Activating Air Scribbles.");
  } else if (/\b(?:cat'?s?\s*cradle|web\s*strings?)\b/.test(lower)) {
    pushAction("set_studio_experience", { experience: "cats_cradle" }, "Activating Cat's Cradle.");
  } else if (/\b(?:x[-\s]?ray\s*mirror|mirror\s*clone|cyber\s*mirror)\b/.test(lower)) {
    pushAction("set_studio_experience", { experience: "xray_mirror" }, "Activating X-Ray Mirror.");
  } else if (/\b(?:exit|close|stop)\s+(?:creative\s+)?studio\b/.test(lower)) {
    pushAction("set_studio_experience", { experience: "none" }, "Closing Creative Studio.");
  }

  // Mystic VFX Mode & Spells
  if (/\b(?:clear|remove|stop)\s+(?:all\s+)?spells?\b|\bexit\s+mystic\b|\bmystic\s+(?:off|mode\s+off)\b/.test(lower)) {
    if (/\bexit\s+mystic\b|\bmystic\s+(?:off|mode\s+off)\b/.test(lower)) {
      pushAction("set_mystic_mode", { enabled: false }, "Deactivating Mystic Arts.");
    } else {
      pushAction("clear_mystic_spells", {}, "Cleared all Mystic spells.");
    }
  } else {
    if (/\bmystic\b|\bdoctor\s*strange\b|\bsanctum\b/.test(lower)) {
      pushAction("set_mystic_mode", { enabled: true }, "Opening Sanctum Mystic Arts.");
    }
    const elementMatch = lower.match(/\b(fire|ice|frost|lightning|electric|void|shadow|cosmic|arcane|solar|gold)\b/);
    if (elementMatch) {
      const rawEl = elementMatch[1];
      const elMap: Record<string, string> = {
        fire: "fire",
        solar: "fire",
        gold: "fire",
        ice: "ice",
        frost: "ice",
        lightning: "lightning",
        electric: "lightning",
        void: "void",
        shadow: "void",
        cosmic: "cosmic",
        arcane: "cosmic",
      };
      const el = elMap[rawEl] ?? "arcane";
      pushAction("set_mystic_element", { element: el }, `Attuned Mystic element to ${el}.`);
    }
    if (/\bshield\b|\bmandala\b/.test(lower)) {
      pushAction("cast_mystic_spell", { spell: "eldritch_shield" }, "Conjuring Eldritch Shield.");
    } else if (/\bportal\b|\bsling\s*ring\b/.test(lower)) {
      pushAction("cast_mystic_spell", { spell: "sling_portal" }, "Opening Sling Ring Portal.");
    } else if (/\bwhip\b/.test(lower)) {
      pushAction("cast_mystic_spell", { spell: "energy_whip" }, "Summoning Energy Whip.");
    } else if (/\borb\b|\bbeam\b/.test(lower)) {
      pushAction("cast_mystic_spell", { spell: "energy_orb" }, "Charging Mystic Orb.");
    }
  }

  // Visual Control Center / Labs
  if (/\bscreenshot\b|\btake\s+(?:a\s+)?(?:photo|picture|snap)\b/.test(lower)) {
    pushAction("take_screenshot", {}, "Capturing screenshot.");
  }
  if (/\b(?:start|begin)\s+recording\b/.test(lower)) {
    pushAction("set_recording", { enabled: true }, "Starting video recording.");
  } else if (/\bstop\s+recording\b/.test(lower)) {
    pushAction("set_recording", { enabled: false }, "Stopping video recording.");
  }
  if (/\b(?:neon\s+skeleton|motion\s*sense|body\s+skeleton)\b/.test(lower)) {
    const off = /\b(?:off|stop|disable|hide)\b/.test(lower);
    pushAction("set_motionsense", { enabled: !off }, off ? "MotionSense disabled." : "Activating MotionSense neon skeleton.");
  }
  if (/\bair\s*draw(?:ing)?\b/.test(lower)) {
    const off = /\b(?:off|stop|disable)\b/.test(lower);
    pushAction("set_air_drawing", { enabled: !off }, off ? "Air Drawing off." : "Air Drawing enabled.");
  }
  if (/\bclear\s+(?:the\s+)?drawing\b/.test(lower)) {
    pushAction("clear_drawing", {}, "Canvas drawing cleared.");
  }
  if (/\bundo\s+(?:the\s+)?drawing\b/.test(lower)) {
    pushAction("undo_drawing", {}, "Undid last stroke.");
  }
  if (/\bnext\s+(?:brush\s+)?color\b/.test(lower)) {
    pushAction("next_brush_color", {}, "Switched brush color.");
  }
  if (/\bblur\s+(?:the\s+)?background\b|\bstudio\s+blur\b/.test(lower)) {
    const off = /\b(?:off|stop|disable)\b/.test(lower);
    pushAction("set_background_effect", { effect: off ? "off" : "blur" }, off ? "Background blur off." : "Enabled Studio Blur backdrop.");
  } else if (/\bviolet\s+backdrop\b/.test(lower)) {
    pushAction("set_background_effect", { effect: "violet" }, "Enabled Violet backdrop.");
  }
  if (/\bdetect\s+faces?\b|\bblazeface\b/.test(lower)) {
    pushAction("detect_faces", {}, "");
  }
  if (/\blocation\s*ar\b|\bcompass\s*ar\b/.test(lower)) {
    const off = /\b(?:off|stop|disable)\b/.test(lower);
    pushAction("set_location_ar", { enabled: !off }, off ? "Location AR disabled." : "Location AR compass enabled.");
  }
  if (/\bsegment(?:ation)?\b|\blive\s+masks?\b/.test(lower)) {
    pushAction("run_segmentation", { live: /\blive\b/.test(lower) }, "");
  }
  if (/\bpose\s+estimation\b|\blive\s+pose\b/.test(lower)) {
    pushAction("run_pose_estimation", { live: /\blive\b/.test(lower) }, "");
  }
  if (/\bclassify\s+(?:the\s+)?(?:scene|image)\b/.test(lower)) {
    pushAction("classify_scene", {}, "");
  }

  // Visual Memory queries & clear
  if (/\bclear\s+(?:visual\s+)?memory\b|\bforget\s+objects\b/.test(lower)) {
    pushAction("clear_visual_memory", {}, "Cleared session visual memory.");
  } else if (
    /\b(?:what|which)\s+(?:objects\s+)?(?:have\s+)?moved\b|\bappeared\s+recently\b|\brecent\s+events\b|\bvisual\s+memory\b|\blast\s+(?:detected\s+)?object\b/.test(
      lower
    )
  ) {
    const snap = browserGetVisualMemorySnapshot();
    const moved = snap.events.filter((e) => e.event === "moved").map((e) => e.label);
    const active = snap.active_tracks.map((t) => `${t.label} in ${t.region}`);
    let speech = "Visual memory is empty right now. Switch to Object Recognition with the camera open to track items.";
    if (moved.length > 0 && /\bmoved\b/.test(lower)) {
      speech = `Recently moved objects: ${Array.from(new Set(moved)).join(", ")}.`;
    } else if (snap.events.length > 0) {
      speech = `Recent activity: ${snap.events.slice(-2).map((e) => e.description).join(" ")}`;
    } else if (active.length > 0) {
      speech = `Currently tracked: ${active.join(", ")}.`;
    }
    pushAction(
      "query_visual_memory",
      {
        distinction: active.length > 0 ? "current" : snap.events.length > 0 ? "historical" : "none",
        snapshot: snap,
      },
      speech
    );
  }

  // Visual OCR / Scene / Object Identification
  if (/\b(?:read\s+(?:the\s+)?text|what\s+does\s+(?:this|it)\s+say|ocr|summarize\s+(?:this\s+)?(?:page|document))\b/.test(lower)) {
    pushAction("extract_text", {}, "");
  } else if (/\b(?:describe\s+(?:the\s+)?scene|what\s+is\s+happening|analyze\s+scene|what'?s\s+around\s+me)\b/.test(lower)) {
    pushAction("describe_scene", { prompt: text }, "");
  } else if (
    /\b(?:what\s+(?:am\s+i\s+holding|is\s+this|objects?\s+(?:can\s+you|do\s+you)\s+see|is\s+in\s+front)|identify\s+object|how\s+many\s+\w+|where\s+is\s+the\s+\w+)\b/.test(
      lower
    )
  ) {
    pushAction("identify_object", { prompt: text }, "");
  }

  // Mode switching
  if (/\bobject\s+(?:detection|recognition|mode)\b/.test(lower)) {
    pushAction("set_mode", { mode: "objects" }, "Switched to Object Recognition mode.");
  } else if (/\bhand\s+gesture\s*mode\b|\bgesture\s+controls?\b/.test(lower)) {
    pushAction("set_mode", { mode: "gestures" }, "Switched to Hand Gestures mode.");
  } else if (/\b(?:full[-\s]?body|body\s+tracking)\s+mode\b/.test(lower)) {
    pushAction("set_mode", { mode: "body" }, "Switched to Full-Body Tracking mode.");
  } else if (/\b(?:filter|ar)\s+mode\b/.test(lower)) {
    pushAction("set_mode", { mode: "filters" }, "Switched to 3D Face Filters mode.");
  } else if (/\bpreview\s+mode\b/.test(lower)) {
    pushAction("set_mode", { mode: "preview" }, "Switched to Camera Preview mode.");
  }

  // Remove filter
  if (/\b(?:remove|clear|take\s+off|hide)\s+(?:all\s+)?(?:the\s+)?(?:filter|glasses|hat|crown|mask|beard|mustache|wings)\b/.test(lower)) {
    pushAction("remove_filter", {}, "Removed active filters.");
  } else {
    // Styles for 3D glasses
    let requestedStyle: string | null = null;
    if (/\bcyberpunk|\bcyber\s*tint\b|\bneon\b/.test(lower)) requestedStyle = "cyber_tint";
    else if (/\bgold\b|\bluxury\b/.test(lower)) requestedStyle = "gold_luxury";
    else if (/\bwoodgrain\b|\bwood\b/.test(lower)) requestedStyle = "woodgrain";
    else if (/\bclassic\s*black\b/.test(lower)) requestedStyle = "classic_black";

    // Filter match
    let matchedFilter: FilterPattern | null = null;
    for (const fp of FILTER_PATTERNS) {
      if (fp.patterns.some((rx) => rx.test(lower))) {
        matchedFilter = fp;
        break;
      }
    }

    if (matchedFilter && (/\bput\s+on\b|\bwear\b|\bapply\b|\bshow\b|\btry\b|\benable\b|\bgive\s+me\b|\bswitch\s+to\b|\buse\b/.test(lower) || actions.length === 0 || text.split(/\s+/).length <= 5)) {
      pushAction(
        "set_filter",
        {
          filter_id: matchedFilter.id,
          ...(requestedStyle && matchedFilter.id === "glasses3d" ? { style: requestedStyle } : {}),
        },
        `Applying ${matchedFilter.label}.`
      );
    } else if (requestedStyle && currentStyle !== requestedStyle) {
      pushAction("set_glasses_style", { style: requestedStyle }, `Switched glasses style to ${requestedStyle.replace(/_/g, " ")}.`);
    }
  }

  // Scale adjustments
  if (/\b(?:bigger|larger|increase\s+size|scale\s+up|zoom\s+in)\b/.test(lower)) {
    const next = Math.min(2.5, Number((currentScale + 0.15).toFixed(2)));
    pushAction("change_filter_scale", { scale: next }, "Increased filter size.");
  } else if (/\b(?:smaller|decrease\s+size|scale\s+down|shrink)\b/.test(lower)) {
    const next = Math.max(0.5, Number((currentScale - 0.15).toFixed(2)));
    pushAction("change_filter_scale", { scale: next }, "Decreased filter size.");
  }

  // Position nudges
  if (/\bmove\s+up\b|\bhigher\b/.test(lower)) {
    pushAction("change_filter_position", { heightOffset: 0.05, depthOffset: 0 }, "Moved filter up.");
  } else if (/\bmove\s+down\b|\blower\b/.test(lower)) {
    pushAction("change_filter_position", { heightOffset: -0.05, depthOffset: 0 }, "Moved filter down.");
  } else if (/\bcloser\b|\bforward\b/.test(lower)) {
    pushAction("change_filter_position", { heightOffset: 0, depthOffset: 0.05 }, "Moved filter closer.");
  } else if (/\bfarther\b|\bfurther\b|\bback\b/.test(lower)) {
    pushAction("change_filter_position", { heightOffset: 0, depthOffset: -0.05 }, "Moved filter back.");
  }

  if (/\breset\s+(?:session|chat|everything)\b/.test(lower)) {
    pushAction("reset_session", {}, "Session reset.");
  }

  if (actions.length > 0) {
    const combinedSpeech = speeches.filter(Boolean).join(" ") || "Done.";
    return {
      status: "ok",
      speech: combinedSpeech,
      action: actions[0],
      actions,
      action_executed: true,
      context: { engine: "local", mode: currentMode, filter: currentFilter },
      latency_ms: Number((performance.now() - t0).toFixed(1)),
    };
  }

  // Friendly browser-local conversational responses
  let conversational =
    "I'm running directly in your browser. Say 'open camera', 'put on cowboy hat', 'mystic mode', 'air strings', 'read text', or 'what objects do you see?'.";
  if (/\b(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b/.test(lower)) {
    conversational = "Hello! JARVIS Browser Vision is ready. Say 'open camera' anytime to start.";
  } else if (/\bwho\s+are\s+you\b|\bwhat\s+are\s+you\b/.test(lower)) {
    conversational =
      "I am JARVIS, your browser-native Smart Vision assistant powered by MediaPipe Tasks, Three.js 3D AR, and client-side OCR.";
  } else if (/\bwhat\s+time\b|\bcurrent\s+time\b/.test(lower)) {
    conversational = `It is currently ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}.`;
  } else if (/\bwhat\s+date\b|\btoday'?s\s+date\b/.test(lower)) {
    conversational = `Today is ${new Date().toLocaleDateString("en-US", { weekday: "long", month: "long", day: "numeric", year: "numeric" })}.`;
  } else if (/\bhelp\b|\bwhat\s+can\s+you\s+do\b|\bcommands\b/.test(lower)) {
    conversational =
      "Try: 'open camera', 'put on cowboy hat', 'mystic mode', 'air strings', 'air scribbles', 'neon skeleton', 'read text', or 'describe scene'.";
  }

  return {
    status: "ok",
    speech: conversational,
    action: null,
    actions: [],
    action_executed: false,
    context: { engine: "local", mode: currentMode },
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };
}
