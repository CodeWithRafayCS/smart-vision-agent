/**
 * TypeScript implementation of Hand Landmark definitions, Custom OK rule,
 * 5-of-7 frames stability filter, and action transition router.
 *
 * Shared constants (landmark indices, canonical gesture names, actions, thresholds)
 * are imported from shared/config/vision_constants.json (shared with backend/app/vision/gestures/rules.py).
 * Intentional platform difference: browser TS pairs lightweight upright checks with
 * MediaPipe's built-in GestureRecognizer fusion (`resolveHandGesture`), whereas Python
 * backend/prototype rules apply hand-axis vector tilt compensation for standalone OpenCV loops.
 */

import visionConstants from "../../../shared/config/vision_constants.json";

export interface Point2D {
  x: number;
  y: number;
  z?: number;
}

const GL = visionConstants.gestures.landmarks;
const GC = visionConstants.gestures.canonical;
const GT = visionConstants.gestures.thresholds;

export const WRIST = GL.WRIST;
export const THUMB_TIP = GL.THUMB_TIP;
export const INDEX_MCP = GL.INDEX_MCP;
export const INDEX_PIP = GL.INDEX_PIP;
export const INDEX_TIP = GL.INDEX_TIP;
export const MIDDLE_MCP = GL.MIDDLE_MCP;
export const MIDDLE_PIP = GL.MIDDLE_PIP;
export const MIDDLE_TIP = GL.MIDDLE_TIP;
export const RING_PIP = GL.RING_PIP;
export const RING_TIP = GL.RING_TIP;
export const PINKY_MCP = GL.PINKY_MCP;
export const PINKY_PIP = GL.PINKY_PIP;
export const PINKY_TIP = GL.PINKY_TIP;

export const GESTURE_THUMBS_UP = GC.THUMBS_UP;
export const GESTURE_OPEN_PALM = GC.OPEN_PALM;
export const GESTURE_PEACE = GC.PEACE;
export const GESTURE_OK = GC.OK;
export const GESTURE_FIST = GC.FIST;
export const GESTURE_NONE = GC.NONE;

export const OK_THRESHOLD_DEFAULT = GT.ok_circle_ratio;
export const MIN_PALM_WIDTH = GT.min_palm_width;
export const GESTURE_CONFIDENCE_THRESHOLD_DEFAULT = GT.confidence_threshold ?? 0.65;

export const GESTURE_ACTIONS: Record<string, string> = {
  ...visionConstants.gestures.actions,
};

export type CanonicalGesture =
  | typeof GESTURE_THUMBS_UP
  | typeof GESTURE_OPEN_PALM
  | typeof GESTURE_PEACE
  | typeof GESTURE_OK
  | typeof GESTURE_FIST;

export const CANONICAL_GESTURES: CanonicalGesture[] = [
  GESTURE_OPEN_PALM,
  GESTURE_PEACE,
  GESTURE_FIST,
  GESTURE_THUMBS_UP,
  GESTURE_OK,
];

export type SafeGestureActionId =
  | "none"
  | "next_tab"
  | "prev_tab"
  | "toggle_settings_panel"
  | "toggle_dev_panel"
  | "scroll_down"
  | "scroll_up"
  | "pause_resume_preview"
  | "next_filter"
  | "clear_overlays"
  | "toggle_object_mode";

export interface SafeGestureActionDef {
  id: SafeGestureActionId;
  label: string;
  description: string;
}

export const SAFE_GESTURE_ACTIONS: SafeGestureActionDef[] = [
  { id: "none", label: "No Action (Disabled)", description: "Ignore this gesture." },
  { id: "next_tab", label: "Next App Tab", description: "Switch to the next vision mode tab." },
  { id: "prev_tab", label: "Previous App Tab", description: "Switch to the previous vision mode tab." },
  {
    id: "toggle_settings_panel",
    label: "Open/Close Settings Panel",
    description: "Toggle the in-app Settings dialog.",
  },
  {
    id: "toggle_dev_panel",
    label: "Toggle Diagnostics Mode",
    description: "Show or hide developer diagnostics.",
  },
  { id: "scroll_down", label: "Scroll Down", description: "Scroll the application view down." },
  { id: "scroll_up", label: "Scroll Up", description: "Scroll the application view up." },
  {
    id: "pause_resume_preview",
    label: "Pause/Resume Preview",
    description: "Pause or resume the live camera preview video.",
  },
  {
    id: "next_filter",
    label: "Switch Next Filter",
    description: "Cycle to the next AR filter overlay.",
  },
  {
    id: "clear_overlays",
    label: "Clear Overlays",
    description: "Clear active AR face/body overlays.",
  },
  {
    id: "toggle_object_mode",
    label: "Toggle Object Mode",
    description: "Switch between Gestures and Object Recognition mode.",
  },
];

export const SAFE_GESTURE_ACTION_SET: ReadonlySet<string> = new Set(
  SAFE_GESTURE_ACTIONS.map((a) => a.id)
);

export function isSafeGestureAction(value: unknown): value is SafeGestureActionId {
  return typeof value === "string" && SAFE_GESTURE_ACTION_SET.has(value);
}

export function getSafeGestureActionLabel(actionId: SafeGestureActionId): string {
  return SAFE_GESTURE_ACTIONS.find((a) => a.id === actionId)?.label ?? "No Action (Disabled)";
}

export const DEFAULT_GESTURE_MAPPINGS: Record<CanonicalGesture, SafeGestureActionId> = {
  [GESTURE_OPEN_PALM]: isSafeGestureAction(visionConstants.gestures.default_ui_mappings?.["Open Palm"])
    ? visionConstants.gestures.default_ui_mappings["Open Palm"]
    : "toggle_settings_panel",
  [GESTURE_PEACE]: isSafeGestureAction(visionConstants.gestures.default_ui_mappings?.["Peace"])
    ? visionConstants.gestures.default_ui_mappings["Peace"]
    : "next_filter",
  [GESTURE_FIST]: isSafeGestureAction(visionConstants.gestures.default_ui_mappings?.["Fist"])
    ? visionConstants.gestures.default_ui_mappings["Fist"]
    : "clear_overlays",
  [GESTURE_THUMBS_UP]: isSafeGestureAction(visionConstants.gestures.default_ui_mappings?.["Thumbs Up"])
    ? visionConstants.gestures.default_ui_mappings["Thumbs Up"]
    : "next_tab",
  [GESTURE_OK]: isSafeGestureAction(visionConstants.gestures.default_ui_mappings?.["OK"])
    ? visionConstants.gestures.default_ui_mappings["OK"]
    : "pause_resume_preview",
};

/**
 * Ensures every mapped action strictly belongs to the harmless UI allowlist.
 * Any unknown or disallowed value is coerced safely to "none".
 */
export function sanitizeGestureMappings(
  raw?: Partial<Record<string, unknown>>
): Record<CanonicalGesture, SafeGestureActionId> {
  const result = { ...DEFAULT_GESTURE_MAPPINGS };
  if (!raw) return result;
  for (const gesture of CANONICAL_GESTURES) {
    if (Object.prototype.hasOwnProperty.call(raw, gesture)) {
      const candidate = raw[gesture];
      result[gesture] = isSafeGestureAction(candidate) ? candidate : "none";
    }
  }
  return result;
}

export type HandSide = "Left" | "Right" | "Unknown";

export type GestureIgnoreReason =
  | "disabled"
  | "camera_stopped"
  | "preview_paused"
  | "tracking_lost"
  | "low_confidence"
  | "multi_hand_conflict"
  | "stabilizing"
  | "cooldown"
  | "awaiting_neutral"
  | "unmapped";

export function normalizeHandedness(label?: string | null): HandSide {
  if (typeof label !== "string") return "Unknown";
  const lower = label.trim().toLowerCase();
  if (lower === "left") return "Left";
  if (lower === "right") return "Right";
  return "Unknown";
}

export interface HandGestureCandidate {
  gesture: string;
  confidence: number;
  isOK: boolean;
  handedness?: string | null;
}

export interface HandSelectionResult {
  gesture: string;
  confidence: number;
  isOK: boolean;
  handedness: HandSide;
  conflict: boolean;
  lowConfidenceRejected: boolean;
}

/**
 * Resolves 1 or 2 detected hands deterministically:
 * - Rejects gestures below `minConfidence`.
 * - Flags multi-hand conflict when two hands hold DIFFERENT confident gestures.
 * - When both hands hold the same gesture, picks higher confidence (ties favor Right).
 */
export function selectPrimaryHandGesture(
  hands: HandGestureCandidate[],
  minConfidence: number = GESTURE_CONFIDENCE_THRESHOLD_DEFAULT
): HandSelectionResult {
  if (!hands || hands.length === 0) {
    return {
      gesture: GESTURE_NONE,
      confidence: 0,
      isOK: false,
      handedness: "Unknown",
      conflict: false,
      lowConfidenceRejected: false,
    };
  }

  let lowConfidenceRejected = false;
  let bestRejected: { gesture: string; confidence: number; isOK: boolean; handedness: HandSide } | null = null;
  const accepted: Array<{ gesture: string; confidence: number; isOK: boolean; handedness: HandSide }> = [];

  for (const h of hands) {
    const side = normalizeHandedness(h.handedness);
    if (h.gesture === GESTURE_NONE) continue;
    if (h.confidence < minConfidence) {
      lowConfidenceRejected = true;
      if (!bestRejected || h.confidence > bestRejected.confidence) {
        bestRejected = { gesture: h.gesture, confidence: h.confidence, isOK: h.isOK, handedness: side };
      }
      continue;
    }
    accepted.push({ gesture: h.gesture, confidence: h.confidence, isOK: h.isOK, handedness: side });
  }

  if (accepted.length === 0) {
    if (bestRejected) {
      return {
        ...bestRejected,
        conflict: false,
        lowConfidenceRejected: true,
      };
    }
    return {
      gesture: GESTURE_NONE,
      confidence: 0,
      isOK: false,
      handedness: normalizeHandedness(hands[0]?.handedness),
      conflict: false,
      lowConfidenceRejected: false,
    };
  }

  const distinctGestures = new Set(accepted.map((a) => a.gesture));
  if (distinctGestures.size > 1) {
    // Safety rule: do not arbitrarily execute one hand's action when two hands disagree
    const highest = accepted.reduce((best, cur) => (cur.confidence > best.confidence ? cur : best));
    return {
      gesture: GESTURE_NONE,
      confidence: highest.confidence,
      isOK: false,
      handedness: highest.handedness,
      conflict: true,
      lowConfidenceRejected,
    };
  }

  // All accepted hands agree on the same gesture: pick highest confidence, tie-break Right > Left > Unknown
  const winner = accepted.reduce((best, cur) => {
    if (cur.confidence > best.confidence) return cur;
    if (cur.confidence === best.confidence && cur.handedness === "Right" && best.handedness !== "Right") {
      return cur;
    }
    return best;
  });

  return {
    ...winner,
    conflict: false,
    lowConfidenceRejected: false,
  };
}

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

export function dist2D(p1: Point2D, p2: Point2D): number {
  return Math.hypot(p2.x - p1.x, p2.y - p1.y);
}

/**
 * Custom OK rule (Phase 3 Specification):
 * 1. Palm width = dist(knuckle 5, knuckle 17)
 * 2. Circle ratio = dist(thumb 4, index 8) / palm width < 0.12
 * 3. Middle, Ring, Pinky fingertips above their PIP joints in image coords (y_tip < y_pip)
 */
export function evaluateCustomOK(
  landmarks: Point2D[],
  okThreshold: number = 0.12
): { isOK: boolean; confidence: number; circleRatio: number } {
  if (landmarks.length < 21) {
    return { isOK: false, confidence: 0, circleRatio: 1.0 };
  }

  const palmWidth = dist2D(landmarks[INDEX_MCP], landmarks[PINKY_MCP]);
  if (palmWidth < 0.001) {
    return { isOK: false, confidence: 0, circleRatio: 1.0 };
  }

  const thumbIndexDist = dist2D(landmarks[THUMB_TIP], landmarks[INDEX_TIP]);
  const circleRatio = thumbIndexDist / palmWidth;
  const circlePass = circleRatio < okThreshold;

  const middleExt = landmarks[MIDDLE_TIP].y < landmarks[MIDDLE_PIP].y;
  const ringExt = landmarks[RING_TIP].y < landmarks[RING_PIP].y;
  const pinkyExt = landmarks[PINKY_TIP].y < landmarks[PINKY_PIP].y;

  const extensionPass = middleExt && ringExt && pinkyExt;
  const isOK = circlePass && extensionPass;

  const confidence = isOK
    ? Math.max(0, Math.min(1, 1 - (circleRatio / okThreshold) * 0.5))
    : 0;

  return { isOK, confidence, circleRatio };
}

/**
 * Classifies 21 normalized landmarks into one of the 5 canonical gestures.
 */
export function classifyGesture(
  landmarks: Point2D[],
  okThreshold: number = 0.12
): { gesture: string; confidence: number; isOK: boolean } {
  if (landmarks.length < 21) {
    return { gesture: GESTURE_NONE, confidence: 0, isOK: false };
  }

  const palmWidth = dist2D(landmarks[INDEX_MCP], landmarks[PINKY_MCP]);
  if (palmWidth < 0.04) {
    return { gesture: GESTURE_NONE, confidence: 0, isOK: false };
  }

  // 1. Custom OK takes precedence
  const okResult = evaluateCustomOK(landmarks, okThreshold);
  if (okResult.isOK) {
    return { gesture: GESTURE_OK, confidence: okResult.confidence, isOK: true };
  }

  const indexExt = landmarks[INDEX_TIP].y < landmarks[INDEX_PIP].y;
  const midExt = landmarks[MIDDLE_TIP].y < landmarks[MIDDLE_PIP].y;
  const ringExt = landmarks[RING_TIP].y < landmarks[RING_PIP].y;
  const pinkyExt = landmarks[PINKY_TIP].y < landmarks[PINKY_PIP].y;
  const extendedCount = (indexExt ? 1 : 0) + (midExt ? 1 : 0) + (ringExt ? 1 : 0) + (pinkyExt ? 1 : 0);

  // 2. Thumbs Up
  const thumbUp = landmarks[THUMB_TIP].y < landmarks[1].y && dist2D(landmarks[THUMB_TIP], landmarks[WRIST]) > dist2D(landmarks[2], landmarks[WRIST]);
  if (thumbUp && extendedCount === 0) {
    return { gesture: GESTURE_THUMBS_UP, confidence: 0.9, isOK: false };
  }

  // 3. Fist
  if (extendedCount === 0) {
    return { gesture: GESTURE_FIST, confidence: 0.88, isOK: false };
  }

  // 4. Peace / Victory
  if (indexExt && midExt && !ringExt && !pinkyExt) {
    const separation = dist2D(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) / palmWidth;
    if (separation > 0.25) {
      return { gesture: GESTURE_PEACE, confidence: 0.92, isOK: false };
    }
  }

  // 5. Open Palm
  if (extendedCount === 4) {
    return { gesture: GESTURE_OPEN_PALM, confidence: 0.95, isOK: false };
  }

  return { gesture: GESTURE_NONE, confidence: 0, isOK: false };
}

export interface MediaPipeGestureCategory {
  categoryName: string;
  score: number;
}

const MEDIAPIPE_GESTURE_MAP: Record<string, string> = {
  Closed_Fist: GESTURE_FIST,
  Open_Palm: GESTURE_OPEN_PALM,
  Thumb_Up: GESTURE_THUMBS_UP,
  Victory: GESTURE_PEACE,
};

/**
 * Combines our custom geometric classifier (with OK pinch precedence) and
 * MediaPipe's built-in GestureRecognizer category scores for a detected hand.
 */
export function resolveHandGesture(
  landmarks: Point2D[],
  mediapipeCategories?: MediaPipeGestureCategory[],
  okThreshold: number = 0.12
): { gesture: string; confidence: number; isOK: boolean } {
  const geo = classifyGesture(landmarks, okThreshold);
  if (geo.isOK) {
    return geo;
  }

  const topMp = mediapipeCategories?.[0];
  const mappedMp = topMp ? MEDIAPIPE_GESTURE_MAP[topMp.categoryName] : undefined;

  if (geo.gesture !== GESTURE_NONE) {
    if (mappedMp && mappedMp === geo.gesture && topMp) {
      return {
        gesture: geo.gesture,
        confidence: Math.max(geo.confidence, topMp.score),
        isOK: false,
      };
    }
    return geo;
  }

  if (mappedMp && topMp && topMp.score >= 0.55) {
    return { gesture: mappedMp, confidence: topMp.score, isOK: false };
  }

  return geo;
}

/**
 * Sliding window stability filter: requires 5 hits out of last 7 frames.
 */
export class ClientGestureStabilityTracker {
  private window: string[] = [];
  public stableGesture: string = GESTURE_NONE;

  constructor(private windowSize: number = 7, private minHits: number = 5) {}

  public reset(): void {
    this.window = [];
    this.stableGesture = GESTURE_NONE;
  }

  public update(rawGesture: string): string {
    this.window.push(rawGesture);
    if (this.window.length > this.windowSize) {
      this.window.shift();
    }

    if (this.window.length < this.minHits) {
      this.stableGesture = GESTURE_NONE;
      return this.stableGesture;
    }

    const counts: Record<string, number> = {};
    for (const g of this.window) {
      counts[g] = (counts[g] || 0) + 1;
    }

    let topGesture = GESTURE_NONE;
    let maxCount = 0;
    for (const [g, count] of Object.entries(counts)) {
      if (count > maxCount) {
        maxCount = count;
        topGesture = g;
      }
    }

    if (topGesture !== GESTURE_NONE && maxCount >= this.minHits) {
      this.stableGesture = topGesture;
    } else if (maxCount >= this.minHits) {
      this.stableGesture = GESTURE_NONE;
    }

    return this.stableGesture;
  }
}

export interface SafeGestureTriggerInput {
  enabled: boolean;
  isStreaming: boolean;
  previewPaused?: boolean;
  trackingLost: boolean;
  multiHandConflict?: boolean;
  lowConfidenceRejected?: boolean;
  rawGesture: string;
  stableGesture: string;
  confidence: number;
  minConfidence: number;
  mappings: Record<string, SafeGestureActionId>;
}

export interface SafeGestureTriggerOutput {
  actionId: SafeGestureActionId | null;
  actionLabel: string | null;
  ignoredReason: GestureIgnoreReason | null;
  ignoredMessage: string | null;
  cooldownProgress: number;
  awaitingNeutral: boolean;
}

/**
 * Action router on transition with 650ms cooldown, neutral-state reset,
 * confidence gating, multi-hand safety, and explicit UI-action allowlisting.
 */
export class ClientGestureActionTrigger {
  private lastFiredTime: number = 0;
  private lastFiredGesture: string = GESTURE_NONE;
  private requiresNeutralReset: boolean = false;

  constructor(private cooldownSeconds: number = 0.65) {}

  public reset(): void {
    this.lastFiredTime = 0;
    this.lastFiredGesture = GESTURE_NONE;
    this.requiresNeutralReset = false;
  }

  public process(stableGesture: string): { action: string | null; cooldownProgress: number } {
    const now = performance.now() / 1000;
    const elapsed = now - this.lastFiredTime;
    const cooldownProgress = Math.min(1.0, elapsed / this.cooldownSeconds);

    let triggeredAction: string | null = null;

    if (
      stableGesture !== GESTURE_NONE &&
      stableGesture !== this.lastFiredGesture &&
      cooldownProgress >= 1.0
    ) {
      const desc = GESTURE_ACTIONS[stableGesture];
      if (desc) {
        triggeredAction = desc;
        this.lastFiredTime = now;
        this.lastFiredGesture = stableGesture;
        return { action: triggeredAction, cooldownProgress: 0.0 };
      }
    }

    if (stableGesture === GESTURE_NONE) {
      this.lastFiredGesture = GESTURE_NONE;
    }

    return { action: triggeredAction, cooldownProgress };
  }

  public processSafe(input: SafeGestureTriggerInput): SafeGestureTriggerOutput {
    const now = performance.now() / 1000;
    const elapsed = this.lastFiredTime > 0 ? Math.max(0, now - this.lastFiredTime) : this.cooldownSeconds;
    const cooldownProgress = Math.min(1.0, elapsed / this.cooldownSeconds);

    if (!input.enabled) {
      this.requiresNeutralReset = false;
      this.lastFiredGesture = GESTURE_NONE;
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "disabled",
        ignoredMessage: "Gesture control is disabled.",
        cooldownProgress,
        awaitingNeutral: false,
      };
    }

    if (!input.isStreaming) {
      this.requiresNeutralReset = false;
      this.lastFiredGesture = GESTURE_NONE;
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "camera_stopped",
        ignoredMessage: "Camera is stopped; gestures cannot trigger actions.",
        cooldownProgress,
        awaitingNeutral: false,
      };
    }

    if (input.previewPaused) {
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "preview_paused",
        ignoredMessage: "Camera preview is paused.",
        cooldownProgress,
        awaitingNeutral: this.requiresNeutralReset,
      };
    }

    if (input.trackingLost) {
      // Losing tracking clears neutral latch once hand disappears safely
      this.requiresNeutralReset = false;
      this.lastFiredGesture = GESTURE_NONE;
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "tracking_lost",
        ignoredMessage: "No hand tracked in frame.",
        cooldownProgress,
        awaitingNeutral: false,
      };
    }

    if (input.multiHandConflict) {
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "multi_hand_conflict",
        ignoredMessage: "Ignored: conflicting gestures detected on both hands.",
        cooldownProgress,
        awaitingNeutral: this.requiresNeutralReset,
      };
    }

    if (
      input.lowConfidenceRejected ||
      (input.rawGesture !== GESTURE_NONE && input.confidence < input.minConfidence)
    ) {
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "low_confidence",
        ignoredMessage: `Ignored: confidence ${Math.round(input.confidence * 100)}% below ${Math.round(
          input.minConfidence * 100
        )}% threshold.`,
        cooldownProgress,
        awaitingNeutral: this.requiresNeutralReset,
      };
    }

    if (input.stableGesture === GESTURE_NONE) {
      this.requiresNeutralReset = false;
      this.lastFiredGesture = GESTURE_NONE;
      if (input.rawGesture !== GESTURE_NONE) {
        return {
          actionId: null,
          actionLabel: null,
          ignoredReason: "stabilizing",
          ignoredMessage: `Stabilizing "${input.rawGesture}" (hold steady briefly)...`,
          cooldownProgress,
          awaitingNeutral: false,
        };
      }
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: null,
        ignoredMessage: null,
        cooldownProgress,
        awaitingNeutral: false,
      };
    }

    // Strict neutral-state reset: after ANY action fires, require Neutral (None) before next trigger
    if (this.requiresNeutralReset || input.stableGesture === this.lastFiredGesture) {
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "awaiting_neutral",
        ignoredMessage: "Ignored: relax hand to neutral before next action.",
        cooldownProgress,
        awaitingNeutral: true,
      };
    }

    if (cooldownProgress < 1.0) {
      const remainingMs = Math.max(0, Math.round((this.cooldownSeconds - elapsed) * 1000));
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "cooldown",
        ignoredMessage: `Ignored: cooldown active (${remainingMs}ms remaining).`,
        cooldownProgress,
        awaitingNeutral: false,
      };
    }

    const candidate = input.mappings[input.stableGesture];
    if (!isSafeGestureAction(candidate) || candidate === "none") {
      return {
        actionId: null,
        actionLabel: null,
        ignoredReason: "unmapped",
        ignoredMessage: `Ignored: "${input.stableGesture}" is not mapped to an allowed action.`,
        cooldownProgress,
        awaitingNeutral: false,
      };
    }

    this.lastFiredTime = now;
    this.lastFiredGesture = input.stableGesture;
    this.requiresNeutralReset = true;

    return {
      actionId: candidate,
      actionLabel: getSafeGestureActionLabel(candidate),
      ignoredReason: null,
      ignoredMessage: null,
      cooldownProgress: 0.0,
      awaitingNeutral: true,
    };
  }
}
