/**
 * TypeScript implementation of Hand Landmark definitions, Custom OK rule,
 * 5-of-7 frames stability filter, and action transition router.
 * Matches backend/app/vision/gestures/ logic 1:1.
 */

export interface Point2D {
  x: number;
  y: number;
  z?: number;
}

export const WRIST = 0;
export const THUMB_TIP = 4;
export const INDEX_MCP = 5;
export const INDEX_PIP = 6;
export const INDEX_TIP = 8;
export const MIDDLE_MCP = 9;
export const MIDDLE_PIP = 10;
export const MIDDLE_TIP = 12;
export const RING_PIP = 14;
export const RING_TIP = 16;
export const PINKY_MCP = 17;
export const PINKY_PIP = 18;
export const PINKY_TIP = 20;

export const GESTURE_THUMBS_UP = "Thumbs Up";
export const GESTURE_OPEN_PALM = "Open Palm";
export const GESTURE_PEACE = "Peace";
export const GESTURE_OK = "OK";
export const GESTURE_FIST = "Fist";
export const GESTURE_NONE = "None";

export const GESTURE_ACTIONS: Record<string, string> = {
  [GESTURE_OPEN_PALM]: "Toggle Mode Menu",
  [GESTURE_PEACE]: "Switch Next Filter",
  [GESTURE_FIST]: "Clear Overlays",
  [GESTURE_THUMBS_UP]: "Confirm / Snapshot",
  [GESTURE_OK]: "Toggle Push-to-Talk",
};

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

/**
 * Action router on transition with 650ms cooldown.
 */
export class ClientGestureActionTrigger {
  private lastFiredTime: number = 0;
  private lastFiredGesture: string = GESTURE_NONE;

  constructor(private cooldownSeconds: number = 0.65) {}

  public reset(): void {
    this.lastFiredTime = 0;
    this.lastFiredGesture = GESTURE_NONE;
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
}
