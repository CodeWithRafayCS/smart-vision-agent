import { HandClassification, HandLandmark, MysticGesture } from "../types";
import { LandmarkSmoother, MotionHistory } from "./GestureSmoothing";

function dist2(a: { x: number; y: number }, b: { x: number; y: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function isFingerExtended(
  lms: { x: number; y: number; z: number }[],
  tipIdx: number,
  pipIdx: number,
  wristIdx: number = 0,
  ratio: number = 1.12
): boolean {
  const dTip = dist2(lms[tipIdx], lms[wristIdx]);
  const dPip = dist2(lms[pipIdx], lms[wristIdx]);
  return dTip > dPip * ratio;
}

function handCenterOf(lms: { x: number; y: number; z: number }[]): {
  x: number;
  y: number;
  z: number;
} {
  const idxs = [0, 5, 9, 13, 17];
  let x = 0;
  let y = 0;
  let z = 0;
  for (const i of idxs) {
    x += lms[i].x;
    y += lms[i].y;
    z += lms[i].z;
  }
  return { x: x / idxs.length, y: y / idxs.length, z: z / idxs.length };
}

function computeWristAngle(lms: { x: number; y: number }[]): number {
  // Angle relative to vertical-up so holding a hand straight upright gives 0 rad
  return Math.atan2(lms[9].y - lms[0].y, lms[9].x - lms[0].x) + Math.PI / 2;
}

export interface HandLabelInfo {
  categoryName?: string;
  score?: number;
}

const EMPTY_CLASSIFICATION: HandClassification = {
  gesture: "none",
  confidence: 0,
  handedness: "unknown",
  wristAngle: 0,
  handCenter: { x: 0.5, y: 0.5, z: 0 },
  indexTip: { x: 0.5, y: 0.4, z: 0 },
  palmScale: 0.14,
  secondaryCenter: null,
  handDistance: 0,
  spreadVelocity: 0,
  aimDir: { x: 0, y: -1 },
  pinchActive: false,
  pinchPoint: null,
  depthDelta: 0,
  horizontalVelocity: 0,
};

function mapBuiltinGesture(
  categoryName: string | undefined,
  score: number | undefined
): { gesture: MysticGesture; confidence: number } | null {
  if (!categoryName || (score ?? 0) < 0.45) return null;
  const conf = Math.min(0.98, Math.max(0.65, score ?? 0.75));
  switch (categoryName) {
    case "Open_Palm":
      return { gesture: "open_palm", confidence: conf };
    case "Closed_Fist":
      return { gesture: "closed_fist", confidence: conf };
    case "Pointing_Up":
      return { gesture: "index_point", confidence: conf };
    default:
      return null;
  }
}

/**
 * Unified Mystic gesture classifier fusing MediaPipe's trained GestureRecognizer ML output
 * with geometric landmark fallbacks so Open Palm stays ROCK-SOLID on Arcane Mandala.
 */
export class GestureController {
  private primarySmoother = new LandmarkSmoother(0.55);
  private secondarySmoother = new LandmarkSmoother(0.55);
  private motion = new MotionHistory(18);
  private smoothedHandDist: number | null = null;
  private lastDistTimeMs = 0;
  private lastTwoHandGesture: "two_hands_facing" | "two_hands_apart" = "two_hands_facing";
  private emptyStreak = 0;

  reset(): void {
    this.primarySmoother.reset();
    this.secondarySmoother.reset();
    this.motion.reset();
    this.smoothedHandDist = null;
    this.lastDistTimeMs = 0;
    this.lastTwoHandGesture = "two_hands_facing";
    this.emptyStreak = 0;
  }

  classify(
    hands: HandLandmark[][],
    handednesses: HandLabelInfo[][] | undefined,
    nowMs: number,
    mirrored: boolean = false,
    builtinGestures?: HandLabelInfo[][]
  ): HandClassification {
    if (!hands || hands.length === 0 || hands[0].length < 21) {
      this.emptyStreak += 1;
      // Do NOT wipe smoothers & motion history on 1–3 brief dropped frames during fast movement
      if (this.emptyStreak >= 4) {
        this.reset();
      }
      return EMPTY_CLASSIFICATION;
    }
    this.emptyStreak = 0;

    // Sort hands deterministically by wrist x while preserving matching handedness & ML gesture labels
    const paired = hands
      .map((lms, idx) => ({
        lms,
        label: handednesses?.[idx]?.[0]?.categoryName?.toLowerCase(),
        builtin: builtinGestures?.[idx]?.[0],
      }))
      .filter((item) => item.lms.length >= 21)
      .sort((a, b) => a.lms[0].x - b.lms[0].x);

    if (paired.length === 0) {
      this.reset();
      return EMPTY_CLASSIFICATION;
    }

    const h0 = this.primarySmoother.smooth(paired[0].lms);
    const c0 = handCenterOf(h0);
    const palmScale = Math.max(0.04, dist2(h0[0], h0[9]));
    const wristAngle = computeWristAngle(h0);

    this.motion.push(c0.x, c0.y, palmScale, nowMs);

    const h1 =
      paired.length > 1 ? this.secondarySmoother.smooth(paired[1].lms) : null;
    const c1 = h1 ? handCenterOf(h1) : null;

    let handedness: "left" | "right" | "both" | "unknown" = "unknown";
    if (h1) {
      handedness = "both";
    } else if (paired[0].label === "left" || paired[0].label === "right") {
      handedness = paired[0].label;
    }

    const indexTip = { x: h0[8].x, y: h0[8].y, z: h0[8].z };
    const pinchDist = dist2(h0[4], h0[8]) / palmScale;
    const indexExt = isFingerExtended(h0, 8, 6, 0, 1.08);
    const middleExt = isFingerExtended(h0, 12, 10, 0, 1.1);
    const ringExt = isFingerExtended(h0, 16, 14, 0, 1.1);
    const pinkyExt = isFingerExtended(h0, 20, 18, 0, 1.14);
    const extCount =
      (indexExt ? 1 : 0) + (middleExt ? 1 : 0) + (ringExt ? 1 : 0) + (pinkyExt ? 1 : 0);

    // Real pinch requires tight thumb-to-index contact AND NOT all three other fingers wide open
    const pinchActive =
      pinchDist < 0.24 || (pinchDist < 0.34 && !(middleExt && ringExt && pinkyExt));
    const pinchPoint = {
      x: (h0[4].x + h0[8].x) * 0.5,
      y: (h0[4].y + h0[8].y) * 0.5,
      z: (h0[4].z + h0[8].z) * 0.5,
    };

    const rawAimX = h0[8].x - h0[5].x;
    const rawAimY = h0[8].y - h0[5].y;
    const aimLen = Math.hypot(rawAimX, rawAimY) || 1;
    const aimDir = { x: rawAimX / aimLen, y: rawAimY / aimLen };

    const rawHandDist = c1 ? dist2(c0, c1) : 0;
    const depthVel = this.motion.getForwardPushVelocity();
    const rawHorizVel = this.motion.getHorizontalVelocity();
    const horizVel = mirrored ? -rawHorizVel : rawHorizVel;

    let gesture: MysticGesture = "none";
    let confidence = 0;
    let spreadVelocity = 0;

    // 1. Two-hand coordinated gestures with strong hysteresis (Shield <-> Portal)
    if (c1) {
      const prevDist = this.smoothedHandDist ?? rawHandDist;
      const handDist = prevDist * 0.65 + rawHandDist * 0.35;
      const dtSec =
        this.lastDistTimeMs > 0 ? Math.max(0.02, (nowMs - this.lastDistTimeMs) / 1000) : 0.04;
      spreadVelocity = (handDist - prevDist) / dtSec;
      this.smoothedHandDist = handDist;
      this.lastDistTimeMs = nowMs;

      if (handDist > 0.54 || (spreadVelocity > 0.32 && handDist > 0.3)) {
        this.lastTwoHandGesture = "two_hands_apart";
        gesture = "two_hands_apart";
        confidence = 0.89;
      } else if (handDist < 0.42 || this.lastTwoHandGesture === "two_hands_facing") {
        this.lastTwoHandGesture = "two_hands_facing";
        gesture = "two_hands_facing";
        confidence = 0.88;
      } else {
        gesture = this.lastTwoHandGesture;
        confidence = 0.84;
      }
    } else {
      this.smoothedHandDist = null;
      this.lastDistTimeMs = 0;
      this.lastTwoHandGesture = "two_hands_facing";
    }

    // 2. Single-hand classification: MediaPipe ML GestureRecognizer FIRST, geometry fallback second
    if (gesture === "none") {
      const ml = mapBuiltinGesture(paired[0].builtin?.categoryName, paired[0].builtin?.score);

      // Strong deliberate forward shove (palm expands >= 18% rapidly)
      if (depthVel > 1.25 && (extCount >= 3 || extCount === 0)) {
        gesture = "forward_push";
        confidence = Math.min(0.96, 0.78 + (depthVel - 1.25) * 0.12);
      } else if (pinchActive && ml?.gesture !== "open_palm") {
        gesture = "pinch";
        confidence = 0.9;
      } else if (ml !== null) {
        // Trust Google's trained neural GestureRecognizer for Open_Palm / Closed_Fist / Pointing_Up!
        // Only allow a very clear, deliberate full circle to override Open_Palm for lightning
        if (ml.gesture === "open_palm" && this.motion.detectCircularMotion()) {
          gesture = "circular_motion";
          confidence = 0.86;
        } else {
          gesture = ml.gesture;
          confidence = ml.confidence;
        }
      } else if (this.motion.detectCircularMotion()) {
        gesture = "circular_motion";
        confidence = 0.84;
      } else if (extCount === 0) {
        gesture = "closed_fist";
        confidence = 0.91;
      } else if (indexExt && !middleExt && !ringExt) {
        gesture = "index_point";
        confidence = 0.92;
      } else if (extCount >= 3) {
        gesture = "open_palm";
        confidence = 0.9;
      }
    }

    return {
      gesture,
      confidence,
      handedness,
      wristAngle,
      handCenter: c0,
      indexTip,
      palmScale,
      secondaryCenter: c1,
      handDistance: this.smoothedHandDist ?? rawHandDist,
      spreadVelocity,
      aimDir,
      pinchActive,
      pinchPoint,
      depthDelta: depthVel,
      horizontalVelocity: horizVel,
    };
  }
}
