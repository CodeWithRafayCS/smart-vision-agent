/**
 * Geometric calculators and smoothing filters for browser AR filter overlays.
 *
 * Shared MediaPipe face landmark indices & overlay scale defaults are imported from
 * shared/config/vision_constants.json (shared with backend/app/vision/ar_filters/geometry.py).
 * Intentional platform difference: browser TS uses lightweight fixed-alpha EMA tuned
 * for 60Hz Canvas2D overlays, whereas Python backend uses One-Euro velocity-adaptive
 * smoothing and 3D Euler angle helpers for desktop OpenCV prototypes.
 */

import { Point2D } from "./gestureRules";
import visionConstants from "../../../shared/config/vision_constants.json";

const FA = visionConstants.face_anchors;
const AD = visionConstants.ar_defaults;

export const ANCHOR_NOSE_TIP = FA.ANCHOR_NOSE_TIP;
export const ANCHOR_FOREHEAD_TOP = FA.ANCHOR_FOREHEAD_TOP;
export const ANCHOR_CHIN = FA.ANCHOR_CHIN;
export const ANCHOR_PHILTRUM = FA.ANCHOR_PHILTRUM;
export const ANCHOR_LEFT_EYE = FA.ANCHOR_LEFT_EYE_OUTER;
export const ANCHOR_RIGHT_EYE = FA.ANCHOR_RIGHT_EYE_OUTER;
export const ANCHOR_MOUTH_LEFT = FA.ANCHOR_MOUTH_LEFT;
export const ANCHOR_MOUTH_RIGHT = FA.ANCHOR_MOUTH_RIGHT;

/**
 * Normalizes a signed angle delta into [-180, 180] degrees for shortest-arc smoothing.
 */
export function shortestAngleDeltaDeg(fromDeg: number, toDeg: number): number {
  let delta = ((toDeg - fromDeg + 180) % 360) - 180;
  if (delta < -180) delta += 360;
  return delta;
}

/**
 * Computes a speed-adaptive EMA alpha: calmer at small jitter deltas, snappier on fast motion.
 */
export function computeAdaptiveAlpha(
  deltaMagnitude: number,
  minAlpha: number,
  maxAlpha: number,
  refDelta: number
): number {
  if (!Number.isFinite(deltaMagnitude) || refDelta <= 0) return minAlpha;
  const t = Math.max(0, Math.min(1, deltaMagnitude / refDelta));
  return minAlpha + (maxAlpha - minAlpha) * t;
}

export class ClientEMAFilter {
  private value: number | null = null;

  constructor(private alpha: number = 0.45) {}

  public reset(): void {
    this.value = null;
  }

  public update(val: number): number {
    if (!Number.isFinite(val)) return this.value ?? 0;
    if (this.value === null) {
      this.value = val;
    } else {
      this.value = this.alpha * val + (1.0 - this.alpha) * this.value;
    }
    return this.value;
  }

  public updateAdaptive(val: number, minAlpha: number, maxAlpha: number, refDelta: number): number {
    if (!Number.isFinite(val)) return this.value ?? 0;
    if (this.value === null) {
      this.value = val;
    } else {
      const alpha = computeAdaptiveAlpha(Math.abs(val - this.value), minAlpha, maxAlpha, refDelta);
      this.value = alpha * val + (1.0 - alpha) * this.value;
    }
    return this.value;
  }

  public updateAngleAdaptive(
    angleDeg: number,
    minAlpha: number,
    maxAlpha: number,
    refDeltaDeg: number
  ): number {
    if (!Number.isFinite(angleDeg)) return this.value ?? 0;
    if (this.value === null) {
      this.value = angleDeg;
    } else {
      const delta = shortestAngleDeltaDeg(this.value, angleDeg);
      const alpha = computeAdaptiveAlpha(Math.abs(delta), minAlpha, maxAlpha, refDeltaDeg);
      this.value = this.value + alpha * delta;
    }
    return this.value;
  }
}

export class ClientOverlaySmoother {
  private cxFilter = new ClientEMAFilter(0.45);
  private cyFilter = new ClientEMAFilter(0.45);
  private wFilter = new ClientEMAFilter(0.40);
  private angleFilter = new ClientEMAFilter(0.40);

  public reset(): void {
    this.cxFilter.reset();
    this.cyFilter.reset();
    this.wFilter.reset();
    this.angleFilter.reset();
  }

  public smooth(
    cx: number,
    cy: number,
    w: number,
    angle: number
  ): { cx: number; cy: number; w: number; angle: number } {
    // Adaptive response keeps micro-jitter steady at rest while staying crisp on quick turns
    const refPx = Math.max(12, w * 0.14);
    const refScale = Math.max(8, w * 0.10);
    return {
      cx: this.cxFilter.updateAdaptive(cx, 0.28, 0.78, refPx),
      cy: this.cyFilter.updateAdaptive(cy, 0.28, 0.78, refPx),
      w: this.wFilter.updateAdaptive(w, 0.25, 0.68, refScale),
      angle: this.angleFilter.updateAngleAdaptive(angle, 0.26, 0.75, 18),
    };
  }
}

export function computeEyeMetrics(
  landmarks: Point2D[],
  canvasW: number,
  canvasH: number
): { pLeft: [number, number]; pRight: [number, number]; eyeDist: number; angleDeg: number } {
  const pLeft: [number, number] = [
    landmarks[ANCHOR_LEFT_EYE].x * canvasW,
    landmarks[ANCHOR_LEFT_EYE].y * canvasH,
  ];
  const pRight: [number, number] = [
    landmarks[ANCHOR_RIGHT_EYE].x * canvasW,
    landmarks[ANCHOR_RIGHT_EYE].y * canvasH,
  ];

  const dx = pRight[0] - pLeft[0];
  const dy = pRight[1] - pLeft[1];
  const eyeDist = Math.hypot(dx, dy);
  const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI;

  return { pLeft, pRight, eyeDist, angleDeg };
}

export function computeGlassesPlacement(
  landmarks: Point2D[],
  canvasW: number,
  canvasH: number,
  scaleMultiplier: number = AD.glasses_scale
): { cx: number; cy: number; width: number; angleDeg: number } {
  if (!landmarks || landmarks.length <= Math.max(ANCHOR_LEFT_EYE, ANCHOR_RIGHT_EYE) || canvasW <= 0 || canvasH <= 0) {
    return { cx: 0, cy: 0, width: 0, angleDeg: 0 };
  }
  const { pLeft, pRight, eyeDist, angleDeg } = computeEyeMetrics(landmarks, canvasW, canvasH);
  const cx = (pLeft[0] + pRight[0]) / 2;
  const cy = (pLeft[1] + pRight[1]) / 2;
  return { cx, cy, width: eyeDist * scaleMultiplier, angleDeg };
}

export function computeHatPlacement(
  landmarks: Point2D[],
  canvasW: number,
  canvasH: number,
  scaleMultiplier: number = AD.hat_scale
): { cx: number; cy: number; width: number; angleDeg: number } {
  if (
    !landmarks ||
    landmarks.length <= Math.max(ANCHOR_CHIN, ANCHOR_FOREHEAD_TOP, ANCHOR_LEFT_EYE, ANCHOR_RIGHT_EYE) ||
    canvasW <= 0 ||
    canvasH <= 0
  ) {
    return { cx: 0, cy: 0, width: 0, angleDeg: 0 };
  }
  const { eyeDist, angleDeg } = computeEyeMetrics(landmarks, canvasW, canvasH);
  const pForehead = [
    landmarks[ANCHOR_FOREHEAD_TOP].x * canvasW,
    landmarks[ANCHOR_FOREHEAD_TOP].y * canvasH,
  ];
  const pChin = [
    landmarks[ANCHOR_CHIN].x * canvasW,
    landmarks[ANCHOR_CHIN].y * canvasH,
  ];

  const faceH = Math.hypot(pChin[0] - pForehead[0], pChin[1] - pForehead[1]);
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  const offset = faceH * AD.hat_forehead_offset_ratio;

  const cx = pForehead[0] + offset * Math.cos(rad);
  const cy = pForehead[1] + offset * Math.sin(rad);

  return { cx, cy, width: eyeDist * scaleMultiplier, angleDeg };
}

export function computeMustachePlacement(
  landmarks: Point2D[],
  canvasW: number,
  canvasH: number,
  scaleMultiplier: number = AD.mustache_scale
): { cx: number; cy: number; width: number; angleDeg: number } {
  if (
    !landmarks ||
    landmarks.length <= Math.max(ANCHOR_PHILTRUM, ANCHOR_MOUTH_LEFT, ANCHOR_MOUTH_RIGHT, ANCHOR_RIGHT_EYE) ||
    canvasW <= 0 ||
    canvasH <= 0
  ) {
    return { cx: 0, cy: 0, width: 0, angleDeg: 0 };
  }
  const { eyeDist, angleDeg } = computeEyeMetrics(landmarks, canvasW, canvasH);
  const cx = landmarks[ANCHOR_PHILTRUM].x * canvasW;
  const cy = landmarks[ANCHOR_PHILTRUM].y * canvasH;

  const pMLeft = [landmarks[ANCHOR_MOUTH_LEFT].x * canvasW, landmarks[ANCHOR_MOUTH_LEFT].y * canvasH];
  const pMRight = [landmarks[ANCHOR_MOUTH_RIGHT].x * canvasW, landmarks[ANCHOR_MOUTH_RIGHT].y * canvasH];
  const mouthW = Math.hypot(pMRight[0] - pMLeft[0], pMRight[1] - pMLeft[1]);

  const width = Math.max(mouthW * scaleMultiplier, eyeDist * 0.9);
  return { cx, cy, width, angleDeg };
}
