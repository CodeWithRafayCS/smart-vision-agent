/**
 * Geometric calculators and smoothing filters for browser AR filter overlays.
 */

import { Point2D } from "./gestureRules";

export const ANCHOR_NOSE_TIP = 1;
export const ANCHOR_FOREHEAD_TOP = 10;
export const ANCHOR_CHIN = 152;
export const ANCHOR_PHILTRUM = 164;
export const ANCHOR_LEFT_EYE = 33;
export const ANCHOR_RIGHT_EYE = 263;
export const ANCHOR_MOUTH_LEFT = 61;
export const ANCHOR_MOUTH_RIGHT = 291;

export class ClientEMAFilter {
  private value: number | null = null;

  constructor(private alpha: number = 0.45) {}

  public reset(): void {
    this.value = null;
  }

  public update(val: number): number {
    if (this.value === null) {
      this.value = val;
    } else {
      this.value = this.alpha * val + (1.0 - this.alpha) * this.value;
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
    return {
      cx: this.cxFilter.update(cx),
      cy: this.cyFilter.update(cy),
      w: this.wFilter.update(w),
      angle: this.angleFilter.update(angle),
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
  scaleMultiplier: number = 2.15
): { cx: number; cy: number; width: number; angleDeg: number } {
  const { pLeft, pRight, eyeDist, angleDeg } = computeEyeMetrics(landmarks, canvasW, canvasH);
  const cx = (pLeft[0] + pRight[0]) / 2;
  const cy = (pLeft[1] + pRight[1]) / 2;
  return { cx, cy, width: eyeDist * scaleMultiplier, angleDeg };
}

export function computeHatPlacement(
  landmarks: Point2D[],
  canvasW: number,
  canvasH: number,
  scaleMultiplier: number = 2.6
): { cx: number; cy: number; width: number; angleDeg: number } {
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
  const offset = faceH * 0.40;

  const cx = pForehead[0] + offset * Math.cos(rad);
  const cy = pForehead[1] + offset * Math.sin(rad);

  return { cx, cy, width: eyeDist * scaleMultiplier, angleDeg };
}

export function computeMustachePlacement(
  landmarks: Point2D[],
  canvasW: number,
  canvasH: number,
  scaleMultiplier: number = 1.3
): { cx: number; cy: number; width: number; angleDeg: number } {
  const { eyeDist, angleDeg } = computeEyeMetrics(landmarks, canvasW, canvasH);
  const cx = landmarks[ANCHOR_PHILTRUM].x * canvasW;
  const cy = landmarks[ANCHOR_PHILTRUM].y * canvasH;

  const pMLeft = [landmarks[ANCHOR_MOUTH_LEFT].x * canvasW, landmarks[ANCHOR_MOUTH_LEFT].y * canvasH];
  const pMRight = [landmarks[ANCHOR_MOUTH_RIGHT].x * canvasW, landmarks[ANCHOR_MOUTH_RIGHT].y * canvasH];
  const mouthW = Math.hypot(pMRight[0] - pMLeft[0], pMRight[1] - pMLeft[1]);

  const width = Math.max(mouthW * scaleMultiplier, eyeDist * 0.9);
  return { cx, cy, width, angleDeg };
}
