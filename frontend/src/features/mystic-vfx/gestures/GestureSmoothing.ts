import { HandLandmark } from "../types";

export class LandmarkSmoother {
  private alpha: number;
  private prev: { x: number; y: number; z: number }[] = [];

  constructor(alpha: number = 0.52) {
    this.alpha = Math.min(0.95, Math.max(0.05, alpha));
  }

  smooth(landmarks: HandLandmark[]): { x: number; y: number; z: number }[] {
    if (this.prev.length !== landmarks.length) {
      this.prev = landmarks.map((p) => ({ x: p.x, y: p.y, z: p.z }));
      return this.prev;
    }
    const a = this.alpha;
    const inv = 1 - a;
    for (let i = 0; i < landmarks.length; i++) {
      this.prev[i].x = this.prev[i].x * inv + landmarks[i].x * a;
      this.prev[i].y = this.prev[i].y * inv + landmarks[i].y * a;
      this.prev[i].z = this.prev[i].z * inv + landmarks[i].z * a;
    }
    return this.prev;
  }

  reset(): void {
    this.prev = [];
  }
}

interface MotionSample {
  x: number;
  y: number;
  scale: number;
  t: number;
}

export class MotionHistory {
  private samples: MotionSample[] = [];
  private readonly maxSamples: number;

  constructor(maxSamples: number = 18) {
    this.maxSamples = maxSamples;
  }

  /**
   * Track normalized hand position AND 2D palm scale (wrist -> middle MCP).
   * Unlike MediaPipe's wrist-relative `landmarks[0].z` (which is always 0),
   * `palmScale` accurately measures real physical forward/backward hand movement!
   */
  push(x: number, y: number, palmScale: number, nowMs: number): void {
    this.samples.push({ x, y, scale: palmScale, t: nowMs });
    if (this.samples.length > this.maxSamples) {
      this.samples.shift();
    }
  }

  reset(): void {
    this.samples = [];
  }

  /**
   * Positive when the user physically pushes their hand closer to the camera
   * (apparent palm size grows relative to starting palm size per second).
   */
  getForwardPushVelocity(): number {
    if (this.samples.length < 5) return 0;
    const startIdx = Math.max(0, this.samples.length - 6);
    const first = this.samples[startIdx];
    const last = this.samples[this.samples.length - 1];
    const dt = Math.max(0.05, (last.t - first.t) / 1000);
    if (first.scale < 0.04) return 0;
    // Require genuine visible palm expansion (>= 18%) so gentle drifting never triggers a shove
    const ratio = last.scale / first.scale;
    if (ratio < 1.18) return 0;
    return (last.scale - first.scale) / first.scale / dt;
  }

  /**
   * Raw normalized screen-space horizontal velocity (in MediaPipe image coordinates).
   * Callers must negate when camera preview is CSS-mirrored (`scaleX(-1)`).
   */
  getHorizontalVelocity(): number {
    if (this.samples.length < 3) return 0;
    const first = this.samples[Math.max(0, this.samples.length - 4)];
    const last = this.samples[this.samples.length - 1];
    const dt = Math.max(0.03, (last.t - first.t) / 1000);
    return (last.x - first.x) / dt;
  }

  /**
   * Detects a genuine circular hand gesture while rejecting linear swipes and jitter.
   */
  detectCircularMotion(): boolean {
    if (this.samples.length < 12) return false;
    const recent = this.samples.slice(-16);
    let cx = 0;
    let cy = 0;
    for (const s of recent) {
      cx += s.x;
      cy += s.y;
    }
    cx /= recent.length;
    cy /= recent.length;

    let totalAngle = 0;
    let absAngleSum = 0;
    let minR = Infinity;
    let maxR = 0;
    let prevAngle = Math.atan2(recent[0].y - cy, recent[0].x - cx);

    for (let i = 1; i < recent.length; i++) {
      const dx = recent[i].x - cx;
      const dy = recent[i].y - cy;
      const r = Math.hypot(dx, dy);
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
      const ang = Math.atan2(dy, dx);
      let dAng = ang - prevAngle;
      while (dAng > Math.PI) dAng -= Math.PI * 2;
      while (dAng < -Math.PI) dAng += Math.PI * 2;
      totalAngle += dAng;
      absAngleSum += Math.abs(dAng);
      prevAngle = ang;
    }

    // Require an intentional, round, near-full circle so gentle open-palm sway never triggers lightning
    if (minR < 0.032 || maxR > 0.32 || maxR / Math.max(0.001, minR) > 2.4) {
      return false;
    }
    const consistency = absAngleSum > 0.001 ? Math.abs(totalAngle) / absAngleSum : 0;
    return Math.abs(totalAngle) > Math.PI * 1.65 && consistency >= 0.8;
  }
}
