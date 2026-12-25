// Real-time MotionSense neon skeleton renderer & wave/hand-raised gesture tracker.
// Ported from lizey19/motionsense (MIT) onto MediaPipe Tasks 1.1.1 (PoseLandmarker + GestureRecognizer).

export interface NormalizedPoint {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
}

const NEON_CYAN = "#00ffff";
const NEON_PINK = "#ff00c8";

// Standard MediaPipe 33-point body pose connections
export const POSE_CONNECTIONS: Array<[number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [27, 29],
  [29, 31],
  [27, 31],
  [24, 26],
  [26, 28],
  [28, 30],
  [30, 32],
  [28, 32],
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 7],
  [0, 4],
  [4, 5],
  [5, 6],
  [6, 8],
  [9, 10],
];

// Standard MediaPipe 21-point hand connections
export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export function calculateJointAngle(
  a: NormalizedPoint,
  b: NormalizedPoint,
  c: NormalizedPoint
): number {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const magBa = Math.hypot(bax, bay);
  const magBc = Math.hypot(bcx, bcy);
  if (magBa === 0 || magBc === 0) return 0;
  const cos = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (magBa * magBc)));
  return (Math.acos(cos) * 180) / Math.PI;
}

export class ClientMotionGestureTracker {
  private rightWristX: number[] = [];
  private leftWristX: number[] = [];
  private readonly historyLen: number;
  private readonly minDelta: number;

  constructor(historyLen: number = 15, minDelta: number = 0.008) {
    this.historyLen = historyLen;
    this.minDelta = minDelta;
  }

  public reset(): void {
    this.rightWristX = [];
    this.leftWristX = [];
  }

  private isWaving(history: number[]): boolean {
    if (history.length < this.historyLen) return false;
    let flips = 0;
    for (let i = 2; i < history.length; i++) {
      const prev = history[i - 1] - history[i - 2];
      const curr = history[i] - history[i - 1];
      if (prev * curr < 0 && Math.abs(curr) > this.minDelta) {
        flips += 1;
      }
    }
    return flips >= 2;
  }

  public detect(pose: NormalizedPoint[] | null): string | null {
    if (!pose || pose.length < 17) return null;
    const ls = pose[11];
    const rs = pose[12];
    const lw = pose[15];
    const rw = pose[16];

    this.rightWristX.push(rw.x);
    if (this.rightWristX.length > this.historyLen) this.rightWristX.shift();
    this.leftWristX.push(lw.x);
    if (this.leftWristX.length > this.historyLen) this.leftWristX.shift();

    const rightRaised = (rs.y - rw.y) > 0.02 && (rw.visibility ?? 1) >= 0.35;
    const leftRaised = (ls.y - lw.y) > 0.02 && (lw.visibility ?? 1) >= 0.35;

    if ((rightRaised && this.isWaving(this.rightWristX)) || (leftRaised && this.isWaving(this.leftWristX))) {
      return "Wave Detected";
    }
    if (rightRaised || leftRaised) {
      return "Hand Raised";
    }
    return null;
  }
}

export function drawNeonMotionSkeleton(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  pose: NormalizedPoint[] | null,
  hands: NormalizedPoint[][]
): void {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Zero-blur multi-pass neon glow (10x faster than shadowBlur on Intel integrated GPUs!)
  // --- Body skeleton (neon cyan glowing bones + neon pink glowing joints) ---
  if (pose && pose.length > 0) {
    ctx.beginPath();
    for (const [a, b] of POSE_CONNECTIONS) {
      if (a >= pose.length || b >= pose.length) continue;
      const p1 = pose[a];
      const p2 = pose[b];
      if ((p1.visibility ?? 1) < 0.15 || (p2.visibility ?? 1) < 0.15) continue;
      ctx.moveTo(p1.x * width, p1.y * height);
      ctx.lineTo(p2.x * width, p2.y * height);
    }

    // Wide soft outer glow
    ctx.globalAlpha = 0.24;
    ctx.strokeStyle = NEON_CYAN;
    ctx.lineWidth = 10;
    ctx.stroke();

    // Mid neon cyan glow
    ctx.globalAlpha = 0.65;
    ctx.lineWidth = 4.5;
    ctx.stroke();

    // Crisp bright white-cyan core
    ctx.globalAlpha = 1;
    ctx.strokeStyle = "#e0ffff";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Glowing pink joints (outer halo + crisp core)
    for (const p of pose) {
      if ((p.visibility ?? 1) < 0.15) continue;
      const px = p.x * width;
      const py = p.y * height;
      ctx.globalAlpha = 0.3;
      ctx.fillStyle = NEON_PINK;
      ctx.beginPath();
      ctx.arc(px, py, 10, 0, Math.PI * 2);
      ctx.fill();

      ctx.globalAlpha = 0.98;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // --- Hand & finger skeletons (21 landmarks per hand) ---
  if (hands.length > 0) {
    for (const hand of hands) {
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        if (a >= hand.length || b >= hand.length) continue;
        ctx.moveTo(hand[a].x * width, hand[a].y * height);
        ctx.lineTo(hand[b].x * width, hand[b].y * height);
      }

      ctx.globalAlpha = 0.28;
      ctx.strokeStyle = NEON_CYAN;
      ctx.lineWidth = 7;
      ctx.stroke();

      ctx.globalAlpha = 0.95;
      ctx.strokeStyle = "#b8ffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      for (const p of hand) {
        const px = p.x * width;
        const py = p.y * height;
        ctx.globalAlpha = 0.3;
        ctx.fillStyle = NEON_PINK;
        ctx.beginPath();
        ctx.arc(px, py, 6.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  ctx.restore();
}
