// Finger Air Drawing engine adapted from malakmohamed172/ai-vision-control-center.
// Uses MediaPipe 21-point hand landmarks:
// - Index finger up alone  -> draw glowing neon stroke
// - Open palm              -> lift pen / pause drawing
// - Thumbs up (edge-trig)  -> cycle brush color

export interface BrushColor {
  name: string;
  hex: string;
}

export const AIR_BRUSH_PALETTE: BrushColor[] = [
  { name: "Neon Cyan", hex: "#00ffff" },
  { name: "Neon Pink", hex: "#ff00c8" },
  { name: "Violet", hex: "#a78bfa" },
  { name: "Gold", hex: "#f5a623" },
  { name: "Lime", hex: "#4ade80" },
];

export interface AirStroke {
  color: string;
  width: number;
  points: Array<{ x: number; y: number }>;
}

interface Pt {
  x: number;
  y: number;
}

export class AirDrawEngine {
  public strokes: AirStroke[] = [];
  private activeStroke: AirStroke | null = null;
  private lastThumbsUpTime = 0;
  private smoothTip: Pt | null = null;
  public brushWidth = 5;

  public endStroke(): void {
    this.activeStroke = null;
    this.smoothTip = null;
  }

  public clear(): void {
    this.strokes = [];
    this.activeStroke = null;
    this.smoothTip = null;
  }

  public undo(): boolean {
    this.activeStroke = null;
    this.smoothTip = null;
    if (this.strokes.length === 0) return false;
    this.strokes.pop();
    return true;
  }

  public stepHand(
    landmarks: Pt[] | null | undefined,
    colorHex: string
  ): { drawing: boolean; colorGesture: boolean } {
    if (!landmarks || landmarks.length < 21) {
      this.endStroke();
      return { drawing: false, colorGesture: false };
    }

    const indexUp = landmarks[8].y < landmarks[6].y - 0.02;
    const middleUp = landmarks[12].y < landmarks[10].y - 0.02;
    const ringUp = landmarks[16].y < landmarks[14].y - 0.02;
    const pinkyUp = landmarks[20].y < landmarks[18].y - 0.02;
    const thumbUp =
      landmarks[4].y < landmarks[3].y - 0.02 &&
      !indexUp &&
      !middleUp &&
      !ringUp &&
      !pinkyUp;

    const now = performance.now();
    if (thumbUp && now - this.lastThumbsUpTime > 900) {
      this.lastThumbsUpTime = now;
      this.endStroke();
      return { drawing: false, colorGesture: true };
    }

    // Index finger raised alone -> draw with light EMA smoothing for silky strokes!
    if (indexUp && !middleUp && !ringUp && !pinkyUp) {
      const raw = landmarks[8];
      const tip: Pt = this.smoothTip
        ? {
            x: this.smoothTip.x + (raw.x - this.smoothTip.x) * 0.55,
            y: this.smoothTip.y + (raw.y - this.smoothTip.y) * 0.55,
          }
        : { x: raw.x, y: raw.y };
      this.smoothTip = tip;

      if (!this.activeStroke) {
        this.activeStroke = {
          color: colorHex,
          width: this.brushWidth,
          points: [{ x: tip.x, y: tip.y }],
        };
        this.strokes.push(this.activeStroke);
      } else {
        const last = this.activeStroke.points[this.activeStroke.points.length - 1];
        if (!last || Math.hypot(tip.x - last.x, tip.y - last.y) > 0.003) {
          this.activeStroke.points.push({ x: tip.x, y: tip.y });
        }
      }
      return { drawing: true, colorGesture: false };
    }

    // Open palm or other gesture -> lift pen cleanly
    this.endStroke();
    return { drawing: false, colorGesture: false };
  }

  public render(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    cursor?: Pt | null,
    cursorColor: string = "#00ffff"
  ): void {
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Zero-blur double-pass neon glow: 10x faster than ctx.shadowBlur on Intel integrated GPUs!
    for (const stroke of this.strokes) {
      if (stroke.points.length < 2) continue;
      ctx.beginPath();
      stroke.points.forEach((pt, idx) => {
        if (idx === 0) ctx.moveTo(pt.x * width, pt.y * height);
        else ctx.lineTo(pt.x * width, pt.y * height);
      });

      // Outer translucent glow pass (replaces expensive CPU Gaussian blur)
      ctx.globalAlpha = 0.28;
      ctx.strokeStyle = stroke.color;
      ctx.lineWidth = stroke.width * 2.6;
      ctx.stroke();

      // Crisp inner core pass
      ctx.globalAlpha = 0.96;
      ctx.lineWidth = stroke.width;
      ctx.stroke();
    }

    if (cursor) {
      const cx = cursor.x * width;
      const cy = cursor.y * height;
      ctx.globalAlpha = 0.3;
      ctx.fillStyle = cursorColor;
      ctx.beginPath();
      ctx.arc(cx, cy, 13, 0, Math.PI * 2);
      ctx.fill();

      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    ctx.restore();
  }
}

export function captureCompositeScreenshot(
  video: HTMLVideoElement,
  overlays: Array<HTMLCanvasElement | null | undefined>,
  mirror: boolean
): string | null {
  const w = video.videoWidth || 1280;
  const h = video.videoHeight || 720;
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const ctx = out.getContext("2d");
  if (!ctx) return null;

  ctx.save();
  if (mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0, w, h);
  for (const ov of overlays) {
    if (ov && ov.width > 0 && ov.height > 0) {
      ctx.drawImage(ov, 0, 0, w, h);
    }
  }
  ctx.restore();

  const filename = `jarvis-capture-${Date.now()}.png`;
  const url = out.toDataURL("image/png");
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  return filename;
}
