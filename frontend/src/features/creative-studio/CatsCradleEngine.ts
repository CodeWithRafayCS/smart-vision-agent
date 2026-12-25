import { visionManager } from "../../vision/mediaPipeLoader";
import { CatsCradleSnapshot } from "./types";

const TIPS = [4, 8, 12, 16, 20];
const BONES = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [0, 17, 18, 19, 20],
  [5, 9, 13, 17],
];
const NEON: ReadonlyArray<[number, number, number]> = [
  [0, 255, 255],
  [255, 0, 220],
  [255, 240, 0],
];
export const CATS_CRADLE_LINKS: ReadonlyArray<[number, number]> = [
  [0, 0],
  [1, 1],
  [2, 2],
  [3, 3],
  [4, 4],
  [0, 1],
  [1, 0],
  [1, 2],
  [2, 1],
  [2, 3],
  [3, 2],
  [3, 4],
  [4, 3],
];

interface Pt2 {
  x: number;
  y: number;
}

function colourAt(t: number): string {
  const norm = ((t % 3) + 3) % 3;
  const i = Math.floor(norm);
  const f = norm - i;
  const a = NEON[i];
  const b = NEON[(i + 1) % 3];
  return `rgb(${a.map((v, n) => Math.round(v + (b[n] - v) * f)).join(",")})`;
}

/**
 * Neon Cat's Cradle Engine (ported from cats-cradle.html).
 * Hold up both hands to stretch 13 glowing cyan/magenta/yellow spring-damped neon strings.
 */
export class CatsCradleEngine {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private video: HTMLVideoElement;
  private inferCanvas = document.createElement("canvas");
  private dotSprites: HTMLCanvasElement[];

  private W = 1280;
  private H = 720;
  private mirrored = true;
  private running = false;
  private raf = 0;
  private last = performance.now();
  private lastVideoTime = -1;
  private lastInferMs = 0;

  private targets: Pt2[][] = [];
  private shown: Pt2[][] = [];
  private springs = CATS_CRADLE_LINKS.map(() => ({ x: 0, y: 0, vx: 0, vy: 0, live: false }));
  private lastEmitMs = 0;
  private onChange?: (snap: CatsCradleSnapshot) => void;

  constructor(
    container: HTMLElement,
    video: HTMLVideoElement,
    mirrored: boolean,
    onChange?: (snap: CatsCradleSnapshot) => void
  ) {
    this.video = video;
    this.mirrored = mirrored;
    this.onChange = onChange;

    this.dotSprites = NEON.map((c) => {
      const g = document.createElement("canvas");
      g.width = 32;
      g.height = 32;
      const x = g.getContext("2d");
      if (x) {
        const r = x.createRadialGradient(16, 16, 0, 16, 16, 16);
        r.addColorStop(0, "#fff");
        r.addColorStop(0.2, `rgb(${c.join(",")})`);
        r.addColorStop(1, `rgba(${c.join(",")},0)`);
        x.fillStyle = r;
        x.fillRect(0, 0, 32, 32);
      }
      return g;
    });

    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;";
    const ctx = this.canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable for Cat's Cradle");
    this.ctx = ctx;

    container.appendChild(this.canvas);
    this.resize();
    this.emit(true);
  }

  public setMirrored(m: boolean): void {
    this.mirrored = m;
  }

  public resize(): void {
    const parent = this.canvas.parentElement;
    this.W = Math.max(1, parent?.clientWidth || window.innerWidth);
    this.H = Math.max(1, parent?.clientHeight || window.innerHeight);
    if (this.canvas.width !== this.W || this.canvas.height !== this.H) {
      this.canvas.width = this.W;
      this.canvas.height = this.H;
    }
  }

  public start(): void {
    if (this.running) return;
    this.running = true;
    this.last = performance.now();
    const loop = (now: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);
      this.render(now);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private render(now: number): void {
    this.resize();
    const deltaMs = Math.min(100, Math.max(1, now - this.last));
    this.last = now;

    const vw = this.video.videoWidth || 1280;
    const vh = this.video.videoHeight || 720;
    const s = Math.max(this.W / vw, this.H / vh);
    const w = vw * s;
    const h = vh * s;
    const ox = (this.W - w) / 2;
    const oy = (this.H - h) / 2;

    if (this.video.readyState >= 2 && this.video.currentTime !== this.lastVideoTime && now - this.lastInferMs >= 28) {
      this.lastVideoTime = this.video.currentTime;
      this.lastInferMs = now;
      void visionManager.getGestureRecognizer().then((rec) => {
        if (!rec || !this.running) return;
        let src: HTMLVideoElement | HTMLCanvasElement = this.video;
        if (vw > 640) {
          const iw = 640;
          const ih = Math.max(180, Math.round((vh / vw) * 640));
          if (this.inferCanvas.width !== iw || this.inferCanvas.height !== ih) {
            this.inferCanvas.width = iw;
            this.inferCanvas.height = ih;
          }
          this.inferCanvas.getContext("2d")?.drawImage(this.video, 0, 0, iw, ih);
          src = this.inferCanvas;
        }
        try {
          const res = rec.recognizeForVideo(src, visionManager.nextGestureTimestamp(now));
          this.targets = (res.landmarks || [])
            .map((hand) =>
              hand.map((p) => ({
                x: this.mirrored ? 1 - p.x : p.x,
                y: p.y,
              }))
            )
            .sort((a, b) => a[0].x - b[0].x);
        } catch {
          // Ignore skipped frame
        }
      });
    }

    const ctx = this.ctx;
    ctx.globalCompositeOperation = "source-over";
    ctx.shadowBlur = 0;
    ctx.clearRect(0, 0, this.W, this.H);
    // Dim feed cleanly so neon cradle pops over webcam
    ctx.fillStyle = "rgba(5, 3, 15, 0.58)";
    ctx.fillRect(0, 0, this.W, this.H);

    const k = 1 - Math.pow(0.001, deltaMs / 150);
    this.shown = this.targets.map((hand, i) =>
      hand.map((p, j) => {
        const x = ox + p.x * w;
        const y = oy + p.y * h;
        const old = this.shown.length === this.targets.length ? this.shown[i][j] : null;
        return old ? { x: old.x + (x - old.x) * k, y: old.y + (y - old.y) * k } : { x, y };
      })
    );

    ctx.globalCompositeOperation = "lighter";
    if (this.shown.length === 2) {
      this.drawStrings(ctx, deltaMs, now);
    } else {
      this.springs.forEach((sp) => {
        sp.live = false;
      });
    }
    this.shown.forEach((hand) => this.drawHand(ctx, hand));
    ctx.globalCompositeOperation = "source-over";

    if (now - this.lastEmitMs > 180) this.emit(false, now);
  }

  private drawStrings(ctx: CanvasRenderingContext2D, deltaMs: number, now: number): void {
    const [L, R] = this.shown;
    const palm = (h: Pt2[]) => Math.hypot(h[9].x - h[0].x, h[9].y - h[0].y);
    const unit = Math.max((palm(L) + palm(R)) / 2, 20);
    const step = Math.min(deltaMs / 16.7, 2);
    ctx.lineCap = "round";

    CATS_CRADLE_LINKS.forEach(([a, b], i) => {
      const p = L[TIPS[a]];
      const q = R[TIPS[b]];
      const len = Math.hypot(q.x - p.x, q.y - p.y);
      const stretch = Math.max(0, Math.min(1, (len / unit - 1) / 4));

      const tx = (p.x + q.x) / 2;
      const ty = (p.y + q.y) / 2 + (1 - stretch) * unit * 0.8;
      const sp = this.springs[i];
      if (!sp.live) Object.assign(sp, { x: tx, y: ty, vx: 0, vy: 0, live: true });
      const damp = Math.pow(0.84, step);
      sp.vx = (sp.vx + (tx - sp.x) * (0.08 + stretch * 0.12) * step) * damp;
      sp.vy = (sp.vy + (ty - sp.y) * (0.08 + stretch * 0.12) * step) * damp;
      sp.x += sp.vx * step;
      sp.y += sp.vy * step;

      const hue = stretch * 2 + i * 0.12 + now * 0.0002;
      const grad = ctx.createLinearGradient(p.x, p.y, q.x, q.y);
      grad.addColorStop(0, colourAt(hue));
      grad.addColorStop(0.5, colourAt(hue + 0.7));
      grad.addColorStop(1, colourAt(hue + 1.4));

      ctx.strokeStyle = grad;
      ctx.lineWidth = 5 + (1.2 - 5) * stretch;
      ctx.shadowColor = colourAt(hue + 0.7);
      ctx.shadowBlur = 10 + stretch * 12;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.quadraticCurveTo(sp.x, sp.y, q.x, q.y);
      ctx.stroke();
    });
    ctx.shadowBlur = 0;
  }

  private drawHand(ctx: CanvasRenderingContext2D, hand: Pt2[]): void {
    ctx.strokeStyle = "rgba(120,220,255,.25)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    BONES.forEach((chain) =>
      chain.forEach((j, n) => {
        if (n === 0) ctx.moveTo(hand[j].x, hand[j].y);
        else ctx.lineTo(hand[j].x, hand[j].y);
      })
    );
    ctx.stroke();

    hand.forEach((p, j) => {
      const tip = TIPS.includes(j);
      const d = tip ? 30 : 18;
      ctx.drawImage(this.dotSprites[tip ? 1 : 0], p.x - d / 2, p.y - d / 2, d, d);
    });
  }

  private emit(force = false, now = performance.now()): void {
    if (!force && now - this.lastEmitMs < 150) return;
    this.lastEmitMs = now;
    const n = this.shown.length;
    this.onChange?.({
      status:
        n === 2
          ? "Neon Cat's Cradle active — move and stretch your hands!"
          : n === 1
          ? "Now show your other hand to string the cradle."
          : "Hold up both hands to string the neon cradle.",
      handsCount: n,
      stringsActive: n === 2,
    });
  }

  public dispose(): void {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.canvas.remove();
  }
}
