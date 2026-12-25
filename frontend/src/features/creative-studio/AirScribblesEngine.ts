import { visionManager } from "../../vision/mediaPipeLoader";
import { AirScribbleSound, AirScribblesSnapshot } from "./types";

const SCALE = [0, 2, 4, 7, 9]; // C major pentatonic
const STEPS = 16;
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const ROWS = SCALE.length * 3; // 15 rows across 3 octaves from C3
const SOUNDS_BASE = "https://raw.githubusercontent.com/gleitz/midi-js-soundfonts/gh-pages/FluidR3_GM/";

interface NormPt {
  x: number;
  y: number;
}

interface Landmark3 {
  x: number;
  y: number;
  z?: number;
}

interface SteadyState {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

interface HandTrack {
  pts: Array<{ x: number; y: number }>;
  draw: boolean;
  count: number;
  at: SteadyState;
  stroke: NormPt[] | null;
  seen: number;
}

export function scribbleSemi(row: number): number {
  return SCALE[row % SCALE.length] + 12 * Math.floor(row / SCALE.length);
}

export function scribbleFreq(row: number): number {
  return 130.81 * 2 ** (scribbleSemi(row) / 12);
}

export function scribbleNoteName(row: number): string {
  const s = scribbleSemi(row);
  return NAMES[s % 12] + (3 + Math.floor(s / 12));
}

function steadyFilter(prev: SteadyState | undefined, raw: { x: number; y: number }, dt: number): SteadyState {
  if (!prev) return { x: raw.x, y: raw.y, vx: 0, vy: 0 };
  const mix = (cut: number) => 1 / (1 + 1 / (2 * Math.PI * cut * dt));
  const a = mix(1);
  const vx = prev.vx + a * ((raw.x - prev.x) / dt - prev.vx);
  const vy = prev.vy + a * ((raw.y - prev.y) / dt - prev.vy);
  const k = mix(1.2 + 0.012 * Math.hypot(vx, vy));
  return { x: prev.x + k * (raw.x - prev.x), y: prev.y + k * (raw.y - prev.y), vx, vy };
}

function fingerStraightness(pts: Landmark3[], base: number): number {
  const d = (a: number, b: number) =>
    Math.hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y, (pts[a].z || 0) - (pts[b].z || 0));
  return d(base, base + 3) / (d(base, base + 1) + d(base + 1, base + 2) + d(base + 2, base + 3) || 1);
}

function strokeHits(s: NormPt[], x0: number, x1: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < Math.max(1, s.length - 1); i++) {
    const a = s[i];
    const b = s[i + 1] || a;
    const lo = Math.max(x0, Math.min(a.x, b.x));
    const hi = Math.min(x1, Math.max(a.x, b.x));
    if (lo > hi) continue;
    const t = a.x === b.x ? 0.5 : ((lo + hi) / 2 - a.x) / (b.x - a.x);
    out.push(a.y + (b.y - a.y) * t);
  }
  return out;
}

/**
 * Air Scribbles Musical Loop Sequencer (ported from airstrings2.html).
 * Point only your index finger (or drag mouse/touch) to paint melodies onto a 16-step C major pentatonic loop.
 */
export class AirScribblesEngine {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private video: HTMLVideoElement;
  private inferCanvas = document.createElement("canvas");

  private W = 1280;
  private H = 720;
  private dpr = 1;
  private mirrored = true;
  private running = false;
  private raf = 0;
  private last = performance.now();
  private lastVideoTime = -1;
  private lastInferMs = 0;

  private audio: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private samples: Partial<Record<AirScribbleSound, Record<string, AudioBuffer>>> = {};

  private strokes: NormPt[][] = [];
  private pointers = new Map<number, NormPt[]>();
  private found: Landmark3[][] = [];
  private shapes: Landmark3[][] = [];
  private foundAt = 0;
  private hands: HandTrack[] = [];

  private head = 0;
  private playing = true;
  private step = -1;
  private flash: number[] = [];
  private loopSeconds = 4;
  private sound: AirScribbleSound = "acoustic_grand_piano";
  private lastEmitMs = 0;
  private onChange?: (snap: AirScribblesSnapshot) => void;

  constructor(
    container: HTMLElement,
    video: HTMLVideoElement,
    mirrored: boolean,
    onChange?: (snap: AirScribblesSnapshot) => void
  ) {
    this.video = video;
    this.mirrored = mirrored;
    this.onChange = onChange;

    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:crosshair;pointer-events:auto;";
    const ctx = this.canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable for Air Scribbles");
    this.ctx = ctx;

    this.canvas.addEventListener("pointerdown", this.onPointerDown);
    this.canvas.addEventListener("pointermove", this.onPointerMove);
    this.canvas.addEventListener("pointerup", this.onPointerUp);
    this.canvas.addEventListener("pointercancel", this.onPointerUp);

    container.appendChild(this.canvas);
    this.resize();
    this.emit(true);
  }

  private onPointerDown = (e: PointerEvent) => {
    this.initAudio();
    this.canvas.setPointerCapture(e.pointerId);
    const rect = this.canvas.getBoundingClientRect();
    this.pointers.set(e.pointerId, this.newStroke(e.clientX - rect.left, e.clientY - rect.top));
  };

  private onPointerMove = (e: PointerEvent) => {
    const s = this.pointers.get(e.pointerId);
    if (!s) return;
    const rect = this.canvas.getBoundingClientRect();
    this.addPoint(s, e.clientX - rect.left, e.clientY - rect.top);
  };

  private onPointerUp = (e: PointerEvent) => {
    this.pointers.delete(e.pointerId);
  };

  public setMirrored(m: boolean): void {
    this.mirrored = m;
  }

  public resize(): void {
    const parent = this.canvas.parentElement;
    const w = Math.max(1, parent?.clientWidth || window.innerWidth);
    const h = Math.max(1, parent?.clientHeight || window.innerHeight);
    const r = Math.min(window.devicePixelRatio || 1, 2);
    if (this.W !== w || this.H !== h || this.dpr !== r) {
      this.W = w;
      this.H = h;
      this.dpr = r;
      this.canvas.width = Math.round(w * r);
      this.canvas.height = Math.round(h * r);
      this.ctx.setTransform(r, 0, 0, r, 0, 0);
    }
  }

  private initAudio(): void {
    if (!this.audio) {
      const Ctor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctor) return;
      try {
        const audio = new Ctor();
        this.audio = audio;
        const comp = audio.createDynamicsCompressor();
        comp.connect(audio.destination);
        const master = audio.createGain();
        master.gain.value = 0.8;
        master.connect(comp);
        this.masterGain = master;

        const room = audio.createConvolver();
        const wet = audio.createGain();
        const ir = audio.createBuffer(2, Math.floor(audio.sampleRate * 1.8), audio.sampleRate);
        for (let c = 0; c < 2; c++) {
          const d = ir.getChannelData(c);
          for (let i = 0; i < d.length; i++) {
            d[i] = (Math.random() * 2 - 1) * (1 - i / d.length) ** 3;
          }
        }
        room.buffer = ir;
        wet.gain.value = 0.22;
        master.connect(room);
        room.connect(wet).connect(comp);

        this.loadSound(this.sound);
        this.loadSound("acoustic_grand_piano");
      } catch {
        this.audio = null;
      }
    }
    if (this.audio?.state === "suspended") {
      void this.audio.resume().catch(() => {});
    }
  }

  private loadSound(name: AirScribbleSound): void {
    if (!this.audio || this.samples[name]) return;
    const set: Record<string, AudioBuffer> = {};
    this.samples[name] = set;
    const audio = this.audio;
    for (let r = 0; r < ROWS; r++) {
      const note = scribbleNoteName(r);
      fetch(`${SOUNDS_BASE}${name}-mp3/${note}.mp3`)
        .then((res) => {
          if (!res.ok) throw new Error("fetch failed");
          return res.arrayBuffer();
        })
        .then((data) => audio.decodeAudioData(data))
        .then((buf) => {
          if (this.running) set[note] = buf;
        })
        .catch(() => {
          // Offline fallback handled smoothly in playNote() via triangle oscillator
        });
    }
  }

  private tone(type: OscillatorType, f: number, peak: number, decay: number, out: AudioNode | null): OscillatorNode | null {
    if (!this.audio || !out) return null;
    const t = this.audio.currentTime;
    const o = this.audio.createOscillator();
    const g = this.audio.createGain();
    o.type = type;
    o.frequency.value = f;
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(peak, t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
    o.connect(g).connect(out);
    o.start(t);
    o.stop(t + decay + 0.02);
    return o;
  }

  private playNote(row: number): void {
    if (!this.audio || !this.masterGain) return;
    const buf = this.samples[this.sound]?.[scribbleNoteName(row)];
    if (!buf) {
      this.tone("triangle", scribbleFreq(row), 0.25, 0.8, this.masterGain);
      return;
    }
    const t = this.audio.currentTime;
    const src = this.audio.createBufferSource();
    const g = this.audio.createGain();
    src.buffer = buf;
    g.gain.setValueAtTime(0.9, t);
    g.gain.setTargetAtTime(0, t + 0.7, 0.35);
    src.connect(g).connect(this.masterGain);
    src.start(t);
    src.stop(t + 2.5);
  }

  private topY = () => this.H * 0.06;
  private bottomY = () => this.H * 0.84;
  private rowOf = (y: number) =>
    Math.max(0, Math.min(ROWS - 1, Math.floor(((this.bottomY() - y * this.H) / (this.bottomY() - this.topY())) * ROWS)));
  private rowY = (row: number) => this.bottomY() - ((row + 0.5) * (this.bottomY() - this.topY())) / ROWS;

  private addPoint(stroke: NormPt[], x: number, y: number): void {
    const p = stroke[stroke.length - 1];
    if (!p || Math.hypot((x / this.W - p.x) * this.W, (y / this.H - p.y) * this.H) > 4) {
      stroke.push({ x: x / this.W, y: y / this.H });
    }
  }

  private newStroke(x: number, y: number): NormPt[] {
    const s: NormPt[] = [];
    this.addPoint(s, x, y);
    this.strokes.push(s);
    if (this.strokes.length > 40) this.strokes.shift();
    return s;
  }

  private dropTiny(s: NormPt[]): void {
    const xs = s.map((p) => p.x * this.W);
    const ys = s.map((p) => p.y * this.H);
    if (Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) < 20) {
      this.strokes = this.strokes.filter((o) => o !== s);
    }
  }

  public togglePlay(): void {
    this.initAudio();
    this.playing = !this.playing;
    this.emit(true);
  }

  public undo(): void {
    this.strokes.pop();
    this.emit(true);
  }

  public clear(): void {
    this.strokes = [];
    this.emit(true);
  }

  public setLoopSeconds(sec: number): void {
    this.loopSeconds = Math.max(2, Math.min(10, sec));
    this.emit(true);
  }

  public setSound(sound: AirScribbleSound): void {
    this.sound = sound;
    this.initAudio();
    this.loadSound(sound);
    this.emit(true);
  }

  public start(): void {
    if (this.running) return;
    this.running = true;
    this.initAudio();
    this.last = performance.now();
    const loop = (now: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);
      this.render(now);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private updateHands(): void {
    const vw = this.video.videoWidth || 1280;
    const vh = this.video.videoHeight || 720;
    const sc = Math.max(this.W / vw, this.H / vh);
    const w = vw * sc;
    const h = vh * sc;
    const ox = (this.W - w) / 2;
    const oy = (this.H - h) / 2;

    const now = performance.now();
    const free = [...this.hands];
    const next: HandTrack[] = [];

    this.found.forEach((marks, n) => {
      const pts = marks.map((p) => ({ x: ox + (this.mirrored ? 1 - p.x : p.x) * w, y: oy + p.y * h }));
      let best = -1;
      let bd = this.W * 0.3;
      free.forEach((o, i) => {
        const d = Math.hypot(o.pts[0].x - pts[0].x, o.pts[0].y - pts[0].y);
        if (d < bd) {
          bd = d;
          best = i;
        }
      });
      const old = best < 0 ? null : free.splice(best, 1)[0];
      const shape = this.shapes[n] || marks;
      const index = fingerStraightness(shape, 5);
      const others = [9, 13, 17].map((b) => fingerStraightness(shape, b)).sort((a, b) => a - b);
      const curled = (others[0] + others[1]) / 2;

      const was = old?.draw || false;
      const want = was ? index > 0.75 && index - curled > 0.06 : index > 0.85 && index - curled > 0.15;
      let draw = was;
      let count = old?.count || 0;
      count = want === was ? 0 : count + 1;
      if (count >= (was ? 4 : 2)) {
        draw = want;
        count = 0;
      }

      const at = steadyFilter(old?.at, pts[8], Math.max(0.008, (now - (old?.seen || now - 33)) / 1000));
      let stroke = old?.stroke || null;
      if (draw) {
        stroke = stroke || this.newStroke(at.x, at.y);
        if (want) this.addPoint(stroke, at.x, at.y);
      } else if (stroke) {
        this.dropTiny(stroke);
        stroke = null;
      }
      next.push({ pts, draw, count, at, stroke, seen: now });
    });

    for (const o of free) {
      if (now - o.seen < 300) next.push(o);
      else if (o.stroke) this.dropTiny(o.stroke);
    }
    this.hands = next;
  }

  private drawLine(x0: number, y0: number, x1: number, y1: number, color: string, width: number): void {
    const ctx = this.ctx;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }

  private render(now: number): void {
    this.resize();
    const dt = Math.min(Math.max(0, now - this.last) / 1000, 0.1);
    this.last = now;
    if (now - this.foundAt > 300) {
      this.hands.forEach((o) => o.stroke && this.dropTiny(o.stroke));
      this.hands = [];
    }

    const vw = this.video.videoWidth || 1280;
    const vh = this.video.videoHeight || 720;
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
          this.found = (res.landmarks || []) as Landmark3[][];
          this.shapes = (res.worldLandmarks || []) as Landmark3[][];
          this.foundAt = performance.now();
          this.updateHands();
        } catch {
          // Ignore transient frame
        }
      });
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.W, this.H);
    ctx.fillStyle = "#00000048";
    ctx.fillRect(0, 0, this.W, this.H);

    ctx.font = "11px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    for (let r = 0; r < ROWS; r++) {
      const y = this.rowY(r);
      const n = scribbleSemi(r);
      this.drawLine(34, y, this.W, y, n % 12 ? "#ffffff1a" : "#ffffff3c", 1);
      ctx.fillStyle = "#fffb";
      ctx.fillText(NAMES[n % 12] + (3 + Math.floor(n / 12)), 8, y);
    }
    for (let i = 1; i < STEPS; i++) {
      this.drawLine((this.W * i) / STEPS, this.topY(), (this.W * i) / STEPS, this.bottomY(), i % 4 ? "#ffffff0e" : "#ffffff2c", 1);
    }

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of this.strokes) {
      ctx.beginPath();
      s.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x * this.W, p.y * this.H) : ctx.lineTo(p.x * this.W, p.y * this.H)));
      if (s.length === 1) ctx.lineTo(s[0].x * this.W + 0.1, s[0].y * this.H);
      ctx.shadowColor = "#6f4";
      ctx.shadowBlur = 18;
      ctx.strokeStyle = "#8e3";
      ctx.lineWidth = 10;
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = "#efd";
      ctx.lineWidth = 3;
      ctx.stroke();
    }

    if (this.playing) this.head = (this.head + dt / this.loopSeconds) % 1;
    const nowStep = Math.floor(this.head * STEPS);
    if (this.playing && nowStep !== this.step) {
      this.step = nowStep;
      this.flash = [];
      for (const s of this.strokes) {
        const ys = strokeHits(s, this.step / STEPS, (this.step + 1) / STEPS).sort((a, b) => a - b);
        if (ys.length) this.flash.push(ys[ys.length >> 1]);
      }
      if (this.audio && this.flash.length > 0) {
        new Set(this.flash.map((y) => this.rowOf(y))).forEach((r) => this.playNote(r));
      }
    }

    const px = this.head * this.W;
    ctx.shadowColor = "#f2c";
    ctx.shadowBlur = 20;
    this.drawLine(px, 0, px, this.H, "#f3c", 3);
    ctx.fillStyle = "#fff";
    if (this.playing) {
      for (const y of this.flash) {
        ctx.beginPath();
        ctx.arc(px, y * this.H, 11, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.shadowBlur = 0;

    for (const hand of this.hands) {
      ctx.strokeStyle = "#2c3";
      ctx.lineWidth = 4;
      ctx.beginPath();
      [5, 6, 7, 8].forEach((j, n) => {
        if (n === 0) ctx.moveTo(hand.pts[j].x, hand.pts[j].y);
        else ctx.lineTo(hand.pts[j].x, hand.pts[j].y);
      });
      ctx.stroke();
      ctx.strokeStyle = hand.draw ? "#f3c" : "#fff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(hand.at.x, hand.at.y, hand.draw ? 9 : 14, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = "bold 13px system-ui, sans-serif";
      ctx.fillStyle = "#fff";
      ctx.fillText(hand.draw ? "DRAWING" : "ready", hand.at.x + 18, hand.at.y);
    }

    if (now - this.lastEmitMs > 180) this.emit(false, now);
  }

  private emit(force = false, now = performance.now()): void {
    if (!force && now - this.lastEmitMs < 150) return;
    this.lastEmitMs = now;
    this.onChange?.({
      status: "Point only your index finger to draw in air, or drag with mouse/touch — notes play when swept.",
      playing: this.playing,
      loopSeconds: this.loopSeconds,
      sound: this.sound,
      strokeCount: this.strokes.length,
      handsCount: this.hands.length,
    });
  }

  public dispose(): void {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("pointercancel", this.onPointerUp);
    if (this.audio) {
      void this.audio.close().catch(() => {});
      this.audio = null;
    }
    this.canvas.remove();
  }
}
