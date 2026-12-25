import { visionManager } from "../../vision/mediaPipeLoader";
import { AirStringsSnapshot } from "./types";

const SCALE = [0, 2, 3, 7, 8]; // C minor pentatonic semitones above C3
const BONES = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [5, 9, 10, 11, 12],
  [9, 13, 14, 15, 16],
  [13, 17, 18, 19, 20],
  [0, 17],
];

interface Pt2 {
  x: number;
  y: number;
}

interface AirHand {
  pts: Pt2[];
  pinch: boolean;
  at: Pt2;
}

interface AirString {
  a: Pt2;
  b: Pt2;
  life: number;
  side: number[];
  prev: Array<{ x: number; y: number; c: number } | null>;
}

interface StringSpark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
}

/**
 * Computes Karplus-Strong synthesis frequency from string pixel length.
 */
export function computeAirStringPitch(len: number, viewportWidth: number): number {
  const safeW = Math.max(1, viewportWidth);
  const steps = Math.max(0, Math.min(9, Math.floor((1 - len / (safeW * 0.8)) * 10)));
  return 130.81 * 2 ** ((SCALE[steps % 5] + 12 * Math.floor(steps / 5)) / 12);
}

/**
 * Finds percussive beat cut timestamps in a decoded AudioBuffer.
 */
export function findSongBeats(buf: AudioBuffer): number[] {
  const data = buf.getChannelData(0);
  const rate = buf.sampleRate;
  const hop = Math.max(1, Math.round(rate * 0.01));
  const loud: number[] = [];
  for (let i = 0; i + hop <= data.length; i += hop) {
    let sum = 0;
    for (let j = i; j < i + hop; j++) sum += data[j] * data[j];
    loud.push(Math.log(1 + 100 * Math.sqrt(sum / hop)));
  }
  const rise = loud.map((v, i) => Math.max(0, v - (loud[i - 1] || 0)));
  const marks = [0];
  for (let i = 1; i < rise.length - 1; i++) {
    const near = rise.slice(Math.max(0, i - 30), i + 30);
    const mean = near.reduce((a, b) => a + b, 0) / near.length;
    const t = (i * hop) / rate;
    if (
      t - marks[marks.length - 1] >= 0.3 &&
      rise[i] > mean * 1.8 + 0.05 &&
      rise[i] >= rise[i - 1] &&
      rise[i] >= rise[i + 1]
    ) {
      marks.push(t);
    }
  }
  marks.push(buf.duration);
  const out = [0];
  for (let k = 1; k < marks.length; k++) {
    const from = marks[k - 1];
    const gap = marks[k] - from;
    const n = Math.max(1, Math.ceil(gap / 0.7));
    for (let m = 1; m <= n; m++) out.push(from + (gap * m) / n);
  }
  return out;
}

/**
 * Air Strings Engine (ported from airstrings.html).
 * Pinch thumb & index on both hands to leave glowing strings; cross with index finger to pluck.
 */
export class AirStringsEngine {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private video: HTMLVideoElement;
  private inferCanvas = document.createElement("canvas");

  private W = 1280;
  private H = 720;
  private mirrored = true;
  private running = false;
  private raf = 0;
  private last = 0;
  private lastVideoTime = -1;
  private lastInferMs = 0;

  private audio: AudioContext | null = null;
  private song: AudioBuffer | null = null;
  private songName: string | null = null;
  private cuts: number[] = [];
  private nextCut = 0;
  private playingBeat: { src: AudioBufferSourceNode; gain: GainNode } | null = null;
  private playedAt = 0;

  private found: Array<Array<{ x: number; y: number }>> = [];
  private foundAt = 0;
  private hands: AirHand[] = [];
  private held: { a: Pt2; b: Pt2 } | null = null;
  private strings: AirString[] = [];
  private sparks: StringSpark[] = [];
  private status = "Pinch thumb and index on both hands to stretch a string. Let go to leave it.";
  private lastEmitMs = 0;
  private onChange?: (snap: AirStringsSnapshot) => void;

  constructor(
    container: HTMLElement,
    video: HTMLVideoElement,
    mirrored: boolean,
    onChange?: (snap: AirStringsSnapshot) => void
  ) {
    this.video = video;
    this.mirrored = mirrored;
    this.onChange = onChange;

    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText =
      "position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;";
    const ctx = this.canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable for Air Strings");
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
      this.hands = [];
      this.held = null;
      this.strings = [];
    }
  }

  private ensureAudio(): AudioContext | null {
    if (this.audio) {
      if (this.audio.state === "suspended") void this.audio.resume().catch(() => {});
      return this.audio;
    }
    const Ctor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    try {
      this.audio = new Ctor();
      return this.audio;
    } catch {
      return null;
    }
  }

  private pluck(freq: number): void {
    const audio = this.ensureAudio();
    if (!audio) return;
    if (this.song && this.cuts.length > 1) {
      this.playBeat(audio);
      return;
    }
    const rate = audio.sampleRate;
    const period = Math.max(2, Math.round(rate / freq));
    const buf = audio.createBuffer(1, rate * 2, rate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) {
      d[i] = i < period ? Math.random() * 2 - 1 : (d[i - period] + d[i - period + 1]) * 0.498;
    }
    const src = audio.createBufferSource();
    const gain = audio.createGain();
    src.buffer = buf;
    gain.gain.value = 0.35;
    src.connect(gain).connect(audio.destination);
    src.start();
  }

  private playBeat(audio: AudioContext): void {
    if (!this.song) return;
    const t = audio.currentTime;
    if (t - this.playedAt < 0.08) return;
    this.playedAt = t;
    if (this.playingBeat) {
      try {
        this.playingBeat.gain.gain.cancelScheduledValues(t);
        this.playingBeat.gain.gain.setTargetAtTime(0, t, 0.008);
        this.playingBeat.src.stop(t + 0.05);
      } catch {
        // Ignore
      }
    }
    const from = this.cuts[this.nextCut];
    const len = Math.max(0.05, this.cuts[this.nextCut + 1] - from);
    this.nextCut = (this.nextCut + 1) % (this.cuts.length - 1);
    const src = audio.createBufferSource();
    const gain = audio.createGain();
    src.buffer = this.song;
    src.connect(gain).connect(audio.destination);
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(1, t + 0.005);
    gain.gain.setValueAtTime(1, t + Math.max(0.005, len - 0.03));
    gain.gain.linearRampToValueAtTime(0, t + len);
    src.start(t, from, len);
    this.playingBeat = { src, gain };
  }

  public async loadSong(file: File): Promise<void> {
    const audio = this.ensureAudio();
    if (!audio) return;
    this.status = `Reading ${file.name}…`;
    this.emit(true);
    try {
      const buf = await audio.decodeAudioData(await file.arrayBuffer());
      this.cuts = findSongBeats(buf);
      this.nextCut = 0;
      this.song = buf;
      this.songName = file.name;
      this.status = `${file.name} ready (${this.cuts.length - 1} beats). Touch any string to play.`;
    } catch {
      this.status = "Could not decode that audio file. Try MP3, M4A, or WAV.";
    }
    this.emit(true);
  }

  public clearSong(): void {
    this.song = null;
    this.songName = null;
    this.cuts = [];
    if (this.playingBeat) {
      try {
        this.playingBeat.src.stop();
      } catch {
        // Ignore
      }
      this.playingBeat = null;
    }
    this.status = "Pinch thumb and index on both hands to make a Karplus-Strong string.";
    this.emit(true);
  }

  public clearStrings(): void {
    this.strings = [];
    this.held = null;
    this.emit(true);
  }

  public start(): void {
    if (this.running) return;
    this.running = true;
    this.ensureAudio();
    this.last = performance.now();
    const loop = (now: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(loop);
      this.render(now);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private glowString(a: Pt2, b: Pt2, wave: number, alpha: number): void {
    const ctx = this.ctx;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
      const t = i / 40;
      const o = Math.sin(Math.PI * t) * wave;
      const px = a.x + dx * t - (dy / len) * o;
      const py = a.y + dy * t + (dx / len) * o;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.globalAlpha = alpha;
    ctx.shadowColor = "#8df";
    ctx.shadowBlur = 20;
    ctx.strokeStyle = "#7cf6";
    ctx.lineWidth = 8;
    ctx.stroke();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.globalAlpha = 1;
    if (Math.random() < 0.08) {
      const t = Math.random();
      this.sparks.push({
        x: a.x + dx * t,
        y: a.y + dy * t,
        vx: Math.random() - 0.5,
        vy: Math.random() - 0.8,
        life: 1,
      });
    }
  }

  private render(now: number): void {
    this.resize();
    const step = Math.min((now - this.last) / 16.7 || 1, 3);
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
          const list = (res.landmarks || []) as Array<Array<{ x: number; y: number }>>;
          if (list.length >= this.found.length || now - this.foundAt >= 250) {
            this.found = list;
            this.foundAt = now;
          }
        } catch {
          // Skip transient frame
        }
      });
    }

    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.W, this.H);

    const mapped = this.found
      .map((m) =>
        m.map((p) => ({
          x: ox + (this.mirrored ? 1 - p.x : p.x) * w,
          y: oy + p.y * h,
        }))
      )
      .sort((a, b) => a[0].x - b[0].x);

    const ease = 1 - Math.pow(0.55, step);
    this.hands = mapped.map((pts, i) => {
      const old = mapped.length === this.hands.length ? this.hands[i] : null;
      const smoothPts = old
        ? pts.map((p, j) => ({
            x: old.pts[j].x + (p.x - old.pts[j].x) * ease,
            y: old.pts[j].y + (p.y - old.pts[j].y) * ease,
          }))
        : pts;
      const d = (a: number, b: number) =>
        Math.hypot(smoothPts[a].x - smoothPts[b].x, smoothPts[a].y - smoothPts[b].y);
      const pinch = d(4, 8) < d(0, 9) * (old?.pinch ? 0.5 : 0.3);
      return {
        pts: smoothPts,
        pinch,
        at: { x: (smoothPts[4].x + smoothPts[8].x) / 2, y: (smoothPts[4].y + smoothPts[8].y) / 2 },
      };
    });

    for (const hand of this.hands) {
      ctx.strokeStyle = "#2c3";
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (const chain of BONES) {
        chain.forEach((j, n) => {
          if (n === 0) ctx.moveTo(hand.pts[j].x, hand.pts[j].y);
          else ctx.lineTo(hand.pts[j].x, hand.pts[j].y);
        });
      }
      ctx.stroke();
      ctx.fillStyle = "#f22";
      for (const p of hand.pts) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (hand.pinch) {
        ctx.strokeStyle = "#fff";
        ctx.beginPath();
        ctx.arc(hand.at.x, hand.at.y, 12, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    if (this.hands.length === 2 && this.hands[0].pinch && this.hands[1].pinch) {
      this.held = { a: this.hands[0].at, b: this.hands[1].at };
      this.glowString(this.held.a, this.held.b, 0, 0.7);
    } else if (this.held) {
      if (Math.hypot(this.held.b.x - this.held.a.x, this.held.b.y - this.held.a.y) > 60) {
        this.strings.push({ a: this.held.a, b: this.held.b, life: 0, side: [], prev: [] });
        if (this.strings.length > 12) this.strings.shift();
      }
      this.held = null;
    }

    for (const str of this.strings) {
      const { a, b } = str;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = Math.hypot(dx, dy) || 1;
      [0, 1].forEach((i) => {
        const hand = this.hands[i];
        if (!hand || hand.pinch) {
          str.side[i] = 0;
          str.prev[i] = null;
          return;
        }
        const tip = hand.pts[8];
        const cross = (dx * (tip.y - a.y) - dy * (tip.x - a.x)) / len;
        if (Math.abs(cross) < 3) return;
        const side = Math.sign(cross);
        const prev = str.prev[i];
        if (str.side[i] && side !== str.side[i] && prev) {
          const f = Math.abs(prev.c) / (Math.abs(prev.c) + Math.abs(cross));
          const x = prev.x + (tip.x - prev.x) * f;
          const y = prev.y + (tip.y - prev.y) * f;
          const t = ((x - a.x) * dx + (y - a.y) * dy) / (len * len);
          if (t >= 0 && t <= 1) {
            this.pluck(computeAirStringPitch(len, this.W));
            str.life = 1;
            for (let n = 0; n < 20; n++) {
              this.sparks.push({ x, y, vx: (Math.random() - 0.5) * 8, vy: (Math.random() - 0.5) * 8, life: 1 });
            }
          }
        }
        str.side[i] = side;
        str.prev[i] = { x: tip.x, y: tip.y, c: cross };
      });
      str.life = Math.max(0, str.life - 0.012 * step);
      this.glowString(a, b, Math.sin(now / 25) * 24 * str.life * str.life, 0.55 + 0.45 * str.life);
    }

    this.sparks = this.sparks.filter((p) => (p.life -= 0.025 * step) > 0);
    ctx.fillStyle = "#dff";
    for (const p of this.sparks) {
      p.x += p.vx * step;
      p.y += p.vy * step;
      ctx.globalAlpha = p.life;
      ctx.fillRect(p.x, p.y, 3, 3);
    }
    ctx.globalAlpha = 1;

    if (now - this.lastEmitMs > 180) this.emit(false, now);
  }

  private emit(force = false, now = performance.now()): void {
    if (!force && now - this.lastEmitMs < 150) return;
    this.lastEmitMs = now;
    this.onChange?.({
      status: this.status,
      stringCount: this.strings.length,
      songName: this.songName,
      handsCount: this.hands.length,
    });
  }

  public dispose(): void {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.clearSong();
    if (this.audio) {
      void this.audio.close().catch(() => {});
      this.audio = null;
    }
    this.canvas.remove();
  }
}
