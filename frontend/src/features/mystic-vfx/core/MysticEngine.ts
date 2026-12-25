import * as THREE from "three";
import { visionManager } from "../../../vision/mediaPipeLoader";
import { GestureController } from "../gestures/GestureController";
import { GestureStateMachine } from "../gestures/GestureStateMachine";
import { InteractiveObjects } from "../interactions/InteractiveObjects";
import { detectWebGPUSupport, RendererAdapter } from "../rendering/RendererAdapter";
import { SpellController } from "../spells/SpellController";
import { ELEMENT_PALETTES, SPELL_REGISTRY } from "../spells/SpellRegistry";
import { ElementId, MysticGesture, MysticSnapshot, QualityLevel, SpellId } from "../types";
import { ParticleManager } from "./ParticleManager";
import { QualityManager } from "./QualityManager";

type SnapshotListener = (snapshot: MysticSnapshot) => void;

const TAU = Math.PI * 2;
const DISC_RADIUS = 256;
const INFER_MAX_WIDTH = 640;
const MIN_INFER_INTERVAL_MS = 28; // ~35 Hz hand inference while FX run at 60 FPS

type SanctumGesture =
  | "none"
  | "open"
  | "fist"
  | "point"
  | "peace"
  | "pinch"
  | "whip"
  | "time"
  | "mirror";

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface RopeNode {
  x: number;
  y: number;
  px: number;
  py: number;
}

interface HandTrack {
  pts: Vec3[];
  gesture: SanctumGesture;
  cand: SanctumGesture;
  count: number;
  since: number;
  done: boolean;
  grab: PlacedArtifact | null;
  off?: { x: number; y: number };
  trail: Array<{ x: number; y: number; t: number }>;
  rope: RopeNode[] | null;
  power: number;
  size: number;
  palm: { x: number; y: number };
  sizes: Array<{ s: number; t: number }>;
  fired?: number;
  m: [number, number, number, number];
  e1: [number, number, number];
  e2: [number, number, number];
}

interface PlacedArtifact {
  type: "portal" | "seal";
  x: number;
  y: number;
  r: number;
  grow: number;
}

interface SanctumSpark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  max: number;
}

interface ShockWave {
  x: number;
  y: number;
  r: number;
  life: number;
}

interface Butterfly {
  x: number;
  y: number;
  vx: number;
  vy: number;
  p: number;
  s: number;
  hue: number;
  life: number;
}

interface DuelOrb {
  x: number;
  y: number;
  z: number;
}

interface DuelState {
  orbs: DuelOrb[];
  hp: number;
  score: number;
  next: number;
}

interface ThreeLayer {
  canvas: HTMLCanvasElement;
  draw: (t: number, dt: number) => void;
  resize: (w: number, h: number) => void;
  dispose: () => void;
}

const rand = (a: number, b: number) => a + Math.random() * (b - a);
const dist3 = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

function jag(a: { x: number; y: number }, b: { x: number; y: number }, off: number): Array<{ x: number; y: number }> {
  if (off < 5) return [a, b];
  const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
  const k = rand(-off, off) / len;
  const m = { x: (a.x + b.x) / 2 - (b.y - a.y) * k, y: (a.y + b.y) / 2 + (b.x - a.x) * k };
  return [...jag(a, m, off / 2), ...jag(m, b, off / 2).slice(1)];
}

function buildRuneDiscs(primaryColor: string, glowColor: string): {
  outer: HTMLCanvasElement;
  inner: HTMLCanvasElement;
} {
  const makeDisc = (draw: (g: CanvasRenderingContext2D) => void) => {
    const c = document.createElement("canvas");
    c.width = DISC_RADIUS * 2;
    c.height = DISC_RADIUS * 2;
    const g = c.getContext("2d");
    if (g) {
      g.translate(DISC_RADIUS, DISC_RADIUS);
      g.strokeStyle = primaryColor;
      g.fillStyle = primaryColor;
      g.shadowColor = glowColor;
      g.shadowBlur = 4;
      draw(g);
    }
    return c;
  };

  const ring = (g: CanvasRenderingContext2D, r: number, w: number) => {
    g.lineWidth = w;
    g.beginPath();
    g.arc(0, 0, r, 0, TAU);
    g.stroke();
  };

  const poly = (g: CanvasRenderingContext2D, n: number, r: number, rot: number) => {
    g.lineWidth = 3;
    g.beginPath();
    for (let i = 0; i <= n; i++) {
      const a = rot + (i * TAU) / n;
      const x = Math.cos(a) * r;
      const y = Math.sin(a) * r;
      if (i === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.stroke();
  };

  const outer = makeDisc((g) => {
    ring(g, 236, 4);
    ring(g, 228, 1);
    ring(g, 222, 2);
    ring(g, 186, 2);
    ring(g, 180, 1);
    g.lineWidth = 1.5;
    for (let i = 0; i < 144; i++) {
      const a = (i * TAU) / 144;
      const k = i % 6 ? 243 : 252;
      g.beginPath();
      g.moveTo(Math.cos(a) * 236, Math.sin(a) * 236);
      g.lineTo(Math.cos(a) * k, Math.sin(a) * k);
      g.stroke();
    }
    g.font = "28px serif";
    g.textAlign = "center";
    g.textBaseline = "middle";
    const runes = "ᚠᚢᚦᚨᚱᚲᚷᚹᚺᚾᛁᛃᛇᛈᛉᛊᛏᛒᛖᛗᛚᛜᛞᛟ";
    for (let i = 0; i < 36; i++) {
      g.save();
      g.rotate((i * TAU) / 36);
      g.fillText(runes[i % runes.length], 0, -204);
      g.restore();
    }
  });

  const inner = makeDisc((g) => {
    ring(g, 178, 2);
    poly(g, 4, 176, 0);
    poly(g, 4, 176, TAU / 8);
    ring(g, 124, 4);
    poly(g, 3, 122, -TAU / 4);
    poly(g, 3, 122, TAU / 4);
    g.lineWidth = 1;
    for (let i = 0; i < 24; i++) {
      g.save();
      g.rotate((i * TAU) / 24);
      g.beginPath();
      g.moveTo(0, 66);
      g.lineTo(0, 120);
      g.stroke();
      g.strokeRect(-6, 130, 12, 12);
      g.restore();
    }
    ring(g, 62, 3);
    ring(g, 46, 2);
    poly(g, 6, 44, 0);
    for (let i = 0; i < 8; i++) {
      g.save();
      g.rotate((i * TAU) / 8);
      g.beginPath();
      g.arc(0, -150, 14, 0, TAU);
      g.stroke();
      g.restore();
    }
  });

  return { outer, inner };
}

function mapSanctumToLegacyGesture(g: SanctumGesture): MysticGesture {
  switch (g) {
    case "open":
      return "open_palm";
    case "fist":
      return "closed_fist";
    case "point":
      return "index_point";
    case "pinch":
      return "pinch";
    default:
      return "none";
  }
}

function mapSanctumToLegacySpell(g: SanctumGesture, combo: string): SpellId {
  if (combo === "open+open") return "lightning";
  switch (g) {
    case "open":
      return "shield";
    case "fist":
      return "energy_core";
    case "point":
      return "portal";
    case "peace":
      return "mandala";
    case "pinch":
      return "portal";
    case "whip":
      return "energy_beam";
    case "time":
      return "carousel";
    case "mirror":
      return "web";
    default:
      return "none";
  }
}

/**
 * Sanctum Hand Spells Mystic VFX Engine (upgraded from mysticarts.html).
 * Reuses the live camera stream, local MediaPipe GestureRecognizer & ImageSegmenter,
 * local bundled Three.js, full 2D bloom + WebGL 3D spells, Time Stone rewind, Mirror Dimension,
 * Elder Clones, Black Hole -> Butterflies, Duel Mode, and Web Audio synthesis.
 */
export class MysticEngine {
  readonly spellController = new SpellController();
  readonly qualityManager = new QualityManager("medium");
  readonly particles = new ParticleManager(900);
  readonly gestureController = new GestureController();
  readonly stateMachine = new GestureStateMachine();
  readonly interactives = new InteractiveObjects();
  readonly renderer = new RendererAdapter();

  private raf = 0;
  private running = false;
  private mirrored = true;
  private gestureLocked = false;
  private audioEnabled = true;

  // Offscreen canvases matching Sanctum multi-layer pipeline
  private fxCanvas: HTMLCanvasElement | null = null;
  private glowCanvas: HTMLCanvasElement | null = null;
  private mirCanvas: HTMLCanvasElement | null = null;
  private personCanvas: HTMLCanvasElement | null = null;
  private maskCanvas: HTMLCanvasElement | null = null;
  private inferCanvas: HTMLCanvasElement | null = null;

  private outerDisc: HTMLCanvasElement;
  private innerDisc: HTMLCanvasElement;
  private activeElement: ElementId = "arcane";

  private lastVideoTime = -1;
  private lastInferMs = 0;
  private lastFrameMs = 0;
  private lastPastMs = 0;
  private lastEmitMs = 0;
  private smoothFps = 60;
  private recommendedQuality: QualityLevel | null = null;
  private lastTrackingError: string | null = null;

  // Sanctum simulation state
  private W = 1280;
  private H = 720;
  private tracks: HandTrack[] = [];
  private placed: PlacedArtifact[] = [];
  private sparks: SanctumSpark[] = [];
  private waves: ShockWave[] = [];
  private past: HTMLCanvasElement[] = [];
  private flies: Butterfly[] = [];
  private rewindAt = -99999;
  private mirrorAmt = 0;
  private shake = 0;
  private flash = 0;
  private clones = 0;
  private hole: { x: number; y: number; r: number } | null = null;
  private bind = 0;
  private bindAt: { x: number; y: number; r: number } | null = null;
  private combo = "";
  private galaxy = 0;
  private galaxyAt = { x: 640, y: 360 };
  private striking = false;
  private lastStrikeAt = 0;
  private duel: DuelState | null = null;
  private threeLayer: ThreeLayer | null = null;

  // Web Audio state
  private audioCtx: AudioContext | null = null;
  private audioBus: GainNode | null = null;
  private noiseBuf: AudioBuffer | null = null;
  private crackleBuf: AudioBuffer | null = null;
  private rumbleBuf: AudioBuffer | null = null;
  private hums: GainNode[] | null = null;

  private listeners = new Set<SnapshotListener>();
  private lastSnapshot: MysticSnapshot = {
    enabled: false,
    activeSpell: "none",
    element: "arcane",
    quality: "medium",
    intensity: 0.9,
    gesture: "none",
    gesturePhase: "IDLE",
    gestureConfidence: 0,
    handedness: "unknown",
    handsDetected: 0,
    trackingError: null,
    chargeLevel: 0,
    portalScale: 1,
    rotationRad: 0,
    particleCount: 0,
    fps: 0,
    recommendedQuality: null,
    gestureLocked: false,
    shakeAmount: 0,
    webgpuSupported: detectWebGPUSupport(),
    sanctumGesture: "none",
    comboLabel: "",
    placedCount: 0,
    duelActive: false,
    duelHp: 5,
    duelScore: 0,
    audioEnabled: true,
  };

  constructor() {
    const { outer, inner } = buildRuneDiscs("#ffb347", "#ff6a00");
    this.outerDisc = outer;
    this.innerDisc = inner;
  }

  subscribe(listener: SnapshotListener): () => void {
    this.listeners.add(listener);
    listener({ ...this.lastSnapshot });
    return () => {
      this.listeners.delete(listener);
    };
  }

  getSnapshot(): MysticSnapshot {
    return { ...this.lastSnapshot };
  }

  setEnabled(enabled: boolean): void {
    this.spellController.setEnabled(enabled);
    if (enabled) {
      this.initAudio();
      if (!this.threeLayer) {
        this.threeLayer = this.createThreeLayer();
      }
    } else {
      this.muteAllHums();
      this.duel = null;
    }
    this.emitSnapshot(true);
  }

  setElement(element: ElementId): void {
    this.activeElement = element;
    this.spellController.setElement(element);
    if (element === "arcane") {
      const discs = buildRuneDiscs("#ffb347", "#ff6a00");
      this.outerDisc = discs.outer;
      this.innerDisc = discs.inner;
    } else {
      const pal = ELEMENT_PALETTES[element];
      const discs = buildRuneDiscs(pal.primary, pal.glow);
      this.outerDisc = discs.outer;
      this.innerDisc = discs.inner;
    }
    this.emitSnapshot(true);
  }

  setQuality(quality: QualityLevel): void {
    this.qualityManager.setLevel(quality);
    this.recommendedQuality = null;
    if (this.threeLayer) {
      this.threeLayer.resize(this.W, this.H);
    }
    this.emitSnapshot(true);
  }

  setIntensity(intensity: number): void {
    this.spellController.setIntensity(intensity);
    this.emitSnapshot(true);
  }

  setMirrored(mirrored: boolean): void {
    this.mirrored = mirrored;
  }

  setGestureLocked(locked: boolean): void {
    this.gestureLocked = locked;
    this.emitSnapshot(true);
  }

  setAudioEnabled(enabled: boolean): void {
    this.audioEnabled = enabled;
    if (!enabled) {
      this.muteAllHums();
    } else if (this.lastSnapshot.enabled) {
      this.initAudio();
    }
    this.emitSnapshot(true);
  }

  clearPlaced(): void {
    this.placed = [];
    this.bind = 0;
    this.bindAt = null;
    this.hole = null;
    this.flies = [];
    this.mirrorAmt = 0;
    this.clones = 0;
    this.galaxy = 0;
    this.emitSnapshot(true);
  }

  startDuel(): void {
    if (!this.spellController.getState().enabled) {
      this.setEnabled(true);
    }
    this.initAudio();
    this.duel = { orbs: [], hp: 5, score: 0, next: 0.9 };
    this.sound(100, 800, 1.5);
    this.emitSnapshot(true);
  }

  stopDuel(): void {
    this.duel = null;
    this.emitSnapshot(true);
  }

  castSpell(spell: SpellId): void {
    if (!this.spellController.getState().enabled) {
      this.setEnabled(true);
    }
    this.spellController.castSpell(spell);
    const cx = this.W * 0.5;
    const cy = this.H * 0.48;
    const rad = Math.max(75, Math.min(this.W, this.H) * 0.17);
    if (spell === "portal") {
      this.placed.push({ type: "portal", x: cx, y: cy, r: rad, grow: 0.1 });
      this.sound(60, 700, 1.0);
      this.shake = 10;
    } else if (spell === "mandala" || spell === "shield") {
      this.placed.push({ type: "seal", x: cx, y: cy, r: rad * 0.9, grow: 0.1 });
      this.sound(500, 1100, 0.5);
    } else if (spell === "repulsor") {
      this.waves.push({ x: cx, y: cy, r: rad * 0.5, life: 1 });
      this.shake = 22;
      this.flash = 0.85;
      this.thunder(1.1);
      for (let i = 0; i < 120; i++) {
        const a = rand(0, TAU);
        const v = rand(260, 960);
        this.spark(cx, cy, Math.cos(a) * v, Math.sin(a) * v);
      }
    } else if (spell === "lightning") {
      this.thunder(0.9);
      this.flash = 0.4;
      for (let i = 0; i < 60; i++) {
        this.spark(cx + rand(-rad, rad), cy + rand(-40, 40), rand(-300, 300), rand(-300, 300));
      }
    } else if (spell === "none") {
      this.deactivateAll();
    }
    this.emitSnapshot(true);
  }

  deactivateAll(): void {
    this.spellController.deactivateAll();
    this.clearPlaced();
    this.duel = null;
    this.waves = [];
    this.sparks = [];
    this.muteAllHums();
    this.emitSnapshot(true);
  }

  startLoop(video: HTMLVideoElement, mainCanvas: HTMLCanvasElement): void {
    if (this.running) return;
    this.running = true;
    this.lastVideoTime = -1;
    this.lastInferMs = 0;
    this.lastFrameMs = performance.now();
    this.ensureOffscreenCanvases(mainCanvas.width || 1280, mainCanvas.height || 720);
    if (!this.threeLayer) {
      this.threeLayer = this.createThreeLayer();
    }

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === "c") this.clearPlaced();
      else if (k === "g") this.startDuel();
    };
    window.addEventListener("keydown", onKeyDown);

    const tick = (now: number) => {
      if (!this.running) return;
      this.raf = requestAnimationFrame(tick);
      this.renderFrame(video, mainCanvas, now);
    };

    const stopKeyListener = () => {
      window.removeEventListener("keydown", onKeyDown);
    };
    this.cleanupKeyListener = stopKeyListener;
    this.raf = requestAnimationFrame(tick);
  }

  private cleanupKeyListener: (() => void) | null = null;

  stopLoop(): void {
    this.running = false;
    if (this.raf) {
      cancelAnimationFrame(this.raf);
      this.raf = 0;
    }
    if (this.cleanupKeyListener) {
      this.cleanupKeyListener();
      this.cleanupKeyListener = null;
    }
    this.muteAllHums();
  }

  dispose(): void {
    this.stopLoop();
    this.threeLayer?.dispose();
    this.threeLayer = null;
    this.past = [];
    if (this.audioCtx) {
      try {
        void this.audioCtx.close();
      } catch {
        // Ignore AudioContext close error
      }
      this.audioCtx = null;
      this.audioBus = null;
      this.hums = null;
    }
    this.listeners.clear();
  }

  private ensureOffscreenCanvases(w: number, h: number): void {
    if (!this.fxCanvas) this.fxCanvas = document.createElement("canvas");
    if (!this.glowCanvas) this.glowCanvas = document.createElement("canvas");
    if (!this.mirCanvas) this.mirCanvas = document.createElement("canvas");
    if (!this.personCanvas) this.personCanvas = document.createElement("canvas");
    if (!this.maskCanvas) this.maskCanvas = document.createElement("canvas");
    if (!this.inferCanvas) this.inferCanvas = document.createElement("canvas");

    if (this.fxCanvas.width !== w || this.fxCanvas.height !== h) {
      this.fxCanvas.width = w;
      this.fxCanvas.height = h;
      this.mirCanvas.width = w;
      this.mirCanvas.height = h;
      this.personCanvas.width = w;
      this.personCanvas.height = h;
      this.glowCanvas.width = Math.max(160, Math.floor(w / 4));
      this.glowCanvas.height = Math.max(90, Math.floor(h / 4));
    }
  }

  private initAudio(): void {
    if (!this.audioEnabled) return;
    if (this.audioCtx) {
      if (this.audioCtx.state === "suspended") {
        void this.audioCtx.resume().catch(() => {});
      }
      return;
    }
    if (typeof window === "undefined") return;
    const AudioCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtor) return;
    try {
      const audio = new AudioCtor();
      this.audioCtx = audio;
      const rate = audio.sampleRate;
      const buf = (sec: number, f: (k: number) => number) => {
        const x = audio.createBuffer(2, Math.floor(rate * sec), rate);
        for (let c = 0; c < 2; c++) {
          const d = x.getChannelData(c);
          for (let i = 0; i < d.length; i++) {
            d[i] = (Math.random() * 2 - 1) * f(i / d.length);
          }
        }
        return x;
      };
      const comp = audio.createDynamicsCompressor();
      const verb = audio.createConvolver();
      const wet = audio.createGain();
      verb.buffer = buf(2.2, (k) => (1 - k) ** 3);
      wet.gain.value = 0.35;
      const bus = audio.createGain();
      bus.connect(comp);
      bus.connect(verb).connect(wet).connect(comp);
      comp.connect(audio.destination);
      this.audioBus = bus;
      this.noiseBuf = buf(2, () => 1);

      const make = (sec: number, fill: (d: Float32Array) => void) => {
        const x = audio.createBuffer(1, Math.floor(rate * sec), rate);
        fill(x.getChannelData(0));
        return x;
      };
      this.crackleBuf = make(3, (d) => {
        let e = 0;
        for (let i = 0; i < d.length; i++) {
          if (Math.random() < 0.0012) e = rand(0.3, 1);
          e *= 0.985;
          d[i] = (Math.random() * 2 - 1) * e;
        }
      });
      this.rumbleBuf = make(4, (d) => {
        let v = 0;
        for (let i = 0; i < d.length; i++) {
          v = (v + (Math.random() * 2 - 1) * 0.04) / 1.01;
          d[i] = v * 2.5;
        }
      });

      this.hums = (
        [
          [this.crackleBuf, "highpass", 2500],
          [this.crackleBuf, "bandpass", 1400],
          [this.rumbleBuf, "lowpass", 180],
          [this.crackleBuf, "highpass", 700],
        ] as Array<[AudioBuffer, BiquadFilterType, number]>
      ).map(([b, type, f]) => {
        const g = audio.createGain();
        const fl = audio.createBiquadFilter();
        const src = audio.createBufferSource();
        g.gain.value = 0;
        fl.type = type;
        fl.frequency.value = f;
        src.buffer = b;
        src.loop = true;
        src.start(0, rand(0, 2));
        src.connect(fl).connect(g).connect(bus);
        return g;
      });
    } catch {
      this.audioCtx = null;
    }
  }

  private muteAllHums(): void {
    if (!this.audioCtx || !this.hums) return;
    const t = this.audioCtx.currentTime;
    for (const h of this.hums) {
      try {
        h.gain.setTargetAtTime(0, t, 0.05);
      } catch {
        // Ignore
      }
    }
  }

  private burst(
    buffer: AudioBuffer | null,
    type: BiquadFilterType,
    from: number,
    to: number,
    sec: number,
    vol: number,
    delay = 0
  ): void {
    if (!this.audioCtx || !this.audioBus || !buffer || !this.audioEnabled) return;
    try {
      const n = this.audioCtx.currentTime + delay;
      const src = this.audioCtx.createBufferSource();
      const f = this.audioCtx.createBiquadFilter();
      const g = this.audioCtx.createGain();
      src.buffer = buffer;
      src.loop = true;
      f.type = type;
      f.frequency.setValueAtTime(Math.max(20, from), n);
      f.frequency.exponentialRampToValueAtTime(Math.max(20, to), n + sec);
      g.gain.setValueAtTime(Math.max(0.001, vol), n);
      g.gain.exponentialRampToValueAtTime(0.001, n + sec);
      src.connect(f).connect(g).connect(this.audioBus);
      src.start(n, rand(0, 1));
      src.stop(n + sec);
    } catch {
      // Ignore audio scheduling error
    }
  }

  private thunder(power = 1): void {
    if (!this.audioEnabled || !this.audioCtx) return;
    this.burst(this.noiseBuf, "highpass", 3000, 900, 0.12, 0.45 * power);
    for (let i = 1; i < 5; i++) {
      this.burst(this.noiseBuf, "bandpass", rand(900, 3000), 300, 0.1, 0.22 * power, i * rand(0.02, 0.06));
    }
    this.burst(this.rumbleBuf, "lowpass", 900, 60, 2.5, 0.8 * power, 0.05);
  }

  private sound(from: number, to: number, sec: number, vol = 0.08): void {
    if (!this.audioEnabled || !this.audioCtx) return;
    this.burst(this.noiseBuf, "bandpass", from * 3 + 100, to * 3 + 100, sec, vol * 2.5);
    this.burst(this.crackleBuf, "highpass", 1500, 4000, sec * 1.4, vol * 4);
    this.burst(this.rumbleBuf, "lowpass", 400, 50, sec, vol * 3.5);
  }

  private spark(x: number, y: number, vx: number, vy: number, life = rand(0.3, 0.9)): void {
    const cap = this.qualityManager.getPreset().level === "low" ? 450 : 900;
    if (this.sparks.length < cap) {
      this.sparks.push({ x, y, vx, vy, life, max: life });
    }
  }

  private rimSparks(
    x: number,
    y: number,
    r: number,
    n: number,
    m: [number, number, number, number] = [1, 0, 0, 1]
  ): void {
    for (let i = 0; i < n; i++) {
      const a = rand(0, TAU);
      const c = Math.cos(a) * r;
      const s = Math.sin(a) * r;
      const tx = -Math.sin(a);
      const ty = Math.cos(a);
      const sp = rand(80, 320);
      this.spark(
        x + m[0] * c + m[2] * s,
        y + m[1] * c + m[3] * s,
        (m[0] * tx + m[2] * ty) * sp + rand(-40, 40),
        (m[1] * tx + m[3] * ty) * sp + rand(-40, 40)
      );
    }
  }

  private drawSeal(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    r: number,
    t: number,
    alpha = 1,
    m: [number, number, number, number] = [1, 0, 0, 1]
  ): void {
    if (r < 2 || alpha <= 0) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y);
    ctx.transform(m[0], m[1], m[2], m[3], 0, 0);
    ctx.scale(r / 236, r / 236);
    ctx.save();
    ctx.rotate(t * 0.8);
    ctx.drawImage(this.outerDisc, -DISC_RADIUS, -DISC_RADIUS);
    ctx.restore();
    ctx.rotate(-t * 1.3);
    ctx.drawImage(this.innerDisc, -DISC_RADIUS, -DISC_RADIUS);
    ctx.restore();
  }

  private drawPortal(ctx: CanvasRenderingContext2D, p: PlacedArtifact, t: number, dt: number): void {
    const r = p.r * p.grow;
    if (r < 2) return;
    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, Math.max(r, 1));
    g.addColorStop(0, "#02010af5");
    g.addColorStop(0.7, "#1d1050e6");
    g.addColorStop(1, "#ff7a1800");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, TAU);
    ctx.fill();
    ctx.save();
    ctx.clip();
    ctx.globalCompositeOperation = "lighter";
    for (let i = 0; i < 9; i++) {
      const a = t * (0.2 + i * 0.05) + i * 2.1;
      const x = p.x + Math.cos(a) * r * 0.45;
      const y = p.y + Math.sin(a) * r * 0.45;
      const n = ctx.createRadialGradient(x, y, 0, x, y, r * 0.6 + 1);
      n.addColorStop(0, `hsla(${200 + i * 17},90%,55%,.28)`);
      n.addColorStop(1, "hsla(260,90%,40%,0)");
      ctx.fillStyle = n;
      ctx.fillRect(p.x - r, p.y - r, r * 2, r * 2);
    }
    ctx.restore();
    ctx.fillStyle = "#cfe4ff";
    for (let i = 0; i < 60; i++) {
      const a = i * 2.4 + t * 0.25;
      const d = r * 0.85 * Math.sqrt((i + 0.5) / 60);
      ctx.fillRect(p.x + Math.cos(a) * d, p.y + Math.sin(a) * d, 2, 2);
    }
    ctx.restore();

    ctx.lineWidth = 5;
    ctx.strokeStyle = this.activeElement === "arcane" ? "#ff8a1f" : ELEMENT_PALETTES[this.activeElement].primary;
    for (let i = 0; i < 6; i++) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * (1 + i * 0.012), t * (3 + i) + i, t * (3 + i) + i + 2);
      ctx.stroke();
    }
    this.rimSparks(p.x, p.y, r, Math.ceil(dt * 380));
  }

  private drawBolt(ctx: CanvasRenderingContext2D, a: { x: number; y: number }, b: { x: number; y: number }): void {
    const strokePts = (pts: Array<{ x: number; y: number }>, w: number) => {
      for (const [m, col] of [
        [5, "rgba(90,140,255,.22)"],
        [2, "#8fc4ff"],
        [0.8, "#ffffff"],
      ] as const) {
        ctx.lineWidth = w * m;
        ctx.strokeStyle = col;
        ctx.beginPath();
        pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.stroke();
      }
    };
    const d = Math.hypot(b.x - a.x, b.y - a.y);
    const main = jag(a, b, d * 0.22);
    strokePts(main, rand(2, 3.5));
    for (let i = 4; i < main.length - 4; i += 1 + ((Math.random() * 7) | 0)) {
      const p = main[i];
      const end = { x: p.x + rand(-d, d) * 0.25, y: p.y + rand(-d, d) * 0.25 };
      strokePts(jag(p, end, d * 0.07), rand(0.5, 1.2));
    }
  }

  private analyseHand(h: HandTrack, now: number): void {
    const p = h.pts;
    const size = dist3(p[0], p[9]) || 1;
    const up = [8, 12, 16, 20].map((i) => dist3(p[i], p[0]) > dist3(p[i - 2], p[0]) * 1.15);
    const n = up.filter(Boolean).length;
    const gap = dist3(p[4], p[8]) / size;
    const pinch = gap < (h.gesture === "pinch" ? 0.5 : 0.3) && dist3(p[8], p[0]) > size * 1.1;

    let g: SanctumGesture = "none";
    if (pinch) g = "pinch";
    else if (n === 0) g = "fist";
    else if (n === 4) g = "open";
    else if (n === 1 && up[0]) g = "point";
    else if (n === 1 && up[3] && dist3(p[4], p[17]) > size * 1.3) g = "time";
    else if (n === 2 && up[0] && up[3]) g = "mirror";
    else if (n === 3 && up[0] && up[1] && up[2]) g = "whip";
    else if (n === 2 && up[0] && up[1]) g = "peace";

    if (!this.gestureLocked) {
      h.count = g === h.cand ? h.count + 1 : 1;
      h.cand = g;
      if (h.count >= 3 && g !== h.gesture) {
        h.gesture = g;
        h.since = now;
        h.done = false;
        h.grab = null;
        h.trail = [];
        h.rope = null;
        const tune: Record<string, [number, number]> = {
          open: [110, 330],
          pinch: [500, 800],
          time: [900, 90],
          mirror: [1200, 300],
          whip: [80, 600],
        };
        if (tune[g]) this.sound(tune[g][0], tune[g][1], 0.4);
      }
    }

    h.size = size;
    let px = 0;
    let py = 0;
    for (const i of [0, 5, 9, 13, 17]) {
      px += p[i].x / 5;
      py += p[i].y / 5;
    }
    h.palm = { x: px, y: py };

    const sub = (a: Vec3, b: Vec3): [number, number, number] => [a.x - b.x, a.y - b.y, a.z - b.z];
    const dot = (a: [number, number, number], b: [number, number, number]) =>
      a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const unit = (a: [number, number, number]): [number, number, number] => {
      const l = Math.hypot(a[0], a[1], a[2]) || 1;
      return [a[0] / l, a[1] / l, a[2] / l];
    };
    const e1 = unit(sub(p[9], p[0]));
    const u = sub(p[17], p[5]);
    const dp = dot(u, e1);
    const e2 = unit([u[0] - dp * e1[0], u[1] - dp * e1[1], u[2] - dp * e1[2]]);
    h.m = [e2[0], e2[1], e1[0], e1[1]];
    h.e1 = e1;
    h.e2 = e2;
  }

  private updateTracks(landmarks: Vec3[][], ox: number, oy: number, dw: number, dh: number, now: number): void {
    const free = [...this.tracks];
    this.tracks = [];
    for (const lm of landmarks) {
      const raw: Vec3[] = lm.map((q) => ({
        x: ox + (this.mirrored ? 1 - q.x : q.x) * dw,
        y: oy + q.y * dh,
        z: q.z * dw,
      }));
      let best: HandTrack | null = null;
      let bd = dw * 0.25;
      for (const t of free) {
        const d = dist3(t.pts[0], raw[0]);
        if (d < bd) {
          bd = d;
          best = t;
        }
      }
      if (best) {
        free.splice(free.indexOf(best), 1);
        best.pts = raw.map((q, i) => {
          const o = best!.pts[i];
          const a = Math.min(1, 0.35 + dist3(q, o) / 60);
          return {
            x: o.x + (q.x - o.x) * a,
            y: o.y + (q.y - o.y) * a,
            z: o.z + (q.z - o.z) * a,
          };
        });
      } else {
        best = {
          pts: raw,
          gesture: "none",
          cand: "none",
          count: 0,
          since: now,
          done: false,
          grab: null,
          trail: [],
          rope: null,
          power: 0,
          size: 80,
          palm: { x: raw[0].x, y: raw[0].y },
          sizes: [],
          m: [1, 0, 0, 1],
          e1: [0, -1, 0],
          e2: [1, 0, 0],
        };
      }
      this.analyseHand(best, now);
      this.tracks.push(best);
    }
  }

  private checkCircle(h: HandTrack, now: number): void {
    const tip = h.pts[8];
    h.trail.push({ x: tip.x, y: tip.y, t: now });
    h.trail = h.trail.filter((q) => now - q.t < 2200);
    const T = h.trail;
    if (T.length < 15) return;
    const cx = T.reduce((s, q) => s + q.x, 0) / T.length;
    const cy = T.reduce((s, q) => s + q.y, 0) / T.length;
    const rs = T.map((q) => Math.hypot(q.x - cx, q.y - cy));
    const r = rs.reduce((a, b) => a + b, 0) / rs.length;
    if (r < this.H * 0.06) return;
    const spread = Math.sqrt(rs.reduce((s, v) => s + (v - r) ** 2, 0) / rs.length) / r;
    let turn = 0;
    for (let i = 1; i < T.length; i++) {
      const d = Math.atan2(T[i].y - cy, T[i].x - cx) - Math.atan2(T[i - 1].y - cy, T[i - 1].x - cx);
      turn += Math.atan2(Math.sin(d), Math.cos(d));
    }
    if (Math.abs(turn) > 5.2 && spread < 0.3) {
      this.placed.push({ type: "portal", x: cx, y: cy, r: r * 1.25, grow: 0 });
      this.sound(60, 700, 1.2);
      this.shake = 8;
      h.trail = [];
    }
  }

  private runHandSpells(ctx: CanvasRenderingContext2D, h: HandTrack, t: number, dt: number, now: number): void {
    const held = (now - h.since) / 1000;
    h.power = Math.max(0, Math.min(1, h.power + (h.gesture === "open" ? dt * 3 : -dt * 4)));
    if (h.power > 0) {
      const r = h.size * 1.55 * h.power;
      this.drawSeal(ctx, h.palm.x, h.palm.y, r, t * 1.5, h.power, h.m);
      this.drawSeal(ctx, h.palm.x, h.palm.y, r * 1.3, -t * 0.7, h.power * 0.35, h.m);
      this.rimSparks(h.palm.x, h.palm.y, r, Math.ceil(dt * 140), h.m);
    }

    // Thrust open palm toward camera -> shockwave blast
    h.sizes = (h.sizes || []).filter((q) => now - q.t < 250);
    h.sizes.push({ s: h.size, t: now });
    if (h.gesture === "open" && h.size > h.sizes[0].s * 1.28 && now - (h.fired || 0) > 900) {
      h.fired = now;
      this.waves.push({ x: h.palm.x, y: h.palm.y, r: h.size, life: 1 });
      this.shake = 22;
      this.flash = 1;
      this.thunder(1.2);
      for (let i = 0; i < 160; i++) {
        const a = rand(0, TAU);
        const v = rand(300, 1100);
        this.spark(h.palm.x, h.palm.y, Math.cos(a) * v, Math.sin(a) * v);
      }
    }

    if (h.gesture === "whip") {
      const a = h.pts[12];
      h.rope = h.rope || Array.from({ length: 26 }, () => ({ x: a.x, y: a.y, px: a.x, py: a.y }));
      const q = h.rope;
      for (const k of q) {
        const vx = (k.x - k.px) * 0.97;
        const vy = (k.y - k.py) * 0.97;
        k.px = k.x;
        k.py = k.y;
        k.x += vx;
        k.y += vy + 900 * dt * dt;
      }
      for (let it = 0; it < 12; it++) {
        q[0].x = a.x;
        q[0].y = a.y;
        for (let i = 1; i < q.length; i++) {
          const u = q[i - 1];
          const v = q[i];
          const dx = v.x - u.x;
          const dy = v.y - u.y;
          const d = Math.hypot(dx, dy) || 1;
          const e = (d - this.H * 0.022) / d;
          v.x -= dx * e;
          v.y -= dy * e;
        }
      }
      for (const [w, col] of [
        [16, "#ff5a0066"],
        [7, "#ffa32e"],
        [2, "#fff4d0"],
      ] as const) {
        ctx.lineWidth = w;
        ctx.strokeStyle = col;
        ctx.beginPath();
        q.forEach((k, idx) => (idx === 0 ? ctx.moveTo(k.x, k.y) : ctx.lineTo(k.x, k.y)));
        ctx.stroke();
      }
      const end = q[q.length - 1];
      for (let i = 0; i < 4; i++) this.spark(end.x, end.y, rand(-200, 200), rand(-200, 200));
    }

    if (h.gesture === "time") {
      this.rewindAt = now;
      ctx.save();
      ctx.filter = "hue-rotate(80deg)";
      this.drawSeal(ctx, h.palm.x, h.palm.y, h.size * 1.8, -t * 3);
      this.drawSeal(ctx, h.palm.x, h.palm.y, h.size, t * 5);
      ctx.restore();
    }

    if (h.gesture === "mirror") {
      this.mirrorAmt = Math.min(1, this.mirrorAmt + dt * 3);
    }

    if (h.gesture === "point") {
      this.checkCircle(h, now);
      this.spark(h.pts[8].x, h.pts[8].y, rand(-60, 60), rand(-60, 60));
      if (h.trail.length > 1) {
        ctx.lineWidth = 6;
        ctx.strokeStyle = "#ff9a2e";
        ctx.beginPath();
        h.trail.forEach((q, idx) => (idx === 0 ? ctx.moveTo(q.x, q.y) : ctx.lineTo(q.x, q.y)));
        ctx.stroke();
      }
    }

    if (h.gesture === "peace") {
      const x = (h.pts[8].x + h.pts[12].x) / 2;
      const y = (h.pts[8].y + h.pts[12].y) / 2;
      const k = Math.min(1, held / 0.7);
      if (!h.done) {
        this.drawSeal(ctx, x, y, h.size * k, t * 4, 0.8);
        if (k === 1) {
          this.placed.push({ type: "seal", x, y, r: h.size * 1.2, grow: 0 });
          h.done = true;
          this.sound(700, 1400, 0.3);
        }
      }
    }

    if (h.gesture === "pinch") {
      const x = (h.pts[4].x + h.pts[8].x) / 2;
      const y = (h.pts[4].y + h.pts[8].y) / 2;
      if (!h.done) {
        h.grab = [...this.placed].reverse().find((p) => Math.hypot(p.x - x, p.y - y) < p.r) || null;
        if (h.grab) h.off = { x: h.grab.x - x, y: h.grab.y - y };
        h.done = true;
      }
      if (h.grab && h.off) {
        h.grab.x = x + h.off.x;
        h.grab.y = y + h.off.y;
      }
      this.drawSeal(ctx, x, y, h.size * 0.35, t * 5);
    }

    if (h.gesture === "fist") {
      ctx.lineWidth = 6;
      ctx.strokeStyle = "#ff5a1f";
      ctx.beginPath();
      ctx.arc(h.palm.x, h.palm.y, h.size, 0, TAU * Math.min(1, held));
      ctx.stroke();
      if (held > 1 && !h.done) {
        this.placed = [];
        h.done = true;
      }
    }
  }

  private drawClones(
    main: CanvasRenderingContext2D,
    video: HTMLVideoElement,
    ox: number,
    oy: number,
    dw: number,
    dh: number,
    t: number,
    dt: number,
    segmenter: Awaited<ReturnType<typeof visionManager.getImageSegmenter>>
  ): void {
    this.clones = Math.max(0, Math.min(1, this.clones + (this.combo === "peace+peace" ? dt * 2 : -dt)));
    if (!this.clones || !segmenter || !this.personCanvas || !this.maskCanvas) return;
    const pc = this.personCanvas.getContext("2d");
    const kc = this.maskCanvas.getContext("2d");
    if (!pc || !kc) return;

    try {
      const res = segmenter.segmentForVideo(video, visionManager.nextSegmenterTimestamp());
      const catMask = res.categoryMask;
      if (catMask) {
        const mw = catMask.width;
        const mh = catMask.height;
        if (this.maskCanvas.width !== mw || this.maskCanvas.height !== mh) {
          this.maskCanvas.width = mw;
          this.maskCanvas.height = mh;
        }
        const raw = catMask.getAsUint8Array();
        const img = kc.createImageData(mw, mh);
        for (let i = 0; i < raw.length; i++) {
          img.data[i * 4 + 3] = raw[i] === 0 ? 255 : 0; // 0 = foreground person
        }
        kc.putImageData(img, 0, 0);
        catMask.close();
      }
    } catch {
      return;
    }

    pc.clearRect(0, 0, this.W, this.H);
    pc.save();
    if (this.mirrored) {
      pc.translate(this.W, 0);
      pc.scale(-1, 1);
    }
    pc.drawImage(video, ox, oy, dw, dh);
    pc.globalCompositeOperation = "destination-in";
    pc.drawImage(this.maskCanvas, ox, oy, dw, dh);
    pc.restore();

    for (const k of [-2, 2, -1, 1]) {
      main.globalAlpha = this.clones * (Math.abs(k) === 1 ? 0.85 : 0.55);
      main.drawImage(this.personCanvas, k * this.W * 0.19 * this.clones, Math.sin(t * 3 + k) * 6);
    }
    main.globalAlpha = 1;
    main.drawImage(this.personCanvas, 0, 0);
  }

  private runBattleAndFlies(ctx: CanvasRenderingContext2D, t: number, dt: number): void {
    this.bind = Math.max(0, Math.min(1, this.bind + (this.combo === "point+point" ? dt : -dt * 0.7)));
    if (this.combo === "point+point" && this.tracks.length >= 2) {
      const a = this.tracks[0].pts[8];
      const b = this.tracks[1].pts[8];
      this.bindAt = {
        x: (a.x + b.x) / 2,
        y: (a.y + b.y) / 2,
        r: Math.max(90, Math.hypot(a.x - b.x, a.y - b.y) / 2),
      };
    }
    if (this.bind && this.bindAt) {
      const { x, y, r } = this.bindAt;
      for (let i = 0; i < 7; i++) {
        const size = r * (2.2 - 1.2 * this.bind);
        for (const [w, col] of [
          [18, `rgba(200,0,30,${this.bind * 0.5})`],
          [5, `rgba(255,70,60,${this.bind})`],
        ] as const) {
          ctx.lineWidth = w;
          ctx.strokeStyle = col;
          ctx.beginPath();
          ctx.ellipse(
            x,
            y + (i - 3) * r * 0.22,
            size,
            size * 0.22,
            Math.sin(t * 2 + i) * 0.5,
            t * 3 + i,
            t * 3 + i + TAU * this.bind
          );
          ctx.stroke();
        }
      }
    }

    if (this.combo === "fist+open") {
      const h = this.tracks.find((q) => q.gesture === "open");
      if (h) {
        this.hole = this.hole || { x: h.palm.x, y: h.palm.y - h.size, r: 10 };
        this.hole.x = h.palm.x;
        this.hole.y = h.palm.y - h.size;
        this.hole.r = Math.min(this.H * 0.17, this.hole.r + dt * this.H * 0.12);
        for (let i = 0; i < 6; i++) {
          const a = rand(0, TAU);
          const d = this.hole.r * 3;
          this.spark(
            this.hole.x + Math.cos(a) * d,
            this.hole.y + Math.sin(a) * d,
            -Math.cos(a) * d * 2 - Math.sin(a) * 200,
            -Math.sin(a) * d * 2 + Math.cos(a) * 200,
            0.45
          );
        }
        ctx.save();
        ctx.globalCompositeOperation = "source-over";
        ctx.fillStyle = "#000";
        ctx.beginPath();
        ctx.arc(this.hole.x, this.hole.y, this.hole.r, 0, TAU);
        ctx.fill();
        ctx.restore();
        for (let i = 0; i < 4; i++) {
          ctx.lineWidth = 6 - i;
          ctx.strokeStyle = "#a45cff";
          ctx.beginPath();
          ctx.ellipse(
            this.hole.x,
            this.hole.y,
            this.hole.r * (1.2 + i * 0.25),
            this.hole.r * (0.35 + i * 0.08),
            -0.3,
            t * (5 - i),
            t * (5 - i) + 4.5
          );
          ctx.stroke();
        }
      }
    } else if (this.hole) {
      for (let i = 0; i < 70; i++) {
        this.flies.push({
          x: this.hole.x,
          y: this.hole.y,
          vx: rand(-260, 260),
          vy: rand(-260, 160),
          p: rand(0, TAU),
          s: rand(8, 18),
          hue: rand(190, 290),
          life: rand(2, 4),
        });
      }
      this.hole = null;
      this.sound(1500, 300, 1);
    }

    this.flies = this.flies.filter((f) => (f.life -= dt) > 0);
    for (const f of this.flies) {
      f.vx = f.vx * 0.98 + rand(-40, 40);
      f.vy = f.vy * 0.98 + rand(-45, 35);
      f.x += f.vx * dt;
      f.y += f.vy * dt;
      const flap = 0.25 + Math.abs(Math.sin(t * 14 + f.p)) * 0.75;
      ctx.fillStyle = `hsla(${f.hue},100%,68%,${Math.min(1, f.life)})`;
      for (const side of [-1, 1]) {
        ctx.beginPath();
        ctx.ellipse(f.x + side * f.s * 0.5 * flap, f.y - f.s * 0.2, f.s * 0.55 * flap, f.s * 0.45, side * 0.5, 0, TAU);
        ctx.ellipse(f.x + side * f.s * 0.35 * flap, f.y + f.s * 0.35, f.s * 0.35 * flap, f.s * 0.3, -side * 0.5, 0, TAU);
        ctx.fill();
      }
    }
  }

  private runDuel(ctx: CanvasRenderingContext2D, t: number, dt: number): void {
    const game = this.duel;
    if (!game) return;
    if (game.hp > 0 && (game.next -= dt) < 0) {
      game.next = Math.max(0.7, 2.2 - game.score * 0.05);
      game.orbs.push({ x: rand(this.W * 0.15, this.W * 0.85), y: rand(this.H * 0.2, this.H * 0.8), z: 1 });
    }
    game.orbs = game.orbs.filter((o) => {
      o.z -= dt * Math.min(0.55, 0.25 + game.score * 0.008);
      const r = this.H * (0.025 + 0.09 * (1 - o.z));
      const near = (p: { x: number; y: number }, d: number) => Math.hypot(p.x - o.x, p.y - o.y) < d + r;
      const blocked = o.z < 0.5 && this.tracks.some((h) => h.power > 0.6 && near(h.palm, h.size * 1.5));
      const cut = this.tracks.some((h) => h.gesture === "whip" && h.rope?.some((p) => near(p, 8)));
      const blown = this.waves.some((w) => near(w, w.r));
      if (blocked || cut || blown) {
        game.score++;
        this.sound(900, 120, 0.5);
        for (let i = 0; i < 70; i++) {
          const a = rand(0, TAU);
          const v = rand(150, 700);
          this.spark(o.x, o.y, Math.cos(a) * v, Math.sin(a) * v);
        }
        return false;
      }
      if (o.z <= 0) {
        game.hp--;
        this.shake = 30;
        this.flash = -1;
        this.sound(90, 30, 0.9, 0.2);
        return false;
      }
      ctx.save();
      ctx.globalCompositeOperation = "source-over";
      ctx.shadowColor = "#b04cff";
      ctx.shadowBlur = 40;
      ctx.fillStyle = "#12001f";
      ctx.beginPath();
      ctx.arc(o.x, o.y, r, 0, TAU);
      ctx.fill();
      ctx.restore();
      for (let i = 0; i < 3; i++) {
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#c56bff";
        ctx.beginPath();
        ctx.ellipse(o.x, o.y, r * 1.4, r * 0.5, i * 1.05 + t * 2, 0, TAU);
        ctx.stroke();
      }
      return true;
    });

    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.font = `600 ${Math.max(18, (this.H * 0.036) | 0)}px Georgia, serif`;
    ctx.fillStyle = "#ffd28a";
    ctx.shadowColor = "#000";
    ctx.shadowBlur = 8;
    ctx.textAlign = "center";
    ctx.fillText(
      `Life ${"◆".repeat(Math.max(0, game.hp)) || "0"}   ·   Score ${game.score}`,
      this.W / 2,
      Math.max(44, this.H * 0.08)
    );
    if (game.hp <= 0) {
      ctx.font = `700 ${Math.max(22, (this.H * 0.045) | 0)}px Georgia, serif`;
      ctx.fillText("Defeated! Press G or Duel to fight again", this.W / 2, this.H * 0.5);
      game.orbs = [];
    }
    ctx.restore();
  }

  private createThreeLayer(): ThreeLayer | null {
    if (typeof document === "undefined") return null;
    try {
      const glCanvas = document.createElement("canvas");
      const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, alpha: true, antialias: true });
      renderer.setClearColor(0x000000, 0);
      renderer.setPixelRatio(1);
      renderer.setSize(this.W, this.H, false);

      const scene = new THREE.Scene();
      const fov = 45;
      let camDist = this.H / 2 / Math.tan(Math.PI / 8);
      const cam = new THREE.PerspectiveCamera(fov, this.W / Math.max(1, this.H), 1, Math.max(5000, camDist * 6));
      cam.position.z = camDist;

      scene.add(new THREE.AmbientLight(0x6644aa, 1.5));
      const sun = new THREE.DirectionalLight(0xffd0a0, 3);
      sun.position.set(1, 1, 2);
      scene.add(sun);

      const add = <T extends THREE.Object3D>(o: T): T => {
        o.visible = false;
        scene.add(o);
        return o;
      };
      const line = (geo: THREE.BufferGeometry, color: number) =>
        new THREE.LineSegments(
          new THREE.EdgesGeometry(geo),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 })
        );
      const metal = (color: number) =>
        new THREE.MeshStandardMaterial({
          color,
          metalness: 0.8,
          roughness: 0.25,
          emissive: color,
          emissiveIntensity: 0.35,
        });

      const shields = [0, 1].map(() => {
        const g = new THREE.Group();
        const rings = [1.25, 1.1, 0.95].map((r) => {
          const m = new THREE.Mesh(new THREE.TorusGeometry(r, 0.016, 8, 90), metal(0xff9a20));
          g.add(m);
          return m;
        });
        const core = line(new THREE.IcosahedronGeometry(0.32), 0xffd070);
        g.add(core);
        g.userData.rings = rings;
        g.userData.core = core;
        return add(g);
      });

      const cloud = (
        n: number,
        place: (i: number, pos: Float32Array, col: Float32Array, c: THREE.Color) => void,
        size: number
      ) => {
        const pos = new Float32Array(n * 3);
        const col = new Float32Array(n * 3);
        const c = new THREE.Color();
        for (let i = 0; i < n; i++) place(i, pos, col, c);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
        return new THREE.Points(
          geo,
          new THREE.PointsMaterial({
            size,
            vertexColors: true,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
            transparent: true,
          })
        );
      };

      const tunnels = [0, 1, 2, 3].map(() =>
        add(
          cloud(
            900,
            (i, _p, col, c) => {
              c.setHSL(i % 5 ? 0.6 + Math.random() * 0.15 : 0.08, 1, 0.65).toArray(col, i * 3);
            },
            4
          )
        )
      );

      const stars = add(
        cloud(
          6000,
          (i, p, col, c) => {
            const r = Math.random() ** 1.6;
            const a = ((i % 4) * TAU) / 4 + r * 5 + rand(-0.35, 0.35);
            p.set([Math.cos(a) * r, rand(-0.06, 0.06) * (1.2 - r), Math.sin(a) * r], i * 3);
            c.setHSL(0.08 + r * 0.6, 1, 0.75 - r * 0.25).toArray(col, i * 3);
          },
          3
        )
      );

      const orbs = Array.from({ length: 8 }, () => {
        const g = new THREE.Group();
        g.add(
          new THREE.Mesh(new THREE.IcosahedronGeometry(1, 0), metal(0x3a0a70)),
          line(new THREE.IcosahedronGeometry(1.45, 1), 0xc56bff)
        );
        return add(g);
      });

      const at = (o: THREE.Object3D, x: number, y: number, z = 0) =>
        o.position.set(x - this.W / 2, this.H / 2 - y, z);
      const v3 = (a: [number, number, number]) => new THREE.Vector3(a[0], -a[1], -a[2]);

      const glowMat = (color: number) =>
        new THREE.ShaderMaterial({
          transparent: true,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
          uniforms: { t: { value: 0 }, c: { value: new THREE.Color(color) } },
          vertexShader: `uniform float t; varying vec3 n; varying vec3 q; void main(){ q=position; n=normalize(normalMatrix*normal);
            float w=sin(position.x*7.+t*5.)*sin(position.y*6.-t*4.)*sin(position.z*8.+t*3.);
            gl_Position=projectionMatrix*modelViewMatrix*vec4(position*(1.+w*.18),1.); }`,
          fragmentShader: `uniform float t; uniform vec3 c; varying vec3 n; varying vec3 q; void main(){
            float rim=pow(1.-abs(n.z),2.); float vein=pow(abs(sin(q.x*9.+sin(q.y*7.+t*3.)*2.+t)),12.);
            gl_FragColor=vec4(c*(rim*1.8+vein+.25), rim+vein*.7+.2); }`,
        });

      const spheres = [0, 1].map(() => {
        const m = add(new THREE.Mesh(new THREE.IcosahedronGeometry(1, 5), glowMat(0xff7a18)));
        m.add(new THREE.Mesh(new THREE.IcosahedronGeometry(0.45, 2), new THREE.MeshBasicMaterial({ color: 0xfff2cc })));
        return m;
      });
      const dark = add(new THREE.Mesh(new THREE.IcosahedronGeometry(1.5, 5), glowMat(0x8a2cff)));

      const gem = new THREE.MeshPhysicalMaterial({
        color: 0x9fd8ff,
        emissive: 0x1d5cff,
        emissiveIntensity: 0.6,
        roughness: 0.05,
        metalness: 0.2,
        clearcoat: 1,
        transparent: true,
        opacity: 0.75,
        flatShading: true,
      });
      const gems = [0, 1].map(() => add(new THREE.InstancedMesh(new THREE.OctahedronGeometry(1), gem, 9)));
      const dummy = new THREE.Object3D();

      const N = 14000;
      const seed = new Float32Array(N * 3).map(() => Math.random());
      const fg = new THREE.BufferGeometry();
      fg.setAttribute("position", new THREE.BufferAttribute(seed, 3));
      const field = add(
        new THREE.Points(
          fg,
          new THREE.ShaderMaterial({
            transparent: true,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
            uniforms: { t: { value: 0 } },
            vertexShader: `uniform float t; varying float k; void main(){ k=position.z;
              float a=position.x*6.283+t*(.4+position.z), b=acos(2.*position.y-1.), r=.75+.25*sin(t*2.+position.z*30.);
              vec3 p=vec3(sin(b)*cos(a), cos(b)*.55, sin(b)*sin(a))*r;
              gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); gl_PointSize=1.5+position.z*2.; }`,
            fragmentShader: `varying float k; void main(){ gl_FragColor=vec4(mix(vec3(1.,.45,.05),vec3(.3,.6,1.),k),.7); }`,
          })
        )
      );
      field.frustumCulled = false;

      const rod = new THREE.CylinderGeometry(1, 1, 1, 12, 1, true);
      const upVec = new THREE.Vector3(0, 1, 0);
      const beams = [0, 1, 2].map(() => add(new THREE.Mesh(rod, glowMat(0x4fc8ff))));
      const placeBeam = (
        m: THREE.Mesh,
        a: { x: number; y: number },
        b: { x: number; y: number },
        w: number
      ) => {
        const p = new THREE.Vector3(a.x - this.W / 2, this.H / 2 - a.y, 0);
        const dir = new THREE.Vector3(b.x - this.W / 2, this.H / 2 - b.y, 0).sub(p);
        m.visible = true;
        m.position.copy(p).addScaledVector(dir, 0.5);
        m.scale.set(w, dir.length(), w);
        m.quaternion.setFromUnitVectors(upVec, dir.normalize());
      };

      const M = 260;
      const debris = add(new THREE.InstancedMesh(new THREE.TetrahedronGeometry(1), metal(0xff8a20), M));
      const bits = Array.from({ length: M }, () => ({
        p: new THREE.Vector3(),
        v: new THREE.Vector3(),
        life: 0,
      }));
      const explode = (p: { x: number; y: number }) => {
        const o = new THREE.Vector3(p.x - this.W / 2, this.H / 2 - p.y, 0);
        for (const b of bits) {
          b.p.copy(o);
          b.v.randomDirection().multiplyScalar(rand(250, 1200));
          b.life = rand(0.6, 1.6);
        }
        this.waves.push({ x: p.x, y: p.y, r: 30, life: 1 });
        this.flash = 1;
        this.shake = 35;
        this.thunder(1.3);
      };

      let gaps: Array<{ t: number; gap: number }> = [];
      let boomAt = 0;

      const ghosts = [0, 1].map(() => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(21 * 2 * 3), 3));
        const l = add(
          new THREE.LineSegments(
            g,
            new THREE.LineBasicMaterial({ color: 0x66e0ff, transparent: true, blending: THREE.AdditiveBlending })
          )
        );
        l.add(
          new THREE.Points(
            g,
            new THREE.PointsMaterial({ color: 0xbff4ff, size: 9, blending: THREE.AdditiveBlending, transparent: true })
          )
        );
        l.frustumCulled = false;
        l.children[0].frustumCulled = false;
        return l;
      });
      const boneIdx = [
        0, 1, 1, 2, 2, 3, 3, 4, 0, 5, 5, 6, 6, 7, 7, 8, 5, 9, 9, 10, 10, 11, 11, 12,
        9, 13, 13, 14, 14, 15, 15, 16, 13, 17, 17, 18, 18, 19, 19, 20, 0, 17,
      ];

      let clock = 0;

      const resize = (w: number, h: number) => {
        const safeW = Math.max(1, w);
        const safeH = Math.max(1, h);
        camDist = safeH / 2 / Math.tan(Math.PI / 8);
        cam.aspect = safeW / safeH;
        cam.far = Math.max(5000, camDist * 6);
        cam.position.z = camDist;
        cam.updateProjectionMatrix();
        const q = this.qualityManager.getPreset().level;
        const pr = q === "low" ? 0.65 : q === "high" ? 1 : 0.85;
        renderer.setPixelRatio(pr);
        renderer.setSize(safeW, safeH, false);
        fg.setDrawRange(0, Math.floor(N * (q === "low" ? 0.45 : q === "medium" ? 0.75 : 1)));
      };

      const draw = (t: number, dt: number) => {
        const now = performance.now();
        clock += dt * (now - this.rewindAt < 150 ? 0.12 : 1);
        scene.traverse((o) => {
          const mat = (o as THREE.Mesh).material as THREE.ShaderMaterial | undefined;
          if (mat?.uniforms?.t) mat.uniforms.t.value = clock;
        });

        spheres.forEach((m, i) => {
          const h = this.tracks[i];
          m.visible = h?.gesture === "fist" && this.combo !== "fist+open";
          if (!m.visible || !h) return;
          at(m, h.palm.x, h.palm.y, 60);
          m.scale.setScalar(h.size * (1.1 - 0.55 * Math.min(1, (now - h.since) / 1000)));
          m.rotation.set(clock, clock * 1.7, 0);
        });

        dark.visible = !!this.hole;
        if (this.hole) {
          at(dark, this.hole.x, this.hole.y);
          dark.scale.setScalar(this.hole.r);
          dark.rotation.y = -clock;
        }

        gems.forEach((g, i) => {
          const h = this.tracks[i];
          g.visible = !!h && h.power > 0.2;
          if (!g.visible || !h) return;
          const roll = Math.atan2(h.pts[9].y - h.pts[0].y, h.pts[9].x - h.pts[0].x) * 3;
          for (let k = 0; k < 9; k++) {
            const a = (k * TAU) / 9 + roll + clock * 0.6;
            const R3 = h.size * 2.3 * h.power;
            at(dummy, h.palm.x + Math.cos(a) * R3, h.palm.y + Math.sin(a) * R3 * 0.65, Math.sin(a) * R3);
            dummy.rotation.set(a, clock * 2 + k, 0);
            dummy.scale.set(h.size * 0.1, h.size * 0.28, h.size * 0.1);
            dummy.updateMatrix();
            g.setMatrixAt(k, dummy.matrix);
          }
          g.instanceMatrix.needsUpdate = true;
        });

        const two = this.combo === "open+open" && this.tracks.length === 2;
        field.visible = two;
        if (two) {
          const [a, b] = this.tracks.map((h) => h.palm);
          const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
          const gap = Math.hypot(a.x - b.x, a.y - b.y);
          at(field, mid.x, mid.y);
          field.scale.setScalar(gap * 0.55);
          field.rotation.z = Math.atan2(a.y - b.y, b.x - a.x);
          gaps = gaps.filter((g) => t - g.t < 0.35);
          gaps.push({ t, gap });
          if (gap < gaps[0].gap * 0.6 && t - boomAt > 1.5) {
            boomAt = t;
            explode(mid);
          }
        } else {
          gaps = [];
        }

        beams.forEach((m) => {
          m.visible = false;
        });
        this.tracks.forEach((h, i) => {
          if (h.gesture !== "point" || this.combo === "open+point" || i > 1) return;
          const tip = h.pts[8];
          const base = h.pts[5];
          const dx = tip.x - base.x;
          const dy = tip.y - base.y;
          const l = Math.hypot(dx, dy) || 1;
          const old = h.trail.length >= 8 ? h.trail[h.trail.length - 8] : null;
          if (old && Math.hypot(tip.x - old.x, tip.y - old.y) < this.H * 0.03) {
            placeBeam(beams[i], tip, { x: tip.x + (dx / l) * this.W, y: tip.y + (dy / l) * this.W }, 5 + Math.sin(t * 40) * 2);
          }
        });
        if (this.combo === "point+point" && this.tracks.length >= 2) {
          placeBeam(beams[2], this.tracks[0].pts[8], this.tracks[1].pts[8], 14 + Math.sin(t * 30) * 4);
        }

        let n = 0;
        for (const b of bits) {
          if (b.life > 0) {
            b.life -= dt;
            b.p.addScaledVector(b.v, dt);
            b.v.multiplyScalar(0.96);
          }
          dummy.position.copy(b.p);
          dummy.rotation.set(b.life * 9, b.life * 7, 0);
          dummy.scale.setScalar(b.life > 0 ? 9 * b.life : 0);
          dummy.updateMatrix();
          debris.setMatrixAt(n++, dummy.matrix);
        }
        debris.visible = bits.some((b) => b.life > 0);
        debris.instanceMatrix.needsUpdate = true;

        ghosts.forEach((l, i) => {
          const h = this.tracks[i];
          l.visible = this.combo === "mirror+mirror" && !!h;
          if (!l.visible || !h) return;
          const a = l.geometry.attributes.position as THREE.BufferAttribute;
          const side = h.palm.x < this.W / 2 ? 1 : -1;
          boneIdx.forEach((j, k) => {
            const p = h.pts[j];
            a.setXYZ(k, p.x - this.W / 2 + side * this.W * 0.18, this.H / 2 - p.y + 60 + Math.sin(t * 3) * 12, -p.z);
          });
          a.needsUpdate = true;
        });

        shields.forEach((g, i) => {
          const h = this.tracks[i];
          g.visible = !!h && h.power > 0;
          if (!g.visible || !h) return;
          at(g, h.palm.x, h.palm.y);
          g.scale.setScalar(h.size * 1.5 * h.power);
          const x = v3(h.e2);
          const y = v3(h.e1);
          const z = new THREE.Vector3().crossVectors(x, y).normalize();
          g.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
          (g.userData.rings as THREE.Mesh[]).forEach((r, k) =>
            r.rotation.set(Math.sin(t * (1.3 + k * 0.4) + k) * 0.7, t * (1 + k * 0.6), 0)
          );
          (g.userData.core as THREE.Object3D).rotation.set(t, t * 1.4, 0);
        });

        const gates = this.placed.filter((p) => p.type === "portal").slice(-4);
        tunnels.forEach((pts, i) => {
          const p = gates[i];
          pts.visible = !!p;
          if (!p) return;
          const a = pts.geometry.attributes.position as THREE.BufferAttribute;
          for (let k = 0; k < a.count; k++) {
            const z = -(((((k * 7.31 - t * 500) % 1600) + 1600) % 1600));
            const f = (camDist - z) / camDist;
            const ang = k * 2.39 - z * 0.004 + t;
            const rad = p.r * p.grow * (0.3 + 0.65 * ((k * 0.618) % 1));
            a.setXYZ(k, (p.x - this.W / 2) * f + Math.cos(ang) * rad, (this.H / 2 - p.y) * f + Math.sin(ang) * rad, z);
          }
          a.needsUpdate = true;
        });

        this.galaxy = Math.max(0, Math.min(1, this.galaxy + (this.combo === "open+point" ? dt : -dt * 1.5)));
        const tipHand = this.tracks.find((h) => h.gesture === "point");
        if (this.combo === "open+point" && tipHand) this.galaxyAt = tipHand.pts[8];
        stars.visible = this.galaxy > 0;
        if (stars.visible) {
          at(stars, this.galaxyAt.x, this.galaxyAt.y - this.H * 0.12);
          stars.scale.setScalar(this.H * 0.35 * this.galaxy + 1);
          stars.rotation.set(0.55, t * 0.6, 0.2);
        }

        orbs.forEach((g, i) => {
          const o = this.duel?.orbs[i];
          g.visible = !!o;
          if (!o) return;
          at(g, o.x, o.y);
          g.scale.setScalar(this.H * (0.02 + 0.07 * (1 - o.z)));
          g.rotation.set(t * 2 + i, t * 3, 0);
          g.children[1].rotation.set(-t * 3, t, 0);
        });

        renderer.render(scene, cam);
      };

      const dispose = () => {
        scene.traverse((o) => {
          const mesh = o as THREE.Mesh;
          mesh.geometry?.dispose();
          const mat = mesh.material;
          if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
          else mat?.dispose();
        });
        renderer.dispose();
      };

      return { canvas: glCanvas, draw, resize, dispose };
    } catch {
      return null;
    }
  }

  private renderFrame(video: HTMLVideoElement, canvas: HTMLCanvasElement, now: number): void {
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameMs) / 1000));
    this.lastFrameMs = now;
    const t = now / 1000;
    const instFps = 1 / dt;
    this.smoothFps = this.smoothFps ? this.smoothFps * 0.9 + instFps * 0.1 : instFps;
    this.recommendedQuality = this.qualityManager.evaluateAdaptiveHint(this.smoothFps);

    const targetW = canvas.clientWidth || video.videoWidth || 1280;
    const targetH = canvas.clientHeight || video.videoHeight || 720;
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
      this.W = targetW;
      this.H = targetH;
      this.threeLayer?.resize(targetW, targetH);
    }
    this.W = canvas.width;
    this.H = canvas.height;
    this.ensureOffscreenCanvases(this.W, this.H);

    const main = canvas.getContext("2d");
    const fxc = this.fxCanvas?.getContext("2d");
    const gc = this.glowCanvas?.getContext("2d");
    const mc = this.mirCanvas?.getContext("2d");
    if (!main || !fxc || !gc || !mc) return;

    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    const s = Math.max(this.W / vw, this.H / vh);
    const dw = vw * s;
    const dh = vh * s;
    const ox = (this.W - dw) / 2;
    const oy = (this.H - dh) / 2;

    // 1. Hand landmark detection (local-first GestureRecognizer, downscaled & throttled)
    const recognizer = visionManager.getGestureRecognizer();
    const segPromise = visionManager.getImageSegmenter();

    void recognizer.then((rec) => {
      if (!rec || !this.running) return;
      if (
        video.readyState >= 2 &&
        video.currentTime !== this.lastVideoTime &&
        now - this.lastInferMs >= MIN_INFER_INTERVAL_MS
      ) {
        this.lastVideoTime = video.currentTime;
        this.lastInferMs = now;
        try {
          let inferSource: HTMLVideoElement | HTMLCanvasElement = video;
          if (vw > INFER_MAX_WIDTH && this.inferCanvas) {
            const iw = INFER_MAX_WIDTH;
            const ih = Math.max(180, Math.round((vh / vw) * INFER_MAX_WIDTH));
            if (this.inferCanvas.width !== iw || this.inferCanvas.height !== ih) {
              this.inferCanvas.width = iw;
              this.inferCanvas.height = ih;
            }
            const ictx = this.inferCanvas.getContext("2d");
            if (ictx) {
              ictx.drawImage(video, 0, 0, iw, ih);
              inferSource = this.inferCanvas;
            }
          }
          const res = rec.recognizeForVideo(inferSource, visionManager.nextGestureTimestamp(now));
          this.updateTracks((res.landmarks || []) as Vec3[][], ox, oy, dw, dh, now);
          this.lastTrackingError = null;
        } catch (err) {
          this.lastTrackingError = err instanceof Error ? err.message : "Hand tracking frame skipped";
        }
      }
    });

    const nextCombo = this.tracks.map((h) => h.gesture).sort().join("+");
    if (
      nextCombo !== this.combo &&
      ["peace+peace", "point+point", "fist+open", "open+point"].includes(nextCombo)
    ) {
      this.sound(150, 900, 0.7);
    }
    this.combo = nextCombo;

    // 2. Render camera base + Time Stone Rewind + Mirror Dimension + Selfie Clones
    main.clearRect(0, 0, this.W, this.H);
    const back = now - this.rewindAt < 120 && this.past.length > 1;
    main.save();
    main.translate(rand(-this.shake, this.shake), rand(-this.shake, this.shake));
    this.shake *= 0.88;

    if (video.readyState >= 2) {
      main.save();
      if (this.mirrored) {
        main.translate(this.W, 0);
        main.scale(-1, 1);
      }
      if (back) {
        if (now - this.lastPastMs > 50 && this.past.length > 2) {
          this.past.pop();
          this.lastPastMs = now;
        }
        const frameBuf = this.past[this.past.length - 1];
        main.drawImage(frameBuf, ox, oy, dw, dh);
      } else {
        main.drawImage(video, ox, oy, dw, dh);
      }
      main.restore();

      if (!back && now - this.lastPastMs > 66) {
        const c =
          this.past.length >= 90
            ? this.past.shift()!
            : Object.assign(document.createElement("canvas"), {
                width: 480,
                height: Math.max(180, ((480 * vh) / vw) | 0),
              });
        c.getContext("2d")?.drawImage(video, 0, 0, c.width, c.height);
        this.past.push(c);
        this.lastPastMs = now;
      }
    }

    if (this.mirrorAmt > 0 && this.mirCanvas) {
      mc.clearRect(0, 0, this.W, this.H);
      mc.drawImage(canvas, 0, 0);
      const big = Math.hypot(this.W, this.H) / 2;
      for (let i = 0; i < 12; i++) {
        main.save();
        main.translate(this.W / 2, this.H / 2);
        main.beginPath();
        main.moveTo(0, 0);
        main.arc(0, 0, big * 1.2, (i * TAU) / 12, ((i + 1) * TAU) / 12);
        main.clip();
        main.rotate(Math.sin(t * 0.7) * 0.25 * this.mirrorAmt * (i % 2 ? 1 : -1));
        const sc = 1 + 0.18 * this.mirrorAmt * (i % 3);
        main.scale(sc, sc);
        main.drawImage(this.mirCanvas, -this.W / 2, -this.H / 2);
        main.restore();
        main.strokeStyle = `rgba(190,220,255,${this.mirrorAmt * 0.5})`;
        main.beginPath();
        main.moveTo(this.W / 2, this.H / 2);
        main.lineTo(this.W / 2 + Math.cos((i * TAU) / 12) * big, this.H / 2 + Math.sin((i * TAU) / 12) * big);
        main.stroke();
      }
      this.mirrorAmt = Math.max(0, this.mirrorAmt - dt * 1.2);
    }

    if (this.combo === "peace+peace" || this.clones > 0) {
      void segPromise.then((seg) => {
        if (seg && this.running) this.drawClones(main, video, ox, oy, dw, dh, t, dt, seg);
      });
    }

    // Sanctum moody aura & radial vignette
    main.fillStyle = back ? "#00ff7822" : "#0a00183a";
    main.fillRect(-30, -30, this.W + 60, this.H + 60);

    main.globalCompositeOperation = "lighter";
    for (const p of [
      ...this.tracks.filter((h) => h.power > 0 || h.gesture === "whip").map((h) => h.palm),
      ...this.placed,
    ]) {
      const rad = this.H * 0.52;
      const g = main.createRadialGradient(p.x, p.y, 0, p.x, p.y, rad);
      g.addColorStop(0, "rgba(255,130,20,.07)");
      g.addColorStop(1, "rgba(255,90,0,0)");
      main.fillStyle = g;
      main.fillRect(p.x - rad, p.y - rad, rad * 2, rad * 2);
    }
    main.globalCompositeOperation = "source-over";
    const vig = main.createRadialGradient(this.W / 2, this.H / 2, this.H * 0.35, this.W / 2, this.H / 2, this.W * 0.65);
    vig.addColorStop(0, "#0000");
    vig.addColorStop(1, "#05000fb8");
    main.fillStyle = vig;
    main.fillRect(0, 0, this.W, this.H);

    if (Math.random() < 0.28) {
      this.spark(rand(0, this.W), this.H, rand(-30, 30), rand(-650, -350), rand(1, 2));
    }

    // 3. Draw 2D Spell FX onto fxCanvas, blur into glowCanvas, composite with bloom
    fxc.clearRect(0, 0, this.W, this.H);
    fxc.globalCompositeOperation = "lighter";

    for (const p of this.placed) {
      p.grow = Math.min(1, p.grow + dt * 1.8);
      if (p.type === "portal") this.drawPortal(fxc, p, t, dt);
      else this.drawSeal(fxc, p.x, p.y, p.r * p.grow, t);
    }

    const busy = ["peace+peace", "point+point", "fist+open", "open+point"].includes(this.combo);
    for (const h of this.tracks) {
      if (busy) {
        h.since = now;
        h.trail = [];
        h.power = 0;
      } else {
        this.runHandSpells(fxc, h, t, dt, now);
      }
    }

    this.runBattleAndFlies(fxc, t, dt);
    this.runDuel(fxc, t, dt);

    const arcs = this.tracks.filter((h) => h.gesture === "open").length === 2;
    if (arcs && (!this.striking || now - this.lastStrikeAt > rand(900, 2200))) {
      this.thunder(this.striking ? 0.5 : 1);
      this.lastStrikeAt = now;
      this.flash = 0.35;
    }
    this.striking = arcs;

    if (this.hums && this.audioCtx && this.audioEnabled) {
      const humTargets = [
        this.tracks.some((h) => h.power > 0.5),
        this.placed.some((p) => p.type === "portal"),
        !!this.hole,
        arcs,
      ];
      const humVols = [0.22, 0.32, 0.55, 0.65];
      humTargets.forEach((on, i) => {
        try {
          this.hums![i].gain.setTargetAtTime(on ? humVols[i] : 0, this.audioCtx!.currentTime, 0.08);
        } catch {
          // Ignore
        }
      });
    }

    const openHands = this.tracks.filter((h) => h.gesture === "open");
    if (openHands.length === 2) {
      const [p, q] = openHands.map((h) => h.palm);
      const x = (p.x + q.x) / 2;
      const y = (p.y + q.y) / 2;
      const d = Math.hypot(p.x - q.x, p.y - q.y);
      this.drawBolt(fxc, p, q);
      this.drawBolt(fxc, p, q);
      this.drawSeal(fxc, x, y, d * 0.18, t * 4);
    }

    const pin = this.tracks.filter((h) => h.gesture === "pinch");
    const grabbed = pin.map((h) => h.grab).find(Boolean);
    if (pin.length === 2 && grabbed) {
      grabbed.r = Math.max(
        40,
        Math.min(this.H * 0.7, Math.hypot(pin[0].palm.x - pin[1].palm.x, pin[0].palm.y - pin[1].palm.y) * 0.5)
      );
    }

    this.waves = this.waves.filter((w) => (w.life -= dt * 1.4) > 0);
    for (const w of this.waves) {
      w.r += dt * this.H * 1.8;
      this.drawSeal(fxc, w.x, w.y, w.r, t * 3, w.life);
      fxc.lineWidth = Math.max(1, 30 * w.life);
      fxc.strokeStyle = `rgba(255,170,60,${w.life})`;
      fxc.beginPath();
      fxc.arc(w.x, w.y, w.r, 0, TAU);
      fxc.stroke();
    }

    fxc.lineWidth = 2;
    this.sparks = this.sparks.filter((s) => (s.life -= dt) > 0);
    for (const s of this.sparks) {
      s.vy += 350 * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      fxc.strokeStyle = `rgba(255,${(120 + (120 * s.life) / s.max) | 0},40,${s.life / s.max})`;
      fxc.beginPath();
      fxc.moveTo(s.x, s.y);
      fxc.lineTo(s.x - s.vx * 0.03, s.y - s.vy * 0.03);
      fxc.stroke();
    }

    if (this.glowCanvas && this.fxCanvas) {
      gc.clearRect(0, 0, this.glowCanvas.width, this.glowCanvas.height);
      gc.filter = "blur(5px)";
      gc.drawImage(this.fxCanvas, 0, 0, this.glowCanvas.width, this.glowCanvas.height);
      main.drawImage(this.fxCanvas, 0, 0);
      main.globalCompositeOperation = "lighter";
      main.globalAlpha = 0.3;
      main.drawImage(this.glowCanvas, 0, 0, this.W, this.H);
      main.globalAlpha = 1;
    }

    if (this.flash) {
      main.fillStyle =
        this.flash > 0 ? `rgba(255,210,140,${this.flash * 0.6})` : `rgba(200,0,40,${-this.flash * 0.5})`;
      main.fillRect(0, 0, this.W, this.H);
      this.flash = Math.abs(this.flash) < 0.05 ? 0 : this.flash * 0.85;
    }

    if (this.threeLayer) {
      this.threeLayer.draw(t, dt);
      main.globalCompositeOperation = "source-over";
      main.drawImage(this.threeLayer.canvas, 0, 0, this.W, this.H);
    }
    main.restore();

    if (now - this.lastEmitMs >= 110) {
      this.emitSnapshot(false, now);
    }
  }

  private emitSnapshot(force = false, now = performance.now()): void {
    if (!force && now - this.lastEmitMs < 100) return;
    this.lastEmitMs = now;
    const primary = this.tracks[0];
    const g = primary?.gesture ?? "none";
    const scState = this.spellController.getState();
    const spell = scState.enabled
      ? mapSanctumToLegacySpell(g, this.combo) !== "none"
        ? mapSanctumToLegacySpell(g, this.combo)
        : scState.activeSpell
      : "none";

    this.lastSnapshot = {
      enabled: scState.enabled,
      activeSpell: spell,
      element: scState.element,
      quality: this.qualityManager.getPreset().level,
      intensity: scState.intensity,
      gesture: mapSanctumToLegacyGesture(g),
      gesturePhase: g !== "none" ? "ACTIVE" : "IDLE",
      gestureConfidence: this.tracks.length > 0 ? 0.92 : 0,
      handedness:
        this.tracks.length >= 2 ? "both" : this.tracks.length === 1 ? "right" : "unknown",
      handsDetected: this.tracks.length,
      trackingError: this.lastTrackingError,
      chargeLevel: primary?.gesture === "fist" ? Math.min(1, (now - primary.since) / 1000) : primary?.power ?? 0,
      portalScale: 1,
      rotationRad: 0,
      particleCount: this.sparks.length + this.flies.length,
      fps: this.running ? Math.round(this.smoothFps) : 0,
      recommendedQuality: this.recommendedQuality,
      gestureLocked: this.gestureLocked,
      shakeAmount: this.shake,
      webgpuSupported: detectWebGPUSupport(),
      sanctumGesture: g,
      comboLabel: this.combo,
      placedCount: this.placed.length,
      duelActive: !!this.duel,
      duelHp: this.duel?.hp ?? 5,
      duelScore: this.duel?.score ?? 0,
      audioEnabled: this.audioEnabled,
    };

    for (const listener of this.listeners) {
      listener(this.lastSnapshot);
    }
  }
}

export { SPELL_REGISTRY };
