// Every key visual number of the HUD in one table. Layers read dial(key) each frame.
export interface DialDef {
  key: string;
  group: string;
  label: string;
  min: number;
  max: number;
  step: number;
  def: number;
}

export const DIALS: DialDef[] = [
  { key: "lines.count", group: "Centre lines", label: "How many lines", min: 2, max: 28, step: 1, def: 9 },
  { key: "lines.width", group: "Centre lines", label: "Line thickness (px)", min: 0.5, max: 4, step: 0.1, def: 1.4 },
  { key: "lines.glow", group: "Centre lines", label: "Line brightness", min: 0, max: 2.5, step: 0.05, def: 2.5 },
  { key: "lines.glowVar", group: "Centre lines", label: "Bright and dark stretches", min: 0, max: 1, step: 0.05, def: 1 },
  { key: "lines.hot", group: "Centre lines", label: "White hot spots", min: 0, max: 2.5, step: 0.05, def: 1.6 },
  { key: "lines.gold", group: "Centre lines", label: "Share of warm gold lines", min: 0, max: 0.6, step: 0.05, def: 0.6 },
  { key: "lines.rMin", group: "Centre lines", label: "Closest orbit (ring = 1)", min: 0.85, max: 1.6, step: 0.05, def: 0.95 },
  { key: "lines.rMax", group: "Centre lines", label: "Farthest orbit (ring = 1)", min: 1.2, max: 3.2, step: 0.05, def: 2.05 },
  { key: "lines.stretch", group: "Centre lines", label: "Oval stretch", min: 0, max: 1, step: 0.05, def: 0 },
  { key: "lines.chaos", group: "Centre lines", label: "Chaos of the shape", min: 0, max: 1, step: 0.05, def: 0.6 },
  { key: "lines.tilt", group: "Centre lines", label: "Tilt of the orbits (deg)", min: 0, max: 75, step: 1, def: 22 },
  { key: "lines.speed", group: "Centre lines", label: "Speed of the movement", min: 0, max: 3, step: 0.05, def: 3 },
  { key: "lines.cross", group: "Centre lines", label: "How deep lines cross the ring", min: 0.55, max: 1, step: 0.01, def: 0.86 },
  { key: "lines.follow", group: "Centre lines", label: "How softly they follow the ring size", min: 0.3, max: 6, step: 0.1, def: 2.9 },
  { key: "smoke.amount", group: "Smoke", label: "Smoke strength", min: 0, max: 2, step: 0.05, def: 0.95 },
  { key: "smoke.width", group: "Smoke", label: "Smoke width (ring = 1)", min: 0.04, max: 0.6, step: 0.01, def: 0.27 },
  { key: "dust.amount", group: "Star dust", label: "Grains per line", min: 0, max: 40, step: 1, def: 15 },
  { key: "dust.size", group: "Star dust", label: "Grain size", min: 0.4, max: 3, step: 0.05, def: 1.05 },
  { key: "dust.bright", group: "Star dust", label: "Grain brightness", min: 0, max: 2.5, step: 0.05, def: 2.5 },
  { key: "dust.spread", group: "Star dust", label: "How far grains sit from the line", min: 0, max: 0.5, step: 0.01, def: 0.5 },
  { key: "ring.diameter", group: "Ring and centre light", label: "Ring diameter (px)", min: 220, max: 420, step: 2, def: 310 },
  { key: "ring.neon", group: "Ring and centre light", label: "White neon on the ring", min: 0, max: 2.5, step: 0.05, def: 0.1 },
  { key: "ring.neonWidth", group: "Ring and centre light", label: "Neon thickness (px)", min: 0.6, max: 5, step: 0.1, def: 1.8 },
  { key: "ring.spill", group: "Ring and centre light", label: "Violet glow outside the ring", min: 0, max: 3, step: 0.05, def: 1.65 },
  { key: "light.bright", group: "Ring and centre light", label: "Centre light brightness", min: 0, max: 2.5, step: 0.05, def: 2 },
  { key: "light.size", group: "Ring and centre light", label: "Centre light size", min: 0.6, max: 3, step: 0.05, def: 2.2 },
  { key: "ring.listenWaves", group: "Ring and centre light", label: "Bright expanding circles while listening (0 off, 1 on)", min: 0, max: 1, step: 1, def: 1 },
  { key: "voice.ring", group: "Voice response", label: "Ring flare per syllable", min: 0, max: 2.5, step: 0.05, def: 2 },
  { key: "voice.lines", group: "Voice response", label: "Lines react to voice", min: 0, max: 2.5, step: 0.05, def: 1.95 },
  { key: "waves.opacity", group: "Far waves", label: "Far waves strength", min: 0, max: 1, step: 0.01, def: 0.36 },
  { key: "waves.width", group: "Far waves", label: "Far waves width", min: 0.2, max: 3, step: 0.05, def: 1.6 },
  { key: "waves.speed", group: "Far waves", label: "Far waves speed", min: 0, max: 3, step: 0.05, def: 3 },
  { key: "motes.opacity", group: "Floating particles", label: "Particle brightness", min: 0, max: 2, step: 0.05, def: 2 },
  { key: "motes.size", group: "Floating particles", label: "Particle size", min: 0.4, max: 3, step: 0.05, def: 1 },
  { key: "field.alpha", group: "Background", label: "Background field strength", min: 0, max: 1, step: 0.01, def: 1 },
  { key: "field.near", group: "Background", label: "Background haze near the ring", min: 0, max: 3, step: 0.05, def: 1.45 },
  { key: "field.spread", group: "Background", label: "Fog across the whole screen", min: 0, max: 1, step: 0.01, def: 0 },
];

export const MAX_LINES = 28;
export const MAX_GRAINS = 40;

const STORE_KEY = "jarvis_hud_dial_v1";
const byKey = new Map<string, DialDef>(DIALS.map((d) => [d.key, d]));
const values: Record<string, number> = {};
for (const d of DIALS) values[d.key] = d.def;
const listeners = new Set<(v: number) => void>();
let version = 0;

function clampTo(d: DialDef, v: number | string): number {
  let n = Number(v);
  if (!Number.isFinite(n)) n = d.def;
  n = Math.min(d.max, Math.max(d.min, n));
  return +(Math.round(n / d.step) * d.step).toFixed(6);
}

function load(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}") as Record<string, number>;
    for (const k of Object.keys(saved)) {
      const d = byKey.get(k);
      if (d) values[k] = clampTo(d, saved[k]);
    }
  } catch {
    // Ignore storage errors
  }
}

function save(): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORE_KEY, JSON.stringify(changedDials()));
    }
  } catch {
    // Ignore storage errors
  }
}

function push(): void {
  version++;
  for (const fn of listeners) {
    try {
      fn(version);
    } catch {
      // Ignore listener errors
    }
  }
}

export function dial(key: string): number {
  const v = values[key];
  if (v === undefined) throw new Error(`miraDial: no such dial "${key}"`);
  return v;
}

export function setDial(key: string, v: number | string): number {
  const d = byKey.get(key);
  if (!d) throw new Error(`miraDial: no such dial "${key}"`);
  const n = clampTo(d, v);
  if (n === values[key]) return n;
  values[key] = n;
  save();
  push();
  return n;
}

export function resetDials(group?: string): void {
  for (const d of DIALS) {
    if (group && d.group !== group) continue;
    values[d.key] = d.def;
  }
  save();
  push();
}

export function changedDials(): Record<string, number> {
  const out: Record<string, number> = {};
  for (const d of DIALS) {
    if (Math.abs(values[d.key] - d.def) > 1e-9) {
      out[d.key] = +values[d.key].toFixed(4);
    }
  }
  return out;
}

export function exportDials(): string {
  const all: Record<string, number> = {};
  for (const d of DIALS) all[d.key] = +values[d.key].toFixed(4);
  return `JARVIS HUD dial numbers\nchanged: ${JSON.stringify(changedDials(), null, 1)}\nall: ${JSON.stringify(all)}`;
}

export function importDials(obj: Record<string, number>): number {
  if (!obj || typeof obj !== "object") return 0;
  let n = 0;
  for (const k of Object.keys(obj)) {
    const d = byKey.get(k);
    if (d) {
      values[k] = clampTo(d, obj[k]);
      n++;
    }
  }
  save();
  push();
  return n;
}

export function subscribeDials(fn: (v: number) => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

load();
