import { ElementId, QualityLevel, SpellId } from "../types";
import { ELEMENT_PALETTES, GESTURE_TO_SPELL_MAP, SPELL_REGISTRY } from "./SpellRegistry";
import { MysticGesture } from "../types";

export interface ImpactRipple {
  x: number;
  y: number;
  age: number;
  maxAge: number;
  maxRadius: number;
}

export interface SpellState {
  enabled: boolean;
  activeSpell: SpellId;
  element: ElementId;
  quality: QualityLevel;
  intensity: number;
  chargeLevel: number;
  portalScale: number;
  rotationRad: number;
  blastTimer: number;
  shakeAmount: number;
  ripples: ImpactRipple[];
}

type SpellListener = (state: SpellState) => void;

/**
 * Single authoritative spell controller shared by BOTH hand gestures and JARVIS voice commands.
 */
export class SpellController {
  private state: SpellState = {
    enabled: false,
    activeSpell: "none",
    element: "arcane",
    quality: "medium",
    intensity: 0.9,
    chargeLevel: 0,
    portalScale: 1,
    rotationRad: 0,
    blastTimer: 0,
    shakeAmount: 0,
    ripples: [],
  };

  private listeners = new Set<SpellListener>();

  getState(): Readonly<SpellState> {
    return this.state;
  }

  subscribe(fn: SpellListener): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    for (const fn of this.listeners) {
      fn(this.state);
    }
  }

  setEnabled(enabled: boolean): void {
    if (this.state.enabled === enabled) return;
    this.state = {
      ...this.state,
      enabled,
      ...(enabled && this.state.activeSpell === "none" ? { activeSpell: "mandala" } : {}),
    };
    if (!enabled) {
      this.state.chargeLevel = 0;
      this.state.blastTimer = 0;
      this.state.shakeAmount = 0;
      this.state.ripples = [];
    }
    this.emit();
  }

  castSpell(spell: SpellId): void {
    const valid = spell === "none" || spell in SPELL_REGISTRY;
    if (!valid) return;
    const nextEnabled = spell !== "none" ? true : this.state.enabled;
    this.state = {
      ...this.state,
      enabled: nextEnabled,
      activeSpell: spell,
      chargeLevel: spell === "energy_core" ? Math.max(0.25, this.state.chargeLevel) : 0,
      portalScale: spell === "portal" ? Math.max(0.75, this.state.portalScale) : 1,
    };
    this.emit();
  }

  setElement(element: ElementId): void {
    if (!(element in ELEMENT_PALETTES)) return;
    if (this.state.element === element) return;
    this.state = { ...this.state, element };
    this.emit();
  }

  setQuality(quality: QualityLevel): void {
    if (this.state.quality === quality) return;
    this.state = { ...this.state, quality };
    this.emit();
  }

  setIntensity(intensity: number): void {
    const clamped = Math.min(1.5, Math.max(0.2, intensity));
    if (Math.abs(this.state.intensity - clamped) < 0.001) return;
    this.state = { ...this.state, intensity: clamped };
    this.emit();
  }

  setChargeLevel(level: number): void {
    this.state.chargeLevel = Math.min(1, Math.max(0, level));
  }

  setPortalScale(scale: number): void {
    this.state.portalScale = Math.min(2.2, Math.max(0.45, scale));
  }

  setRotation(rad: number): void {
    this.state.rotationRad = rad;
  }

  applyGestureTrigger(gesture: MysticGesture): SpellId | null {
    const mapped = GESTURE_TO_SPELL_MAP[gesture];
    if (!mapped) return null;
    if (this.state.activeSpell === "carousel" && gesture !== "forward_push") {
      return null;
    }
    this.state = { ...this.state, activeSpell: mapped };
    this.emit();
    return mapped;
  }

  triggerBlast(x: number, y: number): void {
    this.state.blastTimer = 0.55;
    this.state.shakeAmount = 1;
    this.addRipple(x, y, 220);
    this.emit();
  }

  addRipple(x: number, y: number, maxRadius: number = 140): void {
    this.state.ripples.push({
      x,
      y,
      age: 0,
      maxAge: 0.65,
      maxRadius,
    });
    if (this.state.ripples.length > 6) {
      this.state.ripples.shift();
    }
  }

  tick(dt: number): void {
    const safeDt = Math.min(0.05, Math.max(0, dt));
    if (this.state.blastTimer > 0) {
      this.state.blastTimer = Math.max(0, this.state.blastTimer - safeDt);
    }
    if (this.state.shakeAmount > 0) {
      this.state.shakeAmount = Math.max(0, this.state.shakeAmount - safeDt * 3.2);
    }
    if (this.state.ripples.length > 0) {
      const next: ImpactRipple[] = [];
      for (const r of this.state.ripples) {
        r.age += safeDt;
        if (r.age < r.maxAge) next.push(r);
      }
      this.state.ripples = next;
    }
  }

  deactivateAll(): void {
    this.state = {
      ...this.state,
      activeSpell: "none",
      chargeLevel: 0,
      portalScale: 1,
      blastTimer: 0,
      shakeAmount: 0,
      ripples: [],
    };
    this.emit();
  }
}
