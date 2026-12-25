import { describe, expect, it } from "vitest";
import {
  CATS_CRADLE_LINKS,
  computeAirStringPitch,
  resolveXRayPresetLayers,
  scribbleFreq,
  scribbleNoteName,
  scribbleSemi,
} from "../features/creative-studio";
import { MysticEngine } from "../features/mystic-vfx";

describe("Creative Studio — Air Strings", () => {
  it("computes higher Karplus-Strong pitches for shorter strings", () => {
    const shortFreq = computeAirStringPitch(90, 1280);
    const longFreq = computeAirStringPitch(1024, 1280);
    expect(shortFreq).toBeGreaterThan(longFreq);
    expect(longFreq).toBeCloseTo(130.81, 1);
  });
});

describe("Creative Studio — Air Scribbles", () => {
  it("maps 3-octave C major pentatonic scale accurately from C3 upward", () => {
    expect(scribbleSemi(0)).toBe(0);
    expect(scribbleNoteName(0)).toBe("C3");
    expect(scribbleFreq(0)).toBeCloseTo(130.81, 2);

    expect(scribbleSemi(5)).toBe(12);
    expect(scribbleNoteName(5)).toBe("C4");
    expect(scribbleFreq(5)).toBeCloseTo(261.62, 1);

    expect(scribbleNoteName(14)).toBe("A5");
  });
});

describe("Creative Studio — Cat's Cradle", () => {
  it("defines 13 inter-finger neon cradle links across all 5 fingertips", () => {
    expect(CATS_CRADLE_LINKS).toHaveLength(13);
    expect(CATS_CRADLE_LINKS.some(([a, b]) => a === 0 && b === 0)).toBe(true);
    expect(CATS_CRADLE_LINKS.some(([a, b]) => a === 4 && b === 3)).toBe(true);
  });
});

describe("Creative Studio — X-Ray Mirror", () => {
  it("resolves anatomy presets without mutating other layer sets", () => {
    const skull = resolveXRayPresetLayers("skull");
    expect(skull).toEqual({
      skull: true,
      brain: false,
      muscles: false,
      eyes: true,
      outline: true,
      hands: false,
      labels: true,
    });

    const brain = resolveXRayPresetLayers("brain");
    expect(brain.brain).toBe(true);
    expect(brain.skull).toBe(false);
    expect(brain.outline).toBe(true);

    const muscles = resolveXRayPresetLayers("muscles");
    expect(muscles.muscles).toBe(true);
    expect(muscles.skull).toBe(false);

    const all = resolveXRayPresetLayers("all");
    expect(Object.values(all).every(Boolean)).toBe(true);
  });
});

describe("Sanctum MysticEngine lifecycle & API compatibility", () => {
  it("initializes cleanly, tracks element/spell/duel state, and disposes safely", () => {
    const engine = new MysticEngine();
    expect(engine.getSnapshot().enabled).toBe(false);
    engine.setEnabled(true);
    engine.setElement("fire");
    engine.castSpell("portal");
    const snap = engine.getSnapshot();
    expect(snap.enabled).toBe(true);
    expect(snap.element).toBe("fire");
    expect(snap.placedCount).toBe(1);

    engine.startDuel();
    expect(engine.getSnapshot().duelActive).toBe(true);

    engine.clearPlaced();
    expect(engine.getSnapshot().placedCount).toBe(0);

    engine.dispose();
  });
});
