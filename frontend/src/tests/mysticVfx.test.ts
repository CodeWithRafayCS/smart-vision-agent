import { describe, expect, it, vi } from "vitest";
import {
  GestureController,
  GestureStateMachine,
  HandLandmark,
  InteractiveObjects,
  ParticleManager,
  QualityManager,
  SpellController,
  SPELL_REGISTRY,
} from "../features/mystic-vfx";

function makeHand(opts: {
  extended?: [boolean, boolean, boolean, boolean];
  pinch?: boolean;
  offsetX?: number;
  offsetY?: number;
  offsetZ?: number;
}): HandLandmark[] {
  const [idxExt, midExt, rngExt, pnkExt] = opts.extended ?? [true, true, true, true];
  const ox = opts.offsetX ?? 0.5;
  const oy = opts.offsetY ?? 0.5;
  const oz = opts.offsetZ ?? 0;

  const lms: HandLandmark[] = Array.from({ length: 21 }, () => ({ x: ox, y: oy, z: oz }));
  // Wrist & MCP knuckles
  lms[0] = { x: ox, y: oy + 0.14, z: oz };
  lms[5] = { x: ox - 0.05, y: oy, z: oz };
  lms[9] = { x: ox, y: oy - 0.01, z: oz };
  lms[13] = { x: ox + 0.04, y: oy, z: oz };
  lms[17] = { x: ox + 0.08, y: oy + 0.02, z: oz };

  // Thumb
  lms[4] = opts.pinch
    ? { x: ox - 0.04, y: oy - 0.06, z: oz }
    : { x: ox - 0.14, y: oy + 0.04, z: oz };

  // PIP + TIP pairs
  const fingerSet: [number, number, boolean, number][] = [
    [6, 8, idxExt, -0.05],
    [10, 12, midExt, 0.0],
    [14, 16, rngExt, 0.04],
    [18, 20, pnkExt, 0.08],
  ];
  for (const [pip, tip, isExt, dx] of fingerSet) {
    lms[pip] = { x: ox + dx, y: oy - 0.05, z: oz };
    lms[tip] = isExt
      ? { x: ox + dx, y: oy - 0.16, z: oz }
      : { x: ox + dx, y: oy + 0.06, z: oz };
  }

  if (opts.pinch) {
    lms[8] = { x: ox - 0.04, y: oy - 0.055, z: oz };
  }

  return lms;
}

describe("ParticleManager (object pooling)", () => {
  it("caps active particles strictly at configured pool capacity", () => {
    const pm = new ParticleManager(32);
    pm.spawnBurst(100, 100, 80, "#fbbf24", 120);
    expect(pm.getActiveCount()).toBe(32);
    expect(pm.getCapacity()).toBe(32);

    pm.update(0.016);
    expect(pm.getActiveCount()).toBeLessThanOrEqual(32);

    pm.clear();
    expect(pm.getActiveCount()).toBe(0);
  });

  it("resizes cleanly and expires particles with clamped dt", () => {
    const pm = new ParticleManager(24);
    pm.setCapacity(48);
    expect(pm.getCapacity()).toBe(48);
    pm.spawnBurst(50, 50, 10, "#38bdf8", 80);
    for (let i = 0; i < 30; i++) {
      pm.update(0.05);
    }
    expect(pm.getActiveCount()).toBe(0);
  });
});

describe("QualityManager", () => {
  it("exposes LOW/MEDIUM/HIGH presets and step-down hint on sustained low FPS", () => {
    const qm = new QualityManager("high");
    expect(qm.getPreset().maxParticles).toBeGreaterThan(200);
    let hint = null;
    for (let i = 0; i < 50; i++) {
      hint = qm.evaluateAdaptiveHint(12) ?? hint;
    }
    expect(hint).toBe("medium");
    qm.setLevel("low");
    expect(qm.getPreset().overlayWidth).toBe(640);
    expect(qm.getPreset().glowPasses).toBe(1);
  });
});

describe("GestureStateMachine", () => {
  it("debounces gestures, locks active spell against brief wobbles, builds fist charge, and recovers", () => {
    const sm = new GestureStateMachine({
      holdFrames: 3,
      switchHoldFrames: 6,
      cooldownMs: 400,
      trackingLossGraceFrames: 3,
    });

    // First 2 frames should not trigger yet
    expect(sm.step("open_palm", 0.9, 100, true).triggered).toBe(false);
    expect(sm.step("open_palm", 0.9, 116, true).triggered).toBe(false);
    const third = sm.step("open_palm", 0.9, 132, true);
    expect(third.triggered).toBe(true);
    expect(third.stableGesture).toBe("open_palm");
    expect(third.phase).toBe("ACTIVE");

    // Low confidence ignored even after cooldown
    expect(sm.step("closed_fist", 0.2, 600, true).stableGesture).toBe("open_palm");

    // Brief 3-frame wobble to closed_fist MUST NOT replace active open_palm!
    for (let i = 0; i < 3; i++) {
      expect(sm.step("closed_fist", 0.92, 620 + i * 30, true).stableGesture).toBe("open_palm");
    }

    // Full sustained 6-frame hold switches cleanly to closed_fist and begins charging
    let charging = sm.step("closed_fist", 0.92, 720, true);
    charging = sm.step("closed_fist", 0.92, 750, true);
    charging = sm.step("closed_fist", 0.92, 780, true);
    expect(charging.stableGesture).toBe("closed_fist");
    expect(charging.phase).toBe("CHARGING");
    expect(charging.chargeLevel).toBeGreaterThan(0);

    // Wait past cooldown, keep charging, then forward push releases blast
    sm.step("closed_fist", 0.92, 1250, true);
    const blast = sm.step("forward_push", 0.92, 1300, true);
    expect(blast.releasedBlast).toBe(true);
    expect(blast.phase).toBe("COOLDOWN");
    expect(blast.chargeLevel).toBe(0);

    // Tracking loss resets cleanly after grace frames
    sm.step("none", 0, 1800, false);
    sm.step("none", 0, 1820, false);
    const lost = sm.step("none", 0, 1840, false);
    expect(lost.trackingLost).toBe(true);
    expect(lost.phase).toBe("IDLE");
  });
});

describe("GestureController", () => {
  it("classifies open palm, closed fist, index point, pinch, and two-hand shield", () => {
    const gc = new GestureController();

    expect(
      gc.classify([makeHand({ extended: [true, true, true, true] })], undefined, 100).gesture
    ).toBe("open_palm");

    gc.reset();
    expect(
      gc.classify([makeHand({ extended: [false, false, false, false] })], undefined, 200).gesture
    ).toBe("closed_fist");

    gc.reset();
    expect(
      gc.classify([makeHand({ extended: [true, false, false, false] })], undefined, 300).gesture
    ).toBe("index_point");

    gc.reset();
    expect(
      gc.classify([makeHand({ extended: [false, false, false, false], pinch: true })], undefined, 400)
        .gesture
    ).toBe("pinch");

    gc.reset();
    const hLeft = makeHand({ offsetX: 0.35 });
    const hRight = makeHand({ offsetX: 0.65 });
    const two = gc.classify([hLeft, hRight], undefined, 500);
    expect(two.handedness).toBe("both");
    expect(two.gesture).toBe("two_hands_facing");
  });

  it("sorts two hands deterministically so swapped MediaPipe indices never jump", () => {
    const gcA = new GestureController();
    const gcB = new GestureController();
    const hLeft = makeHand({ offsetX: 0.28 });
    const hRight = makeHand({ offsetX: 0.72 });
    const resA = gcA.classify([hLeft, hRight], undefined, 100);
    const resB = gcB.classify([hRight, hLeft], undefined, 100);
    expect(resA.handCenter.x).toBeCloseTo(resB.handCenter.x, 4);
    expect(resA.secondaryCenter?.x).toBeCloseTo(resB.secondaryCenter?.x ?? 0, 4);
  });

  it("detects deliberate forward_push using 2D palmScale growth even when z is always 0", () => {
    const gc = new GestureController();
    const scaledHand = (scale: number) => {
      const base = makeHand({ extended: [true, true, true, true] });
      return base.map((p) => ({
        x: 0.5 + (p.x - 0.5) * scale,
        y: 0.5 + (p.y - 0.5) * scale,
        z: 0,
      }));
    };
    let last = gc.classify([scaledHand(1.0)], undefined, 100);
    for (let i = 1; i <= 6; i++) {
      last = gc.classify([scaledHand(1.0 + i * 0.25)], undefined, 100 + i * 50);
    }
    expect(last.gesture).toBe("forward_push");
    expect(last.depthDelta).toBeGreaterThan(1.25);
  });

  it("keeps MediaPipe Open_Palm rock-solid even with angled thumb proximity", () => {
    const gc = new GestureController();
    const angledOpen = makeHand({ extended: [true, true, true, true] });
    // Move thumb closer to index as happens when hand tilts slightly sideways
    angledOpen[4] = { x: angledOpen[8].x + 0.03, y: angledOpen[8].y + 0.02, z: 0 };
    const res = gc.classify(
      [angledOpen],
      [[{ categoryName: "Right" }]],
      200,
      true,
      [[{ categoryName: "Open_Palm", score: 0.88 }]]
    );
    expect(res.gesture).toBe("open_palm");
  });

  it("inverts horizontalVelocity when camera preview is mirrored", () => {
    const gcRaw = new GestureController();
    const gcMir = new GestureController();
    // Hand moves toward camera-left (decreasing x) = user swiping RIGHT on mirrored preview
    for (let i = 0; i < 4; i++) {
      const x = 0.7 - i * 0.06;
      gcRaw.classify([makeHand({ offsetX: x })], undefined, 100 + i * 40, false);
      gcMir.classify([makeHand({ offsetX: x })], undefined, 100 + i * 40, true);
    }
    const raw = gcRaw.classify([makeHand({ offsetX: 0.46 })], undefined, 260, false);
    const mir = gcMir.classify([makeHand({ offsetX: 0.46 })], undefined, 260, true);
    expect(raw.horizontalVelocity).toBeLessThan(0);
    expect(mir.horizontalVelocity).toBeGreaterThan(0);
  });
});

describe("SpellController", () => {
  it("shares state between voice commands and gestures, and excludes copyrighted names", () => {
    const listener = vi.fn();
    const sc = new SpellController();
    const unsub = sc.subscribe(listener);

    sc.setEnabled(true);
    expect(sc.getState().activeSpell).toBe("mandala");

    sc.castSpell("shield");
    sc.setElement("ice");
    expect(sc.getState().activeSpell).toBe("shield");
    expect(sc.getState().element).toBe("ice");

    sc.applyGestureTrigger("two_hands_apart");
    expect(sc.getState().activeSpell).toBe("portal");

    sc.setPortalScale(5);
    expect(sc.getState().portalScale).toBeLessThanOrEqual(2.2);

    sc.triggerBlast(400, 300);
    expect(sc.getState().ripples.length).toBe(1);
    sc.tick(0.05);
    expect(sc.getState().ripples[0].age).toBeCloseTo(0.05);

    sc.deactivateAll();
    expect(sc.getState().activeSpell).toBe("none");
    expect(sc.getState().ripples.length).toBe(0);
    expect(listener).toHaveBeenCalled();
    unsub();

    const labels = Object.values(SPELL_REGISTRY)
      .map((s) => `${s.label} ${s.description}`.toLowerCase())
      .join(" ");
    for (const banned of ["doctor strange", "elsa", "iron man", "spider-man", "thor"]) {
      expect(labels).not.toContain(banned);
    }
  });
});

describe("InteractiveObjects", () => {
  it("tracks pinch grab coordinates, assembly explode factor, and carousel rotation", () => {
    const io = new InteractiveObjects();
    const beforeAngle = io.state.carouselAngle;

    io.update(0.05, true, { x: 0.72, y: 0.35, z: -0.1 }, 0.8, 0.45);
    expect(io.state.grabbed).toBe(true);
    expect(io.state.orbX).toBeGreaterThan(0.5);
    expect(io.state.carouselAngle).toBeGreaterThan(beforeAngle);

    io.reset();
    expect(io.state.grabbed).toBe(false);
    expect(io.state.orbX).toBe(0.5);
  });
});
