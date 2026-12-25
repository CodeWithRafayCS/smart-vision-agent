import { describe, expect, it, vi } from "vitest";
import {
  classifyGesture,
  ClientGestureActionTrigger,
  ClientGestureStabilityTracker,
  DEFAULT_GESTURE_MAPPINGS,
  GESTURE_FIST,
  GESTURE_NONE,
  GESTURE_OK,
  GESTURE_OPEN_PALM,
  GESTURE_PEACE,
  GESTURE_THUMBS_UP,
  INDEX_MCP,
  INDEX_PIP,
  INDEX_TIP,
  isSafeGestureAction,
  MIDDLE_PIP,
  MIDDLE_TIP,
  normalizeHandedness,
  PINKY_MCP,
  PINKY_PIP,
  PINKY_TIP,
  Point2D,
  resolveHandGesture,
  RING_PIP,
  RING_TIP,
  sanitizeGestureMappings,
  selectPrimaryHandGesture,
  THUMB_TIP,
  WRIST,
} from "../vision/gestureRules";

function createBaselineHand(): Point2D[] {
  const pts = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.8 }));
  pts[INDEX_MCP] = { x: 0.4, y: 0.6 };
  pts[PINKY_MCP] = { x: 0.6, y: 0.6 };
  pts[WRIST] = { x: 0.5, y: 0.85 };
  return pts;
}

describe("gestureRules", () => {
  it("prioritizes custom OK pinch over conflicting MediaPipe categories", () => {
    const pts = createBaselineHand();
    pts[THUMB_TIP] = { x: 0.45, y: 0.42 };
    pts[INDEX_TIP] = { x: 0.46, y: 0.42 };
    pts[MIDDLE_PIP] = { x: 0.5, y: 0.5 };
    pts[MIDDLE_TIP] = { x: 0.5, y: 0.25 };
    pts[RING_PIP] = { x: 0.55, y: 0.5 };
    pts[RING_TIP] = { x: 0.55, y: 0.26 };
    pts[PINKY_PIP] = { x: 0.6, y: 0.52 };
    pts[PINKY_TIP] = { x: 0.6, y: 0.28 };

    const res = resolveHandGesture(pts, [{ categoryName: "Victory", score: 0.94 }]);
    expect(res.gesture).toBe(GESTURE_OK);
    expect(res.isOK).toBe(true);
    expect(res.confidence).toBeGreaterThan(0.5);
  });

  it("classifies Fist, Peace, Open Palm, and Thumbs Up geometrically", () => {
    // Fist (thumb folded across palm, y_4 > y_2)
    const fist = createBaselineHand();
    fist[1] = { x: 0.4, y: 0.7 };
    fist[2] = { x: 0.43, y: 0.62 };
    fist[THUMB_TIP] = { x: 0.48, y: 0.65 };
    for (const [pip, tip] of [
      [INDEX_PIP, INDEX_TIP],
      [MIDDLE_PIP, MIDDLE_TIP],
      [RING_PIP, RING_TIP],
      [PINKY_PIP, PINKY_TIP],
    ]) {
      fist[pip] = { x: 0.5, y: 0.5 };
      fist[tip] = { x: 0.5, y: 0.6 };
    }
    expect(classifyGesture(fist).gesture).toBe(GESTURE_FIST);

    // Thumbs Up (thumb extended high above CMC/MCP while 4 fingers folded)
    const thumbsUp = createBaselineHand();
    thumbsUp[1] = { x: 0.42, y: 0.68 };
    thumbsUp[2] = { x: 0.42, y: 0.58 };
    thumbsUp[THUMB_TIP] = { x: 0.42, y: 0.35 };
    for (const [pip, tip] of [
      [INDEX_PIP, INDEX_TIP],
      [MIDDLE_PIP, MIDDLE_TIP],
      [RING_PIP, RING_TIP],
      [PINKY_PIP, PINKY_TIP],
    ]) {
      thumbsUp[pip] = { x: 0.5, y: 0.55 };
      thumbsUp[tip] = { x: 0.5, y: 0.65 };
    }
    expect(classifyGesture(thumbsUp).gesture).toBe(GESTURE_THUMBS_UP);

    // Peace
    const peace = createBaselineHand();
    peace[INDEX_PIP] = { x: 0.42, y: 0.5 };
    peace[INDEX_TIP] = { x: 0.4, y: 0.25 };
    peace[MIDDLE_PIP] = { x: 0.48, y: 0.5 };
    peace[MIDDLE_TIP] = { x: 0.5, y: 0.25 };
    peace[RING_PIP] = { x: 0.54, y: 0.5 };
    peace[RING_TIP] = { x: 0.54, y: 0.58 };
    peace[PINKY_PIP] = { x: 0.6, y: 0.52 };
    peace[PINKY_TIP] = { x: 0.6, y: 0.6 };
    expect(classifyGesture(peace).gesture).toBe(GESTURE_PEACE);

    // Open Palm
    const palm = createBaselineHand();
    for (const [pip, tip] of [
      [INDEX_PIP, INDEX_TIP],
      [MIDDLE_PIP, MIDDLE_TIP],
      [RING_PIP, RING_TIP],
      [PINKY_PIP, PINKY_TIP],
    ]) {
      palm[pip] = { x: 0.5, y: 0.5 };
      palm[tip] = { x: 0.5, y: 0.25 };
    }
    expect(classifyGesture(palm).gesture).toBe(GESTURE_OPEN_PALM);
  });

  it("falls back to confident built-in MediaPipe categories when geometry is ambiguous", () => {
    const ambiguous = createBaselineHand();
    ambiguous[INDEX_PIP] = { x: 0.45, y: 0.5 };
    ambiguous[INDEX_TIP] = { x: 0.45, y: 0.3 }; // only 1 finger extended -> None geometrically
    ambiguous[MIDDLE_PIP] = { x: 0.5, y: 0.5 };
    ambiguous[MIDDLE_TIP] = { x: 0.5, y: 0.6 };
    ambiguous[RING_PIP] = { x: 0.55, y: 0.5 };
    ambiguous[RING_TIP] = { x: 0.55, y: 0.6 };
    ambiguous[PINKY_PIP] = { x: 0.6, y: 0.5 };
    ambiguous[PINKY_TIP] = { x: 0.6, y: 0.6 };

    const accepted = resolveHandGesture(ambiguous, [{ categoryName: "Thumb_Up", score: 0.85 }]);
    expect(accepted.gesture).toBe(GESTURE_THUMBS_UP);
    expect(accepted.confidence).toBe(0.85);

    const rejectedLowScore = resolveHandGesture(ambiguous, [{ categoryName: "Thumb_Up", score: 0.4 }]);
    expect(rejectedLowScore.gesture).toBe(GESTURE_NONE);
  });

  it("enforces 5-of-7 stability filter and cooldown transitions", () => {
    const stability = new ClientGestureStabilityTracker(7, 5);
    for (let i = 0; i < 4; i++) {
      expect(stability.update(GESTURE_PEACE)).toBe(GESTURE_NONE);
    }
    expect(stability.update(GESTURE_PEACE)).toBe(GESTURE_PEACE);

    const nowSpy = vi.spyOn(performance, "now");
    const trigger = new ClientGestureActionTrigger(0.65);

    nowSpy.mockReturnValue(1000);
    expect(trigger.process(GESTURE_PEACE).action).toBe("Switch Next Filter");

    nowSpy.mockReturnValue(1200);
    expect(trigger.process(GESTURE_FIST).action).toBeNull();

    nowSpy.mockReturnValue(1800);
    expect(trigger.process(GESTURE_FIST).action).toBe("Clear Overlays");
  });

  it("enforces safe action allowlist and coerces unknown mappings to none", () => {
    expect(isSafeGestureAction("next_tab")).toBe(true);
    expect(isSafeGestureAction("exec_shell")).toBe(false);
    expect(isSafeGestureAction("press_alt_f4")).toBe(false);

    const sanitized = sanitizeGestureMappings({
      [GESTURE_PEACE]: "delete_files",
      [GESTURE_FIST]: "scroll_down",
    });
    expect(sanitized[GESTURE_PEACE]).toBe("none");
    expect(sanitized[GESTURE_FIST]).toBe("scroll_down");
    expect(sanitized[GESTURE_OPEN_PALM]).toBe(DEFAULT_GESTURE_MAPPINGS[GESTURE_OPEN_PALM]);
  });

  it("resolves left/right hands deterministically and flags multi-hand conflicts", () => {
    expect(normalizeHandedness("left")).toBe("Left");
    expect(normalizeHandedness("RIGHT")).toBe("Right");
    expect(normalizeHandedness(undefined)).toBe("Unknown");

    // Low confidence rejected cleanly
    const low = selectPrimaryHandGesture(
      [{ gesture: GESTURE_PEACE, confidence: 0.4, isOK: false, handedness: "Left" }],
      0.65
    );
    expect(low.lowConfidenceRejected).toBe(true);
    expect(low.conflict).toBe(false);

    // Two hands with conflicting gestures -> safety block
    const conflict = selectPrimaryHandGesture(
      [
        { gesture: GESTURE_PEACE, confidence: 0.9, isOK: false, handedness: "Left" },
        { gesture: GESTURE_FIST, confidence: 0.92, isOK: false, handedness: "Right" },
      ],
      0.65
    );
    expect(conflict.conflict).toBe(true);
    expect(conflict.gesture).toBe(GESTURE_NONE);

    // Two hands agreeing on the same gesture -> picks Right on tie
    const agree = selectPrimaryHandGesture(
      [
        { gesture: GESTURE_OPEN_PALM, confidence: 0.9, isOK: false, handedness: "Left" },
        { gesture: GESTURE_OPEN_PALM, confidence: 0.9, isOK: false, handedness: "Right" },
      ],
      0.65
    );
    expect(agree.conflict).toBe(false);
    expect(agree.gesture).toBe(GESTURE_OPEN_PALM);
    expect(agree.handedness).toBe("Right");
  });

  it("enforces disabled state, camera stop, preview pause, tracking loss, neutral reset, cooldown, and unmapped checks", () => {
    const nowSpy = vi.spyOn(performance, "now");
    const trigger = new ClientGestureActionTrigger(0.65);

    const base = {
      enabled: true,
      isStreaming: true,
      previewPaused: false,
      trackingLost: false,
      multiHandConflict: false,
      lowConfidenceRejected: false,
      rawGesture: GESTURE_PEACE,
      stableGesture: GESTURE_PEACE,
      confidence: 0.9,
      minConfidence: 0.65,
      mappings: { ...DEFAULT_GESTURE_MAPPINGS, [GESTURE_PEACE]: "next_filter" as const },
    };

    nowSpy.mockReturnValue(1000);
    expect(trigger.processSafe({ ...base, enabled: false }).ignoredReason).toBe("disabled");
    expect(trigger.processSafe({ ...base, isStreaming: false }).ignoredReason).toBe("camera_stopped");
    expect(trigger.processSafe({ ...base, previewPaused: true }).ignoredReason).toBe("preview_paused");
    expect(trigger.processSafe({ ...base, multiHandConflict: true }).ignoredReason).toBe(
      "multi_hand_conflict"
    );
    expect(trigger.processSafe({ ...base, confidence: 0.4 }).ignoredReason).toBe("low_confidence");

    // Unmapped action rejected safely
    expect(
      trigger.processSafe({
        ...base,
        mappings: { ...DEFAULT_GESTURE_MAPPINGS, [GESTURE_PEACE]: "none" },
      }).ignoredReason
    ).toBe("unmapped");

    // Valid gesture fires once
    const fired = trigger.processSafe(base);
    expect(fired.actionId).toBe("next_filter");
    expect(fired.awaitingNeutral).toBe(true);

    // Neutral-state reset blocks even a DIFFERENT gesture until hand returns to None
    nowSpy.mockReturnValue(2500);
    const blockedByNeutral = trigger.processSafe({
      ...base,
      rawGesture: GESTURE_FIST,
      stableGesture: GESTURE_FIST,
    });
    expect(blockedByNeutral.actionId).toBeNull();
    expect(blockedByNeutral.ignoredReason).toBe("awaiting_neutral");

    // Return to neutral clears latch
    const neutral = trigger.processSafe({
      ...base,
      rawGesture: GESTURE_NONE,
      stableGesture: GESTURE_NONE,
    });
    expect(neutral.awaitingNeutral).toBe(false);

    // Immediately fire again inside cooldown window -> blocked by cooldown
    nowSpy.mockReturnValue(2700);
    const firedAfterNeutral = trigger.processSafe({
      ...base,
      rawGesture: GESTURE_FIST,
      stableGesture: GESTURE_FIST,
    });
    expect(firedAfterNeutral.actionId).toBe("clear_overlays");

    // Tracking loss resets latch safely
    expect(trigger.processSafe({ ...base, trackingLost: true }).ignoredReason).toBe("tracking_lost");
    // Cooldown still active right after tracking loss at t=2800
    nowSpy.mockReturnValue(2800);
    expect(trigger.processSafe(base).ignoredReason).toBe("cooldown");
    // After cooldown expires -> fires cleanly again
    nowSpy.mockReturnValue(3600);
    expect(trigger.processSafe(base).actionId).toBe("next_filter");
  });
});
