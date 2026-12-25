import { describe, expect, it, vi } from "vitest";
import { OverlayOwner, OverlayOwnershipController } from "../vision/overlayOwnership";

describe("OverlayOwnershipController", () => {
  it("enforces exclusive ownership across all conflicting overlay writers", () => {
    const ctrl = new OverlayOwnershipController();
    const released: Exclude<OverlayOwner, "none">[] = [];
    const clear = vi.fn();

    const writers: Exclude<OverlayOwner, "none">[] = [
      "location_ar",
      "motionsense",
      "air_draw",
      "mediapipe_bg",
      "mediapipe_faces",
      "yolo_segment",
      "yolo_pose",
    ];

    let prevToken = -1;
    for (const writer of writers) {
      const claim = ctrl.acquire(writer, (p) => released.push(p), clear);
      expect(claim.owner).toBe(writer);
      expect(claim.token).toBeGreaterThan(prevToken);
      expect(ctrl.isOwner(writer, claim.token)).toBe(true);
      prevToken = claim.token;
    }

    // Every previous owner except the last was explicitly released
    expect(released).toEqual(writers.slice(0, -1));
    expect(clear).toHaveBeenCalledTimes(writers.length);
  });

  it("blocks stale tokens and prevents late cleanup from wiping a new owner", () => {
    const ctrl = new OverlayOwnershipController();
    const clear = vi.fn();

    const locClaim = ctrl.acquire("location_ar", undefined, clear);
    const msClaim = ctrl.acquire("motionsense", undefined, clear);

    // Stale Location AR interval tick must be rejected
    expect(ctrl.isOwner("location_ar", locClaim.token)).toBe(false);
    expect(ctrl.isOwner("location_ar")).toBe(false);
    expect(ctrl.isOwner("motionsense", msClaim.token)).toBe(true);

    // Late Location AR cleanup must NOT clear MotionSense's canvas
    const clearsBefore = clear.mock.calls.length;
    expect(ctrl.release("location_ar", locClaim.token, clear)).toBe(false);
    expect(clear).toHaveBeenCalledTimes(clearsBefore);
    expect(ctrl.getOwner()).toBe("motionsense");

    // Releasing current owner clears cleanly
    expect(ctrl.release("motionsense", msClaim.token, clear)).toBe(true);
    expect(ctrl.getOwner()).toBe("none");
    expect(clear).toHaveBeenCalledTimes(clearsBefore + 1);
  });

  it("clearAll releases active owner (e.g. Mystic activation or camera stop) and invalidates tokens", () => {
    const ctrl = new OverlayOwnershipController();
    const released: string[] = [];
    const clear = vi.fn();

    const claim = ctrl.acquire("air_draw", (p) => released.push(p), clear);
    ctrl.clearAll((p) => released.push(p), clear);

    expect(released).toEqual(["air_draw"]);
    expect(ctrl.getOwner()).toBe("none");
    expect(ctrl.isOwner("air_draw", claim.token)).toBe(false);
  });
});
