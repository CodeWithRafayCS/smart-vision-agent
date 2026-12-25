/**
 * Centralized ownership controller for the shared 2D vision overlay canvas (`yoloOverlayCanvasRef`).
 * Guarantees at most one incompatible writer owns the canvas at any instant and provides
 * monotonic tokens so stale RAF ticks, intervals, or async responses cannot draw after a switch.
 */

export type OverlayOwner =
  | "none"
  | "location_ar"
  | "motionsense"
  | "air_draw"
  | "mediapipe_bg"
  | "mediapipe_faces"
  | "yolo_segment"
  | "yolo_pose";

export interface OverlayClaim {
  owner: OverlayOwner;
  token: number;
}

export class OverlayOwnershipController {
  private currentOwner: OverlayOwner = "none";
  private currentToken = 0;

  getOwner(): OverlayOwner {
    return this.currentOwner;
  }

  getToken(): number {
    return this.currentToken;
  }

  /**
   * Atomically claim ownership of the shared overlay canvas.
   * Calls `onRelease(previous)` when switching away from a different active owner.
   */
  acquire(
    nextOwner: Exclude<OverlayOwner, "none">,
    onRelease?: (previous: Exclude<OverlayOwner, "none">) => void,
    onClearCanvas?: () => void
  ): OverlayClaim {
    const prev = this.currentOwner;
    this.currentToken += 1;
    this.currentOwner = nextOwner;
    if (prev !== "none" && prev !== nextOwner) {
      onRelease?.(prev);
      onClearCanvas?.();
    } else if (prev === "none") {
      onClearCanvas?.();
    }
    return { owner: nextOwner, token: this.currentToken };
  }

  /**
   * Release ownership only if `owner` still holds the lock (and optional `token` matches).
   * Prevents a late cleanup from wiping a newly activated owner's canvas.
   */
  release(owner: Exclude<OverlayOwner, "none">, token?: number, onClearCanvas?: () => void): boolean {
    if (this.currentOwner !== owner) return false;
    if (token !== undefined && token !== this.currentToken) return false;
    this.currentToken += 1;
    this.currentOwner = "none";
    onClearCanvas?.();
    return true;
  }

  /**
   * Release whoever currently owns the overlay (e.g. camera stop or Clear button).
   */
  clearAll(
    onRelease?: (previous: Exclude<OverlayOwner, "none">) => void,
    onClearCanvas?: () => void
  ): void {
    const prev = this.currentOwner;
    this.currentToken += 1;
    this.currentOwner = "none";
    if (prev !== "none") {
      onRelease?.(prev);
    }
    onClearCanvas?.();
  }

  /**
   * Strict guard checked immediately before any draw call onto the shared canvas.
   */
  isOwner(owner: Exclude<OverlayOwner, "none">, token?: number): boolean {
    if (this.currentOwner !== owner) return false;
    if (token !== undefined && token !== this.currentToken) return false;
    return true;
  }
}
