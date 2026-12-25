import { GesturePhase, MysticGesture } from "../types";

export interface StateMachineOutput {
  stableGesture: MysticGesture;
  phase: GesturePhase;
  triggered: boolean;
  releasedBlast: boolean;
  chargeLevel: number;
  trackingLost: boolean;
}

export interface GestureStateMachineOptions {
  minConfidence?: number;
  holdFrames?: number;
  switchHoldFrames?: number;
  cooldownMs?: number;
  trackingLossGraceFrames?: number;
  chargeRatePerSec?: number;
}

/**
 * Rock-solid state machine with hysteresis:
 * - Snappy entry from IDLE (`holdFrames = 3`)
 * - Strong lock when already holding a spell (`switchHoldFrames = 6` + `cooldownMs = 850ms`)
 *   so an open palm stays locked on Arcane Mandala instead of hopping between spells.
 */
export class GestureStateMachine {
  private readonly minConfidence: number;
  private readonly holdFrames: number;
  private readonly switchHoldFrames: number;
  private readonly cooldownMs: number;
  private readonly trackingLossGraceFrames: number;
  private readonly chargeRatePerSec: number;

  private candidate: MysticGesture = "none";
  private candidateStreak = 0;
  private stableGesture: MysticGesture = "none";
  private phase: GesturePhase = "IDLE";
  private cooldownUntilMs = 0;
  private lostFrames = 0;
  private chargeLevel = 0;
  private lastNowMs = 0;

  constructor(opts: GestureStateMachineOptions = {}) {
    this.minConfidence = opts.minConfidence ?? 0.58;
    this.holdFrames = opts.holdFrames ?? 3;
    this.switchHoldFrames = opts.switchHoldFrames ?? Math.max(this.holdFrames, 6);
    this.cooldownMs = opts.cooldownMs ?? 850;
    this.trackingLossGraceFrames = opts.trackingLossGraceFrames ?? 14;
    this.chargeRatePerSec = opts.chargeRatePerSec ?? 1.0;
  }

  reset(): void {
    this.candidate = "none";
    this.candidateStreak = 0;
    this.stableGesture = "none";
    this.phase = "IDLE";
    this.cooldownUntilMs = 0;
    this.lostFrames = 0;
    this.chargeLevel = 0;
    this.lastNowMs = 0;
  }

  step(
    rawGesture: MysticGesture,
    confidence: number,
    nowMs: number,
    hasHand: boolean
  ): StateMachineOutput {
    const dt =
      this.lastNowMs > 0 ? Math.min(0.1, Math.max(0, (nowMs - this.lastNowMs) / 1000)) : 0.033;
    this.lastNowMs = nowMs;

    if (!hasHand) {
      this.lostFrames += 1;
      this.candidate = "none";
      this.candidateStreak = 0;
      if (this.lostFrames >= this.trackingLossGraceFrames) {
        this.stableGesture = "none";
        this.phase = "IDLE";
        this.chargeLevel = Math.max(0, this.chargeLevel - dt * 1.1);
        return {
          stableGesture: "none",
          phase: "IDLE",
          triggered: false,
          releasedBlast: false,
          chargeLevel: this.chargeLevel,
          trackingLost: true,
        };
      }
      return {
        stableGesture: this.stableGesture,
        phase: this.phase,
        triggered: false,
        releasedBlast: false,
        chargeLevel: this.chargeLevel,
        trackingLost: false,
      };
    }

    this.lostFrames = 0;
    const validGesture = confidence >= this.minConfidence ? rawGesture : "none";

    // Forward push releases a shockwave blast when charged or deliberately shoved
    if (
      validGesture === "forward_push" &&
      nowMs >= this.cooldownUntilMs &&
      (this.chargeLevel >= 0.05 || this.phase === "ACTIVE" || this.phase === "CHARGING")
    ) {
      this.phase = "COOLDOWN";
      this.cooldownUntilMs = nowMs + this.cooldownMs;
      const hadCharge = this.chargeLevel >= 0.2;
      this.chargeLevel = 0;
      return {
        stableGesture: hadCharge ? "forward_push" : this.stableGesture,
        phase: "COOLDOWN",
        triggered: hadCharge,
        releasedBlast: true,
        chargeLevel: 0,
        trackingLost: false,
      };
    }

    if (nowMs < this.cooldownUntilMs) {
      // Keep charging smoothly even during cooldown if fist is held
      if (this.stableGesture === "closed_fist" && validGesture === "closed_fist") {
        this.chargeLevel = Math.min(1, this.chargeLevel + dt * this.chargeRatePerSec);
      }
      this.phase = "COOLDOWN";
      return {
        stableGesture: this.stableGesture,
        phase: "COOLDOWN",
        triggered: false,
        releasedBlast: false,
        chargeLevel: this.chargeLevel,
        trackingLost: false,
      };
    }

    if (validGesture === this.candidate) {
      this.candidateStreak += 1;
    } else {
      this.candidate = validGesture;
      this.candidateStreak = 1;
    }

    let triggered = false;
    const neededFrames =
      this.stableGesture === "none" ? this.holdFrames : this.switchHoldFrames;

    if (validGesture === "none") {
      if (this.candidateStreak >= this.switchHoldFrames) {
        this.stableGesture = "none";
        this.phase = "IDLE";
        this.chargeLevel = Math.max(0, this.chargeLevel - dt * 0.75);
      }
    } else if (validGesture === this.stableGesture) {
      // Continuing the exact same gesture — update charge smoothly, zero re-trigger
      if (validGesture === "closed_fist") {
        this.phase = "CHARGING";
        this.chargeLevel = Math.min(1, this.chargeLevel + dt * this.chargeRatePerSec);
      } else {
        this.phase = "ACTIVE";
        this.chargeLevel = Math.max(0, this.chargeLevel - dt * 0.16);
      }
    } else if (this.candidateStreak >= neededFrames) {
      // Deliberate sustained hold of a DIFFERENT gesture -> switch cleanly and start cooldown
      this.stableGesture = validGesture;
      this.cooldownUntilMs = nowMs + this.cooldownMs;
      triggered = true;
      if (validGesture === "closed_fist") {
        this.phase = "CHARGING";
        this.chargeLevel = Math.min(1, this.chargeLevel + dt * this.chargeRatePerSec);
      } else {
        this.phase = "ACTIVE";
        this.chargeLevel = Math.max(0, this.chargeLevel - dt * 0.16);
      }
    }

    return {
      stableGesture: this.stableGesture,
      phase: this.phase,
      triggered,
      releasedBlast: false,
      chargeLevel: this.chargeLevel,
      trackingLost: false,
    };
  }
}
