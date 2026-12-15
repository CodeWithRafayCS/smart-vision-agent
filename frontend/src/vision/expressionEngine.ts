/**
 * Advanced Facial Expression Engine.
 * Extracts and smoothes MediaPipe facial blendshapes, detects active facial expressions,
 * and controls expression-reactive animations and triggers with hysteresis.
 */

export interface ExpressionScores {
  smile: number;
  mouthOpen: number;
  blinkLeft: number;
  blinkRight: number;
  browRaise: number;
  cheekPuff: number;
  pucker: number;
}

export interface ExpressionStates {
  isSmiling: boolean;
  isMouthOpen: boolean;
  isBlinking: boolean;
  isWinkingLeft: boolean;
  isWinkingRight: boolean;
  isBrowRaised: boolean;
  isCheekPuff: boolean;
  primaryExpression:
    | "neutral"
    | "smiling"
    | "mouth_open"
    | "surprised"
    | "blinking"
    | "cheek_puff"
    | "puckering";
}

export class FacialExpressionEngine {
  // Smoothed expression values (0.0 to 1.0)
  private smoothed: ExpressionScores = {
    smile: 0,
    mouthOpen: 0,
    blinkLeft: 0,
    blinkRight: 0,
    browRaise: 0,
    cheekPuff: 0,
    pucker: 0,
  };

  // Hysteresis states
  private states: ExpressionStates = {
    isSmiling: false,
    isMouthOpen: false,
    isBlinking: false,
    isWinkingLeft: false,
    isWinkingRight: false,
    isBrowRaised: false,
    isCheekPuff: false,
    primaryExpression: "neutral",
  };

  // Smoothing alpha (lower = smoother, higher = more responsive)
  private readonly alpha = 0.35;

  // Thresholds with hysteresis (trigger threshold > release threshold)
  private readonly thresholds = {
    smile: { trigger: 0.50, release: 0.30 },
    mouthOpen: { trigger: 0.35, release: 0.20 },
    blink: { trigger: 0.55, release: 0.30 },
    browRaise: { trigger: 0.40, release: 0.25 },
    cheekPuff: { trigger: 0.38, release: 0.22 },
    pucker: { trigger: 0.45, release: 0.25 },
  };

  /**
   * Process raw MediaPipe face blendshape categories and return smoothed scores and states.
   */
  public processBlendshapes(
    blendshapeCategories: { categoryName: string; score: number }[] | null | undefined
  ): { scores: ExpressionScores; states: ExpressionStates } {
    if (!blendshapeCategories || blendshapeCategories.length === 0) {
      // Decay smoothed scores toward 0
      for (const k of Object.keys(this.smoothed) as (keyof ExpressionScores)[]) {
        this.smoothed[k] *= 0.8;
      }
      this.updateStates();
      return { scores: { ...this.smoothed }, states: { ...this.states } };
    }

    // Map raw category scores
    const raw: Record<string, number> = {};
    for (const b of blendshapeCategories) {
      raw[b.categoryName] = b.score;
    }

    // Calculate aggregated raw values
    const rawSmile = ((raw["mouthSmileLeft"] ?? 0) + (raw["mouthSmileRight"] ?? 0)) / 2;
    const rawMouthOpen = raw["jawOpen"] ?? 0;
    const rawBlinkL = raw["eyeBlinkLeft"] ?? 0;
    const rawBlinkR = raw["eyeBlinkRight"] ?? 0;
    const rawBrowRaise =
      ((raw["browInnerUp"] ?? 0) * 1.5 +
        (raw["browOuterUpLeft"] ?? 0) +
        (raw["browOuterUpRight"] ?? 0)) /
      3.5;
    const rawCheekPuff = raw["cheekPuff"] ?? 0;
    const rawPucker = raw["mouthPucker"] ?? 0;

    // Apply EMA smoothing
    this.smoothed.smile = this.ema(this.smoothed.smile, rawSmile);
    this.smoothed.mouthOpen = this.ema(this.smoothed.mouthOpen, rawMouthOpen);
    this.smoothed.blinkLeft = this.ema(this.smoothed.blinkLeft, rawBlinkL);
    this.smoothed.blinkRight = this.ema(this.smoothed.blinkRight, rawBlinkR);
    this.smoothed.browRaise = this.ema(this.smoothed.browRaise, rawBrowRaise);
    this.smoothed.cheekPuff = this.ema(this.smoothed.cheekPuff, rawCheekPuff);
    this.smoothed.pucker = this.ema(this.smoothed.pucker, rawPucker);

    // Update hysteresis states
    this.updateStates();

    return {
      scores: { ...this.smoothed },
      states: { ...this.states },
    };
  }

  private ema(prev: number, current: number): number {
    return this.alpha * current + (1 - this.alpha) * prev;
  }

  private updateStates(): void {
    // Smile
    if (this.smoothed.smile > this.thresholds.smile.trigger) {
      this.states.isSmiling = true;
    } else if (this.smoothed.smile < this.thresholds.smile.release) {
      this.states.isSmiling = false;
    }

    // Mouth Open
    if (this.smoothed.mouthOpen > this.thresholds.mouthOpen.trigger) {
      this.states.isMouthOpen = true;
    } else if (this.smoothed.mouthOpen < this.thresholds.mouthOpen.release) {
      this.states.isMouthOpen = false;
    }

    // Blinking
    const avgBlink = (this.smoothed.blinkLeft + this.smoothed.blinkRight) / 2;
    if (avgBlink > this.thresholds.blink.trigger) {
      this.states.isBlinking = true;
    } else if (avgBlink < this.thresholds.blink.release) {
      this.states.isBlinking = false;
    }

    // Winks
    this.states.isWinkingLeft = this.smoothed.blinkLeft > 0.55 && this.smoothed.blinkRight < 0.25;
    this.states.isWinkingRight = this.smoothed.blinkRight > 0.55 && this.smoothed.blinkLeft < 0.25;

    // Brow Raise
    if (this.smoothed.browRaise > this.thresholds.browRaise.trigger) {
      this.states.isBrowRaised = true;
    } else if (this.smoothed.browRaise < this.thresholds.browRaise.release) {
      this.states.isBrowRaised = false;
    }

    // Cheek Puff
    if (this.smoothed.cheekPuff > this.thresholds.cheekPuff.trigger) {
      this.states.isCheekPuff = true;
    } else if (this.smoothed.cheekPuff < this.thresholds.cheekPuff.release) {
      this.states.isCheekPuff = false;
    }

    // Determine primary expression
    if (this.states.isSmiling) {
      this.states.primaryExpression = "smiling";
    } else if (this.states.isMouthOpen) {
      this.states.primaryExpression = "mouth_open";
    } else if (this.states.isBrowRaised) {
      this.states.primaryExpression = "surprised";
    } else if (this.states.isCheekPuff) {
      this.states.primaryExpression = "cheek_puff";
    } else if (this.states.isBlinking) {
      this.states.primaryExpression = "blinking";
    } else {
      this.states.primaryExpression = "neutral";
    }
  }

  public getScores(): ExpressionScores {
    return { ...this.smoothed };
  }

  public getStates(): ExpressionStates {
    return { ...this.states };
  }
}
