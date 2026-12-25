import { QualityLevel, QualityPreset } from "../types";

export const QUALITY_PRESETS: Record<QualityLevel, QualityPreset> = {
  low: {
    level: "low",
    label: "LOW",
    overlayWidth: 640,
    overlayHeight: 360,
    maxParticles: 90,
    glowPasses: 1,
    runeSegments: 8,
    lightningDepth: 2,
    targetFps: 30,
  },
  medium: {
    level: "medium",
    label: "MEDIUM",
    overlayWidth: 960,
    overlayHeight: 540,
    maxParticles: 180,
    glowPasses: 2,
    runeSegments: 14,
    lightningDepth: 3,
    targetFps: 30,
  },
  high: {
    level: "high",
    label: "HIGH",
    overlayWidth: 1280,
    overlayHeight: 720,
    maxParticles: 320,
    glowPasses: 2,
    runeSegments: 20,
    lightningDepth: 4,
    targetFps: 45,
  },
};

export class QualityManager {
  private level: QualityLevel;
  private lowFpsStreak = 0;

  constructor(initialLevel: QualityLevel = "medium") {
    this.level = initialLevel;
  }

  getLevel(): QualityLevel {
    return this.level;
  }

  setLevel(level: QualityLevel): void {
    this.level = level;
    this.lowFpsStreak = 0;
  }

  getPreset(): QualityPreset {
    return QUALITY_PRESETS[this.level];
  }

  /**
   * Suggests a step-down quality recommendation only if FPS stays persistently low.
   * Never overrides the user's explicit selection silently; returns the suggested level or null.
   */
  evaluateAdaptiveHint(measuredFps: number): QualityLevel | null {
    if (measuredFps <= 0 || this.level === "low") {
      this.lowFpsStreak = 0;
      return null;
    }
    if (measuredFps < 18) {
      this.lowFpsStreak += 1;
      if (this.lowFpsStreak >= 45) {
        this.lowFpsStreak = 0;
        return this.level === "high" ? "medium" : "low";
      }
    } else {
      this.lowFpsStreak = 0;
    }
    return null;
  }
}
