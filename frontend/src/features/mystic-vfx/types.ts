export type SpellId =
  | "none"
  | "mandala"
  | "energy_core"
  | "energy_beam"
  | "shield"
  | "portal"
  | "repulsor"
  | "web"
  | "lightning"
  | "carousel"
  | "assembly";

export type ElementId =
  | "arcane"
  | "fire"
  | "ice"
  | "lightning"
  | "water"
  | "wind";

export type QualityLevel = "low" | "medium" | "high";

export type MysticGesture =
  | "none"
  | "open_palm"
  | "closed_fist"
  | "index_point"
  | "two_hands_facing"
  | "pinch"
  | "wrist_rotate"
  | "two_hands_apart"
  | "circular_motion"
  | "forward_push";

export type GesturePhase = "IDLE" | "CHARGING" | "ACTIVE" | "COOLDOWN";

export interface HandLandmark {
  x: number;
  y: number;
  z: number;
}

export interface ElementPalette {
  id: ElementId;
  label: string;
  primary: string;
  secondary: string;
  core: string;
  glow: string;
  particleColor: string;
  gravityY: number;
  sparkJitter: number;
}

export interface SpellDefinition {
  id: SpellId;
  label: string;
  shortLabel: string;
  description: string;
  defaultGesture: MysticGesture | null;
  requiresTwoHands?: boolean;
  interactive?: boolean;
}

export interface QualityPreset {
  level: QualityLevel;
  label: string;
  overlayWidth: number;
  overlayHeight: number;
  maxParticles: number;
  glowPasses: 1 | 2;
  runeSegments: number;
  lightningDepth: number;
  targetFps: number;
}

export interface HandClassification {
  gesture: MysticGesture;
  confidence: number;
  handedness: "left" | "right" | "both" | "unknown";
  wristAngle: number;
  handCenter: { x: number; y: number; z: number };
  indexTip: { x: number; y: number; z: number };
  palmScale: number;
  secondaryCenter: { x: number; y: number; z: number } | null;
  handDistance: number;
  spreadVelocity: number;
  aimDir: { x: number; y: number };
  pinchActive: boolean;
  pinchPoint: { x: number; y: number; z: number } | null;
  depthDelta: number;
  horizontalVelocity: number;
}

export interface MysticSnapshot {
  enabled: boolean;
  activeSpell: SpellId;
  element: ElementId;
  quality: QualityLevel;
  intensity: number;
  gesture: MysticGesture;
  gesturePhase: GesturePhase;
  gestureConfidence: number;
  handedness: "left" | "right" | "both" | "unknown";
  handsDetected?: number;
  trackingError?: string | null;
  chargeLevel: number;
  portalScale: number;
  rotationRad: number;
  particleCount: number;
  fps: number;
  recommendedQuality?: QualityLevel | null;
  gestureLocked?: boolean;
  shakeAmount: number;
  webgpuSupported: boolean;
  sanctumGesture?: string;
  comboLabel?: string;
  placedCount?: number;
  duelActive?: boolean;
  duelHp?: number;
  duelScore?: number;
  audioEnabled?: boolean;
}
