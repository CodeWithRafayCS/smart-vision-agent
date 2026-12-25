export type StudioExperienceId =
  | "none"
  | "air_strings"
  | "air_scribbles"
  | "cats_cradle"
  | "xray_mirror";

export interface AirStringsSnapshot {
  status: string;
  stringCount: number;
  songName: string | null;
  handsCount: number;
}

export type AirScribbleSound =
  | "acoustic_grand_piano"
  | "electric_piano_1"
  | "acoustic_guitar_nylon"
  | "marimba";

export interface AirScribblesSnapshot {
  status: string;
  playing: boolean;
  loopSeconds: number;
  sound: AirScribbleSound;
  strokeCount: number;
  handsCount: number;
}

export interface CatsCradleSnapshot {
  status: string;
  handsCount: number;
  stringsActive: boolean;
}

export type XRayLayerKey =
  | "skull"
  | "brain"
  | "muscles"
  | "eyes"
  | "outline"
  | "hands"
  | "labels";

export type XRayPreset = "skull" | "brain" | "muscles" | "all";
export type XRayRenderMode = "xray" | "solid";
export type XRayRevealMode = "whole" | "head" | "face";

export interface XRayFit {
  width: number;
  height: number;
  depth: number;
  x: number;
  y: number;
  z: number;
}

export interface XRayMirrorSnapshot {
  status: string;
  liveBadge: "SEARCHING FOR FACE" | "FACE LOCKED";
  faceLocked: boolean;
  handsCount: number;
  fps: number;
  layers: Record<XRayLayerKey, boolean>;
  preset: XRayPreset | null;
  fit: XRayFit;
  renderMode: XRayRenderMode;
  brightness: number;
  realThrough: number;
  edgeFeather: number;
  revealMode: XRayRevealMode;
  lensOn: boolean;
  debugDots: boolean;
}
