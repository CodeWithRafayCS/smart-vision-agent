/**
 * Single canonical filter catalog & constraint loader for the browser client.
 * Reads from shared/config/filter_catalog.json (shared with backend tools.py & jarvis.py).
 */

import catalogData from "../../../shared/config/filter_catalog.json";

export type GlassesStyle = "classic_black" | "woodgrain" | "gold_luxury" | "cyber_tint";

export type ModelCategory =
  | "Hats & Caps"
  | "Glasses & Eyes"
  | "Masks & Helmets"
  | "Beards & Mustaches"
  | "Ears & Horns"
  | "Body & Wings";

export type AnchorType =
  | "head_top"
  | "forehead"
  | "eyes"
  | "nose_mouth"
  | "mustache"
  | "chin"
  | "face_full"
  | "ears"
  | "neck_body"
  | "back";

export interface Model3DConfig {
  id: string;
  name: string;
  category: ModelCategory;
  icon: string;
  url: string;
  anchor: AnchorType;
  /** Natural scaling relative to target facial measurement (1.0 = standard fit) */
  scaleMultiplier: number;
  /** Calibration rotation in degrees [X, Y, Z] */
  rotationOffset?: [number, number, number];
  /** Position offset in normalized face units [X, Y, Z] */
  positionOffset?: [number, number, number];
  /** Pivot offset inside bounding box [px, py, pz] normalized (-0.5 to 0.5) */
  pivotOffset?: [number, number, number];
  /** Optional list of mesh names to keep visible (for multi-item pack GLBs) */
  keepMeshNames?: string[];
}

export interface Overlay2DConfig {
  id: string;
  name: string;
  icon: string;
  imagePath: string;
}

export const CATALOG_SCALE_MIN: number = catalogData.scale_bounds.min;
export const CATALOG_SCALE_MAX: number = catalogData.scale_bounds.max;
export const CATALOG_POS_MIN: number = catalogData.position_bounds.min;
export const CATALOG_POS_MAX: number = catalogData.position_bounds.max;

export const GLASSES_STYLE_OPTIONS = catalogData.glasses_styles as ReadonlyArray<{
  id: GlassesStyle;
  name: string;
}>;

const MODELS_BASE_URL = (import.meta.env.VITE_MODELS_BASE_URL || "").replace(/\/+$/, "");

/**
 * Resolves a `/models/...` asset URL using `VITE_MODELS_BASE_URL` when configured
 * for external/CDN static hosting. Defaults to the same-origin `/models/...` path.
 */
export function resolveModelUrl(url: string): string {
  if (!MODELS_BASE_URL || !url.startsWith("/models/")) {
    return url;
  }
  return `${MODELS_BASE_URL}${url.slice("/models".length)}`;
}

export const AVAILABLE_3D_MODELS: Model3DConfig[] = catalogData.filters
  .filter((item) => item.kind === "3d" || item.kind === "body")
  .map((item) => ({
    id: item.id,
    name: item.name,
    category: item.category as ModelCategory,
    icon: item.icon,
    url: resolveModelUrl(item.url as string),
    anchor: item.anchor as AnchorType,
    scaleMultiplier: item.scaleMultiplier as number,
    rotationOffset: item.rotationOffset as [number, number, number] | undefined,
    positionOffset: item.positionOffset as [number, number, number] | undefined,
    pivotOffset: item.pivotOffset as [number, number, number] | undefined,
    keepMeshNames: item.keepMeshNames as string[] | undefined,
  }));

export const OVERLAY_2D_FILTERS: Overlay2DConfig[] = catalogData.filters
  .filter((item) => item.kind === "2d")
  .map((item) => ({
    id: item.id,
    name: item.name,
    icon: item.icon,
    imagePath: item.imagePath as string,
  }));

export const FILTER_CYCLE: string[] = [...catalogData.filter_cycle];

export const BODY_ACCESSORY_IDS = new Set<string>(
  catalogData.filters.filter((item) => item.kind === "body").map((item) => item.id)
);

export const OVERLAY_2D_IDS = new Set<string>([
  ...OVERLAY_2D_FILTERS.map((f) => f.id),
  "mustache",
]);
