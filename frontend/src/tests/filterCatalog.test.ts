import { describe, expect, it } from "vitest";
import {
  AVAILABLE_3D_MODELS,
  BODY_ACCESSORY_IDS,
  CATALOG_POS_MAX,
  CATALOG_POS_MIN,
  CATALOG_SCALE_MAX,
  CATALOG_SCALE_MIN,
  FILTER_CYCLE,
  GLASSES_STYLE_OPTIONS,
  OVERLAY_2D_FILTERS,
  OVERLAY_2D_IDS,
} from "../vision/filterCatalog";

describe("filterCatalog", () => {
  it("exposes expected 3D, body, and 2D filter registries with unique IDs", () => {
    const allIds = [
      ...AVAILABLE_3D_MODELS.map((m) => m.id),
      ...OVERLAY_2D_FILTERS.map((o) => o.id),
    ];
    expect(new Set(allIds).size).toBe(allIds.length);
    expect(AVAILABLE_3D_MODELS.length).toBeGreaterThanOrEqual(20);
    expect(OVERLAY_2D_FILTERS.map((o) => o.id)).toEqual([
      "glasses",
      "hat_2d",
      "mustache_2d",
    ]);
    expect(BODY_ACCESSORY_IDS.has("wings")).toBe(true);
    expect(BODY_ACCESSORY_IDS.has("military_armor")).toBe(true);
    expect(OVERLAY_2D_IDS.has("mustache")).toBe(true);
  });

  it("ensures FILTER_CYCLE only references valid catalog filter IDs", () => {
    const validSet = new Set([
      ...AVAILABLE_3D_MODELS.map((m) => m.id),
      ...OVERLAY_2D_FILTERS.map((o) => o.id),
    ]);
    expect(FILTER_CYCLE.length).toBe(validSet.size);
    for (const id of FILTER_CYCLE) {
      expect(validSet.has(id)).toBe(true);
    }
  });

  it("defines canonical calibration bounds and glasses style options", () => {
    expect(CATALOG_SCALE_MIN).toBe(0.5);
    expect(CATALOG_SCALE_MAX).toBe(2.5);
    expect(CATALOG_POS_MIN).toBe(-0.5);
    expect(CATALOG_POS_MAX).toBe(0.5);
    expect(GLASSES_STYLE_OPTIONS.map((s) => s.id)).toEqual([
      "classic_black",
      "woodgrain",
      "gold_luxury",
      "cyber_tint",
    ]);
  });
});
