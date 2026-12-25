import { describe, expect, it } from "vitest";
import {
  browserClearVisualMemory,
  browserGetVisualMemorySnapshot,
  getBrowserARjsStatus,
  getBrowserMediaPipeStatus,
  getBrowserStandaloneHealth,
  getBrowserUltralyticsStatus,
} from "../vision/browserVisionEngine";
import { resolveLocalJarvisCommand } from "../vision/localJarvisBrain";
import { createProceduralBodyAccessory, createProceduralFaceAccessory } from "../vision/procedural3D";

describe("Frontend-Only Standalone Runtime", () => {
  it("resolves camera, filter, scale, mystic, creative studio, and query intents locally", () => {
    const compound = resolveLocalJarvisCommand(
      "open camera and put on cowboy hat and make it bigger",
      "none",
      1.0,
      "filters",
      "classic_black"
    );
    expect(compound.action_executed).toBe(true);
    expect(compound.actions?.map((a) => a.tool)).toEqual([
      "open_camera",
      "set_filter",
      "change_filter_scale",
    ]);
    expect(compound.actions?.[1].parameters.filter_id).toBe("cowboy_hat");
    expect(compound.actions?.[2].parameters.scale).toBe(1.15);

    const studio = resolveLocalJarvisCommand("activate air strings");
    expect(studio.actions?.[0]).toMatchObject({
      tool: "set_studio_experience",
      parameters: { experience: "air_strings" },
    });

    const mystic = resolveLocalJarvisCommand("mystic mode with lightning shield");
    expect(mystic.actions?.map((a) => a.tool)).toEqual([
      "set_mystic_mode",
      "set_mystic_element",
      "cast_mystic_spell",
    ]);

    const question = resolveLocalJarvisCommand("which sunglasses do you have?");
    expect(question.action_executed).toBe(false);
    expect(question.speech).toMatch(/3D Classic Glasses/i);
  });

  it("provides browser standalone health, lab statuses, visual memory, and procedural 3D meshes", () => {
    const health = getBrowserStandaloneHealth();
    expect(health.status).toBe("ok");
    expect(health.object_model_ready).toBe(true);
    expect(health.ocr_ready).toBe(true);

    expect(getBrowserUltralyticsStatus().tasks.pose.weight_present).toBe(true);
    expect(getBrowserMediaPipeStatus().models.face_detector.available).toBe(true);
    expect(getBrowserARjsStatus().capabilities.location_based_ar).toBe(true);

    expect(browserClearVisualMemory().cleared).toBe(true);
    expect(browserGetVisualMemorySnapshot().active_tracks).toEqual([]);

    const hat = createProceduralFaceAccessory("cowboy_hat");
    const crown = createProceduralFaceAccessory("kings_crown");
    const wings = createProceduralBodyAccessory("wings");
    expect(hat.children.length).toBeGreaterThan(0);
    expect(crown.children.length).toBeGreaterThan(0);
    expect(wings.children.length).toBeGreaterThan(0);
  });
});
