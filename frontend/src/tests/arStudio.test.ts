import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import {
  ANCHOR_CHIN,
  ANCHOR_FOREHEAD_TOP,
  ANCHOR_LEFT_EYE,
  ANCHOR_MOUTH_LEFT,
  ANCHOR_MOUTH_RIGHT,
  ANCHOR_PHILTRUM,
  ANCHOR_RIGHT_EYE,
  ClientOverlaySmoother,
  computeAdaptiveAlpha,
  computeGlassesPlacement,
  computeHatPlacement,
  computeMustachePlacement,
  shortestAngleDeltaDeg,
} from "../vision/arGeometry";
import { CanvasDrawer } from "../vision/canvasDrawer";
import { disposeObject3DResources } from "../vision/glasses3DManager";
import { Point2D } from "../vision/gestureRules";

function createFaceLandmarks(): Point2D[] {
  const lms: Point2D[] = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  lms[ANCHOR_LEFT_EYE] = { x: 0.42, y: 0.42, z: 0 };
  lms[ANCHOR_RIGHT_EYE] = { x: 0.58, y: 0.42, z: 0 };
  lms[ANCHOR_FOREHEAD_TOP] = { x: 0.5, y: 0.25, z: 0 };
  lms[ANCHOR_CHIN] = { x: 0.5, y: 0.72, z: 0 };
  lms[ANCHOR_PHILTRUM] = { x: 0.5, y: 0.56, z: 0 };
  lms[ANCHOR_MOUTH_LEFT] = { x: 0.45, y: 0.6, z: 0 };
  lms[ANCHOR_MOUTH_RIGHT] = { x: 0.55, y: 0.6, z: 0 };
  return lms;
}

describe("Phase 15 AR Studio Geometry, Smoothing & Disposal", () => {
  it("smooths angles across ±180° wraparound using shortest-arc delta", () => {
    expect(shortestAngleDeltaDeg(179, -179)).toBeCloseTo(2, 5);
    expect(shortestAngleDeltaDeg(-179, 179)).toBeCloseTo(-2, 5);
    expect(computeAdaptiveAlpha(0.1, 0.25, 0.75, 10)).toBeCloseTo(0.255, 3);
    expect(computeAdaptiveAlpha(20, 0.25, 0.75, 10)).toBeCloseTo(0.75, 3);

    const smoother = new ClientOverlaySmoother();
    const first = smoother.smooth(500, 300, 200, 179);
    expect(first.angle).toBeCloseTo(179, 3);

    const next = smoother.smooth(500, 300, 200, -179);
    // Shortest arc moves +2 deg (towards 180/-180), never snapping back through 0 deg
    expect(Math.abs(shortestAngleDeltaDeg(179, next.angle))).toBeLessThan(2);
    expect(next.angle).toBeGreaterThan(179);
  });

  it("aligns glasses, hat, and mustache proportionally across aspect ratios and guards invalid landmarks", () => {
    const lms = createFaceLandmarks();

    const w16x9 = computeGlassesPlacement(lms, 1920, 1080);
    const w4x3 = computeGlassesPlacement(lms, 640, 480);
    const wPort = computeGlassesPlacement(lms, 720, 1280);

    expect(w16x9.cx).toBeCloseTo(960, 1);
    expect(w4x3.cx).toBeCloseTo(320, 1);
    expect(wPort.cx).toBeCloseTo(360, 1);
    expect(w16x9.width).toBeGreaterThan(w4x3.width);

    const hat = computeHatPlacement(lms, 1920, 1080);
    expect(hat.cy).toBeLessThan(lms[ANCHOR_FOREHEAD_TOP].y * 1080);

    const stache = computeMustachePlacement(lms, 1920, 1080);
    expect(stache.cx).toBeCloseTo(960, 1);
    expect(stache.cy).toBeCloseTo(lms[ANCHOR_PHILTRUM].y * 1080, 1);

    // Invalid/empty landmarks return safe zero placement instead of throwing
    expect(computeGlassesPlacement([], 1920, 1080).width).toBe(0);
    expect(computeHatPlacement([], 1920, 1080).width).toBe(0);
    expect(computeMustachePlacement([], 1920, 1080).width).toBe(0);
  });

  it("guards 2D AR overlay rendering for broken images and applies smooth fade alpha", () => {
    const drawImage = vi.fn();
    const save = vi.fn();
    const restore = vi.fn();
    const fakeCtx = {
      save,
      restore,
      translate: vi.fn(),
      rotate: vi.fn(),
      drawImage,
      globalAlpha: 1,
    } as unknown as CanvasRenderingContext2D;

    const brokenImg = { complete: true, naturalWidth: 0, naturalHeight: 0 } as HTMLImageElement;
    CanvasDrawer.drawAROverlay(fakeCtx, brokenImg, 100, 100, 80, 0, 0.8);
    expect(drawImage).not.toHaveBeenCalled();

    const validImg = { complete: true, naturalWidth: 200, naturalHeight: 100 } as HTMLImageElement;
    CanvasDrawer.drawAROverlay(fakeCtx, validImg, 100, 100, 80, 10, 0);
    expect(drawImage).not.toHaveBeenCalled();

    CanvasDrawer.drawAROverlay(fakeCtx, validImg, 100, 100, 80, 10, 0.4);
    expect(drawImage).toHaveBeenCalledTimes(1);
    expect(fakeCtx.globalAlpha).toBeCloseTo(0.4, 3);
  });

  it("disposes Three.js geometries, materials, and textures once without double-disposal", () => {
    const root = new THREE.Group();
    const sharedGeom = new THREE.BoxGeometry(1, 1, 1);
    const sharedTex = new THREE.Texture();
    const sharedMat = new THREE.MeshStandardMaterial({ map: sharedTex });

    const geomSpy = vi.spyOn(sharedGeom, "dispose");
    const matSpy = vi.spyOn(sharedMat, "dispose");
    const texSpy = vi.spyOn(sharedTex, "dispose");

    const meshA = new THREE.Mesh(sharedGeom, sharedMat);
    const meshB = new THREE.Mesh(sharedGeom, sharedMat);
    root.add(meshA, meshB);

    disposeObject3DResources(root);

    expect(geomSpy).toHaveBeenCalledTimes(1);
    expect(matSpy).toHaveBeenCalledTimes(1);
    expect(texSpy).toHaveBeenCalledTimes(1);
  });
});
