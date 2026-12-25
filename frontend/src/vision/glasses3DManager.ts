/**
 * Three.js 3D Face Filter AR Manager.
 * Dynamically loads, normalizes, and fits 3D models onto detected MediaPipe face landmarks.
 * Automatically adjusts model scale, orientation (using facial transformation matrix & 6-DoF basis),
 * anatomical placement, and depth occlusion in real-time.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { computeAdaptiveAlpha } from "./arGeometry";
import {
  AVAILABLE_3D_MODELS,
  AnchorType,
  CATALOG_POS_MAX,
  CATALOG_POS_MIN,
  CATALOG_SCALE_MAX,
  CATALOG_SCALE_MIN,
  GlassesStyle,
  Model3DConfig,
  ModelCategory,
  resolveModelUrl,
} from "./filterCatalog";
import { createProceduralFaceAccessory } from "./procedural3D";

const OPTIONAL_3D_HOSTED =
  import.meta.env.DEV ||
  (typeof __OPTIONAL_3D_MODELS_HOSTED__ !== "undefined" && __OPTIONAL_3D_MODELS_HOSTED__);

const TEXTURE_SLOTS = [
  "map",
  "normalMap",
  "roughnessMap",
  "metalnessMap",
  "emissiveMap",
  "aoMap",
  "alphaMap",
] as const;

/**
 * Safely disposes all Three.js geometries, materials, and texture maps under `root`
 * without double-disposing shared references.
 */
export function disposeObject3DResources(root: THREE.Object3D): void {
  const disposedGeometries = new Set<THREE.BufferGeometry>();
  const disposedMaterials = new Set<THREE.Material>();
  const disposedTextures = new Set<THREE.Texture>();

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    if (mesh.geometry && !disposedGeometries.has(mesh.geometry)) {
      disposedGeometries.add(mesh.geometry);
      mesh.geometry.dispose();
    }
    const mats = Array.isArray(mesh.material)
      ? mesh.material
      : mesh.material
      ? [mesh.material]
      : [];
    for (const mat of mats) {
      if (disposedMaterials.has(mat)) continue;
      disposedMaterials.add(mat);
      const record = mat as unknown as Record<string, unknown>;
      for (const slot of TEXTURE_SLOTS) {
        const tex = record[slot];
        if (tex && typeof (tex as THREE.Texture).dispose === "function") {
          const texture = tex as THREE.Texture;
          if (!disposedTextures.has(texture)) {
            disposedTextures.add(texture);
            texture.dispose();
          }
        }
      }
      mat.dispose();
    }
  });
}

function disposeMaterialInstance(mat: THREE.Material | THREE.Material[] | null | undefined, keepTex?: THREE.Texture | null): void {
  if (!mat) return;
  const list = Array.isArray(mat) ? mat : [mat];
  for (const m of list) {
    const record = m as unknown as Record<string, unknown>;
    for (const slot of TEXTURE_SLOTS) {
      const tex = record[slot];
      if (
        tex &&
        tex !== keepTex &&
        typeof (tex as THREE.Texture).dispose === "function"
      ) {
        (tex as THREE.Texture).dispose();
      }
    }
    m.dispose();
  }
}

export type { AnchorType, GlassesStyle, Model3DConfig, ModelCategory };
export { AVAILABLE_3D_MODELS };

export interface HeadPoseTelemetry {
  isTracking: boolean;
  pitchDeg: number;
  yawDeg: number;
  rollDeg: number;
  scale: number;
  fps: number;
  modelReady: boolean;
  modelLoading: boolean;
  activeModelId: string;
  activeModelName: string;
  activeAnchor: string;
  trackingSource: "matrix" | "landmarks";
}

// MediaPipe landmark indices
const LM_FOREHEAD_TOP = 10;
const LM_FOREHEAD_MID = 9;
const LM_NOSE_BRIDGE = 168;
const LM_NOSE_TIP = 4;
const LM_LEFT_EYE_OUTER = 33;
const LM_LEFT_EYE_INNER = 133;
const LM_RIGHT_EYE_OUTER = 263;
const LM_RIGHT_EYE_INNER = 362;
const LM_LEFT_EAR = 234;
const LM_RIGHT_EAR = 454;
const LM_CHIN = 152;
const LM_PHILTRUM = 164;
const LM_LEFT_MOUTH = 61;
const LM_RIGHT_MOUTH = 291;

export class Glasses3DManager {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;

  // Root container placed and rotated by head tracking
  private filterRoot: THREE.Group = new THREE.Group();

  // Anatomical Head Occluder (Depth Mask)
  private headOccluderMesh: THREE.Mesh | null = null;
  private occluderEnabled: boolean = true;

  // Active Model State
  private activeModelId: string = "glasses3d";
  private activeConfig: Model3DConfig = AVAILABLE_3D_MODELS.find((m) => m.id === "glasses3d")!;
  private modelLoaded: boolean = false;
  private modelLoading: boolean = false;

  // In-memory model cache & in-flight deduplication
  private static readonly MAX_CACHED_MODELS = 4;
  private modelCache = new Map<string, THREE.Group>();
  private inFlightLoads = new Map<string, Promise<void>>();
  private modelRequestSeq = 0;
  private contextLost = false;
  private handleContextLost: ((ev: Event) => void) | null = null;
  private handleContextRestored: (() => void) | null = null;

  // Classic finishes support
  private frameMesh: THREE.Mesh | null = null;
  private handlesMesh: THREE.Mesh | null = null;
  private lensesMesh: THREE.Mesh | null = null;
  private woodTexture: THREE.Texture | null = null;
  private currentStyle: GlassesStyle = "classic_black";

  // Calibration Multipliers
  private userSizeMultiplier: number = 1.0;
  private userHeightOffset: number = 0.0;
  private userDepthOffset: number = 0.0;

  // Tracking state & temporal smoothing (reusable scratch objects eliminate per-frame GC churn)
  private smoothedPos = new THREE.Vector3();
  private smoothedQuat = new THREE.Quaternion();
  private smoothedScale = new THREE.Vector3(1, 1, 1);
  private acquisitionBlend = 1.0;
  private hasFirstPose = false;
  private isCurrentlyTracking = false;
  private lostFramesCount = 0;
  private readonly maxGraceFrames = 6;
  private readonly scratchPts = Array.from({ length: 14 }, () => new THREE.Vector3());
  private readonly scratchEyeRight = new THREE.Vector3();
  private readonly scratchEarRight = new THREE.Vector3();
  private readonly scratchRight = new THREE.Vector3();
  private readonly scratchFaceUp = new THREE.Vector3();
  private readonly scratchForward = new THREE.Vector3();
  private readonly scratchUp = new THREE.Vector3();
  private readonly scratchTargetPos = new THREE.Vector3();
  private readonly scratchTargetScale = new THREE.Vector3();
  private readonly scratchHeadCenter = new THREE.Vector3();
  private readonly scratchMat4 = new THREE.Matrix4();
  private readonly scratchQuat = new THREE.Quaternion();
  private readonly scratchEuler = new THREE.Euler(0, 0, 0, "YXZ");

  // Telemetry
  private lastPitch = 0;
  private lastYaw = 0;
  private lastRoll = 0;
  private lastScaleVal = 0;
  private lastTrackingSource: "matrix" | "landmarks" = "landmarks";

  // Performance tracking
  private frameCount = 0;
  private lastFpsTime = performance.now();
  private currentFps = 0;

  private readonly cameraFov = 63;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.scene = new THREE.Scene();

    const aspect = canvas.width > 0 && canvas.height > 0 ? canvas.width / canvas.height : 1.333;
    this.camera = new THREE.PerspectiveCamera(this.cameraFov, aspect, 0.1, 5000);
    this.updateCameraPosition(canvas.width || 640, canvas.height || 480);

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: false,
    });
    this.renderer.setClearColor(0x000000, 0);
    // Keep 1:1 pixel ratio so 1080p overlay rendering stays fast and responsive
    this.renderer.setPixelRatio(1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.setSize(canvas.width || 640, canvas.height || 480, false);

    this.setupLighting();
    this.setupHeadOccluder();

    this.scene.add(this.filterRoot);
    this.filterRoot.visible = false;

    // Handle WebGL context loss/recovery cleanly
    this.handleContextLost = (ev: Event) => {
      ev.preventDefault();
      this.contextLost = true;
    };
    this.handleContextRestored = () => {
      this.contextLost = false;
      this.renderer.setSize(this.canvas.width || 640, this.canvas.height || 480, false);
    };
    this.canvas.addEventListener("webglcontextlost", this.handleContextLost);
    this.canvas.addEventListener("webglcontextrestored", this.handleContextRestored);
    // Defer GLB model loading until the user actually selects a 3D filter (M-9)
  }

  private touchModelCache(id: string, group: THREE.Group): void {
    if (this.modelCache.has(id)) {
      this.modelCache.delete(id);
    }
    this.modelCache.set(id, group);
    this.evictOverflowModels();
  }

  private evictOverflowModels(): void {
    while (this.modelCache.size > Glasses3DManager.MAX_CACHED_MODELS) {
      let victimKey: string | null = null;
      for (const k of this.modelCache.keys()) {
        if (k !== this.activeModelId) {
          victimKey = k;
          break;
        }
      }
      if (!victimKey) break;
      const victim = this.modelCache.get(victimKey);
      this.modelCache.delete(victimKey);
      if (victim) {
        if (victimKey === "glasses3d") {
          this.frameMesh = null;
          this.handlesMesh = null;
          this.lensesMesh = null;
        }
        disposeObject3DResources(victim);
      }
    }
  }

  private setupLighting(): void {
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x3b2f2a, 1.05);
    this.scene.add(hemiLight);

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.9);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 2.2);
    dirLight1.position.set(0, 120, 260);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 1.1);
    dirLight2.position.set(-180, 50, 150);
    this.scene.add(dirLight2);

    const dirLight3 = new THREE.DirectionalLight(0xfde68a, 0.95);
    dirLight3.position.set(180, -40, 150);
    this.scene.add(dirLight3);
  }

  /**
   * Anatomical 3D head volume occluder mesh (renders colorWrite: false, depthWrite: true).
   * Naturally clips accessory parts (e.g. glasses arms, hat interior) that pass behind the human skull.
   */
  private setupHeadOccluder(): void {
    // Ellipsoid skull approximation (width 1.0, height 1.25, depth 1.1)
    const geom = new THREE.SphereGeometry(0.5, 24, 20);
    geom.scale(1.0, 1.25, 1.1);

    const mat = new THREE.MeshBasicMaterial({
      colorWrite: false,
      depthWrite: true,
    });

    this.headOccluderMesh = new THREE.Mesh(geom, mat);
    this.headOccluderMesh.renderOrder = 0;
    this.scene.add(this.headOccluderMesh);
    this.headOccluderMesh.visible = false;
  }

  private updateCameraPosition(width: number, height: number): void {
    const safeH = Math.max(height, 1);
    const safeW = Math.max(width, 1);
    this.camera.aspect = safeW / safeH;
    const vFovRad = (this.cameraFov * Math.PI) / 180;
    const dist = safeH / 2 / Math.tan(vFovRad / 2);
    this.camera.position.set(0, 0, dist);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
  }

  public async setModel(modelId: string): Promise<void> {
    const config = AVAILABLE_3D_MODELS.find((m) => m.id === modelId);
    if (!config) {
      console.warn(`[Glasses3DManager] Unknown 3D model id: ${modelId}`);
      return;
    }

    const reqId = ++this.modelRequestSeq;
    this.activeModelId = modelId;
    this.activeConfig = config;
    this.hasFirstPose = false;

    if (this.modelCache.has(modelId)) {
      const cached = this.modelCache.get(modelId)!;
      this.touchModelCache(modelId, cached);
      this.filterRoot.clear();
      this.filterRoot.add(cached);

      if (modelId === "glasses3d") {
        this.inspectGlassesMeshes(cached);
        this.applyCurrentStyle();
      }

      this.modelLoaded = true;
      this.modelLoading = false;
      return;
    }

    if (this.inFlightLoads.has(modelId)) {
      this.modelLoading = true;
      await this.inFlightLoads.get(modelId);
      if (this.modelRequestSeq === reqId && this.modelCache.has(modelId)) {
        const cached = this.modelCache.get(modelId)!;
        this.filterRoot.clear();
        this.filterRoot.add(cached);
        if (modelId === "glasses3d") {
          this.inspectGlassesMeshes(cached);
          this.applyCurrentStyle();
        }
        this.modelLoaded = true;
        this.modelLoading = false;
      }
      return;
    }

    this.modelLoading = true;
    this.modelLoaded = false;

    const loadPromise = new Promise<void>((resolve) => {
      const finalizeScene = (rawScene: THREE.Group, skipCalibrationRotation: boolean) => {
        // Apply calibration rotation BEFORE measuring bounds so pivot & scale axes match camera space
        const rotGroup = new THREE.Group();
        rotGroup.add(rawScene);
        if (!skipCalibrationRotation && config.rotationOffset) {
          const [rx, ry, rz] = config.rotationOffset;
          rotGroup.rotation.set(
            (rx * Math.PI) / 180,
            (ry * Math.PI) / 180,
            (rz * Math.PI) / 180
          );
        }
        rotGroup.updateMatrixWorld(true);

        const bbox = new THREE.Box3();
        rotGroup.traverse((child) => {
          if ((child as THREE.Mesh).isMesh && child.visible) {
            bbox.expandByObject(child);
          }
        });
        if (bbox.isEmpty()) {
          bbox.setFromObject(rotGroup);
        }

        const size = new THREE.Vector3();
        bbox.getSize(size);
        const center = new THREE.Vector3();
        bbox.getCenter(center);

        const primaryDim = size.x > 0.001 ? size.x : Math.max(size.y, size.z, 0.001);
        const normScale = 1.0 / primaryDim;

        const pivotGroup = new THREE.Group();
        const normalizedGroup = new THREE.Group();

        const pivot = config.pivotOffset || [0, 0, 0];
        rotGroup.position.set(
          -(center.x + pivot[0] * size.x),
          -(center.y + pivot[1] * size.y),
          -(center.z + pivot[2] * size.z)
        );

        normalizedGroup.add(rotGroup);
        normalizedGroup.scale.set(normScale, normScale, normScale);
        pivotGroup.add(normalizedGroup);

        if (modelId === "glasses3d") {
          this.inspectGlassesMeshes(pivotGroup);
        }

        this.touchModelCache(modelId, pivotGroup);

        // Only attach to scene if this is still the latest requested model
        if (this.modelRequestSeq === reqId) {
          this.filterRoot.clear();
          this.filterRoot.add(pivotGroup);
          if (modelId === "glasses3d") {
            this.applyCurrentStyle();
          }
          this.modelLoaded = true;
          this.modelLoading = false;
        }
        resolve();
      };

      // In static/Vercel deployments without external 3D asset hosting, render procedural 3D immediately (zero 404s)
      if (!OPTIONAL_3D_HOSTED) {
        finalizeScene(createProceduralFaceAccessory(modelId === "glasses3d" ? "free_sunglasses" : modelId), true);
        return;
      }

      const loader = new GLTFLoader();

      if (modelId === "glasses3d" && !this.woodTexture) {
        const texLoader = new THREE.TextureLoader();
        texLoader.load(
          resolveModelUrl("/models/glasses/textures/brown_wood_panel_20131024_1589026876.jpg"),
          (tex) => {
            tex.wrapS = THREE.RepeatWrapping;
            tex.wrapT = THREE.RepeatWrapping;
            tex.repeat.set(2, 2);
            this.woodTexture = tex;
            if (this.activeModelId === "glasses3d" && this.currentStyle === "woodgrain") {
              this.applyCurrentStyle();
            }
          },
          undefined,
          (err) => console.warn("[Glasses3DManager] Texture warning:", err)
        );
      }

      loader.load(
        config.url,
        (gltf) => {
          const rawScene = gltf.scene;

          // Isolate single wearable mesh when loading multi-item pack GLBs
          const keepSet = config.keepMeshNames ? new Set(config.keepMeshNames) : null;
          rawScene.traverse((child) => {
            if ((child as THREE.Mesh).isMesh) {
              const mesh = child as THREE.Mesh;
              if (keepSet && !keepSet.has(mesh.name)) {
                mesh.visible = false;
                return;
              }
              mesh.renderOrder = 1;
              if (mesh.material) {
                const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
                materials.forEach((mat) => {
                  mat.side = THREE.DoubleSide;
                });
              }
            }
          });

          finalizeScene(rawScene, false);
        },
        undefined,
        () => {
          console.info(
            `[Glasses3DManager] 3D GLB unavailable for ${config.name}; using built-in procedural 3D mesh.`
          );
          finalizeScene(createProceduralFaceAccessory(modelId === "glasses3d" ? "free_sunglasses" : modelId), true);
        }
      );
    }).finally(() => {
      this.inFlightLoads.delete(modelId);
    });

    this.inFlightLoads.set(modelId, loadPromise);
    return loadPromise;
  }

  private inspectGlassesMeshes(group: THREE.Group): void {
    this.frameMesh = null;
    this.handlesMesh = null;
    this.lensesMesh = null;

    group.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        if (mesh.name === "Frame") {
          this.frameMesh = mesh;
        } else if (mesh.name === "Handles") {
          this.handlesMesh = mesh;
        } else if (mesh.name === "Glasses") {
          this.lensesMesh = mesh;
        }
      }
    });
  }

  public async initModel(): Promise<void> {
    if (this.modelLoaded) return;
    return this.setModel(this.activeModelId);
  }

  public setStyle(style: GlassesStyle): void {
    this.currentStyle = style;
    this.applyCurrentStyle();
  }

  public getStyle(): GlassesStyle {
    return this.currentStyle;
  }

  public setSizeMultiplier(multiplier: number): void {
    this.userSizeMultiplier = Math.max(CATALOG_SCALE_MIN, Math.min(multiplier, CATALOG_SCALE_MAX));
  }

  public getSizeMultiplier(): number {
    return this.userSizeMultiplier;
  }

  public setHeightOffset(offset: number): void {
    this.userHeightOffset = Math.max(CATALOG_POS_MIN, Math.min(offset, CATALOG_POS_MAX));
  }

  public getHeightOffset(): number {
    return this.userHeightOffset;
  }

  public setDepthOffset(offset: number): void {
    this.userDepthOffset = Math.max(CATALOG_POS_MIN, Math.min(offset, CATALOG_POS_MAX));
  }

  public getDepthOffset(): number {
    return this.userDepthOffset;
  }

  public resetCalibration(): void {
    this.userSizeMultiplier = 1.0;
    this.userHeightOffset = 0.0;
    this.userDepthOffset = 0.0;
    this.hasFirstPose = false;
  }

  private applyCurrentStyle(): void {
    if (this.activeModelId !== "glasses3d") return;

    if (this.lensesMesh) {
      let lensColor = 0x111622;
      let lensRoughness = 0.05;
      let lensMetalness = 0.85;
      let lensOpacity = 0.72;

      if (this.currentStyle === "cyber_tint") {
        lensColor = 0x00f0ff;
        lensOpacity = 0.55;
        lensRoughness = 0.02;
        lensMetalness = 0.95;
      } else if (this.currentStyle === "gold_luxury") {
        lensColor = 0x2a2215;
        lensOpacity = 0.78;
        lensRoughness = 0.08;
      }

      disposeMaterialInstance(this.lensesMesh.material, this.woodTexture);
      this.lensesMesh.material = new THREE.MeshStandardMaterial({
        color: lensColor,
        roughness: lensRoughness,
        metalness: lensMetalness,
        transparent: true,
        opacity: lensOpacity,
        depthWrite: true,
      });
    }

    const applyToFrameAndHandles = (mat: THREE.Material) => {
      if (this.frameMesh) {
        disposeMaterialInstance(this.frameMesh.material, this.woodTexture);
        this.frameMesh.material = mat.clone();
      }
      if (this.handlesMesh) {
        disposeMaterialInstance(this.handlesMesh.material, this.woodTexture);
        this.handlesMesh.material = mat.clone();
      }
      mat.dispose();
    };

    if (this.currentStyle === "woodgrain" && this.woodTexture) {
      applyToFrameAndHandles(
        new THREE.MeshStandardMaterial({
          map: this.woodTexture,
          roughness: 0.45,
          metalness: 0.05,
          color: 0xb58055,
        })
      );
    } else if (this.currentStyle === "gold_luxury") {
      applyToFrameAndHandles(
        new THREE.MeshStandardMaterial({
          color: 0xdeb841,
          roughness: 0.18,
          metalness: 0.9,
          emissive: 0x110c02,
        })
      );
    } else if (this.currentStyle === "cyber_tint") {
      applyToFrameAndHandles(
        new THREE.MeshStandardMaterial({
          color: 0x080b12,
          roughness: 0.2,
          metalness: 0.8,
          emissive: 0x003344,
        })
      );
    } else {
      applyToFrameAndHandles(
        new THREE.MeshStandardMaterial({
          color: 0x16171a,
          roughness: 0.28,
          metalness: 0.15,
        })
      );
    }
  }

  /**
   * Update 3D model position, orientation, and scale in real-time from face landmarks
   * and optional hardware facial transformation matrix.
   */
  public updateTracking(
    landmarks: { x: number; y: number; z?: number }[] | null,
    canvasW: number,
    canvasH: number,
    facialTransformationMatrix?: number[] | Float32Array | null,
    mouthOpenScore: number = 0.0
  ): void {
    this.frameCount++;
    const now = performance.now();
    if (now - this.lastFpsTime >= 1000) {
      this.currentFps = Math.round((this.frameCount * 1000) / (now - this.lastFpsTime));
      this.frameCount = 0;
      this.lastFpsTime = now;
    }

    if (this.canvas.width !== canvasW || this.canvas.height !== canvasH) {
      this.resize(canvasW, canvasH);
    }

    if (!landmarks || landmarks.length < 468 || !this.modelLoaded) {
      this.lostFramesCount++;
      if (this.lostFramesCount > this.maxGraceFrames) {
        this.isCurrentlyTracking = false;
        this.hasFirstPose = false;
        this.acquisitionBlend = 0.86;
        this.filterRoot.visible = false;
        if (this.headOccluderMesh) this.headOccluderMesh.visible = false;
      } else if (this.isCurrentlyTracking && this.modelLoaded) {
        // Gentle scale fade during brief grace hold prevents abrupt pop-out flicker
        const graceFactor = Math.max(0.88, 1 - this.lostFramesCount * 0.02);
        this.filterRoot.scale.copy(this.smoothedScale).multiplyScalar(graceFactor);
      }
      return;
    }

    const wasTracking = this.isCurrentlyTracking;
    this.lostFramesCount = 0;
    this.isCurrentlyTracking = true;
    this.filterRoot.visible = true;
    if (!wasTracking) {
      this.acquisitionBlend = 0.86;
    } else {
      this.acquisitionBlend = Math.min(1.0, this.acquisitionBlend + (1.0 - this.acquisitionBlend) * 0.35);
    }

    const writePx = (
      out: THREE.Vector3,
      lm: { x: number; y: number; z?: number }
    ): THREE.Vector3 => {
      const zVal = lm.z ?? 0;
      return out.set(
        (lm.x - 0.5) * canvasW,
        -(lm.y - 0.5) * canvasH,
        -zVal * canvasW
      );
    };

    const pForehead = writePx(this.scratchPts[0], landmarks[LM_FOREHEAD_TOP]);
    const pForeheadMid = writePx(this.scratchPts[1], landmarks[LM_FOREHEAD_MID]);
    const pNoseBridge = writePx(this.scratchPts[2], landmarks[LM_NOSE_BRIDGE]);
    const pLeftEye = writePx(this.scratchPts[3], landmarks[LM_LEFT_EYE_OUTER]);
    const pLeftEyeInner = writePx(this.scratchPts[4], landmarks[LM_LEFT_EYE_INNER]);
    const pRightEye = writePx(this.scratchPts[5], landmarks[LM_RIGHT_EYE_OUTER]);
    const pRightEyeInner = writePx(this.scratchPts[6], landmarks[LM_RIGHT_EYE_INNER]);
    const pLeftEar = writePx(this.scratchPts[7], landmarks[LM_LEFT_EAR]);
    const pRightEar = writePx(this.scratchPts[8], landmarks[LM_RIGHT_EAR]);
    const pPhiltrum = writePx(this.scratchPts[9], landmarks[LM_PHILTRUM]);
    const pChin = writePx(this.scratchPts[10], landmarks[LM_CHIN]);
    const pLeftMouth = writePx(this.scratchPts[11], landmarks[LM_LEFT_MOUTH]);
    const pRightMouth = writePx(this.scratchPts[12], landmarks[LM_RIGHT_MOUTH]);
    const pNoseTip = writePx(this.scratchPts[13], landmarks[LM_NOSE_TIP]);

    // Face measurements
    const earDist = pLeftEar.distanceTo(pRightEar);
    const eyeDist = pLeftEye.distanceTo(pRightEye);
    const faceHeight = pForehead.distanceTo(pChin);
    const mouthWidth = pLeftMouth.distanceTo(pRightMouth);
    const faceWidth = earDist > 10.0 ? earDist : eyeDist * 1.5;

    if (!Number.isFinite(faceWidth) || !Number.isFinite(faceHeight) || faceWidth < 8 || faceHeight < 8) {
      return;
    }

    // 3D Head Orientation Basis directly in landmark pixel space (1:1 roll/yaw/pitch alignment)
    const eyeRight = this.scratchEyeRight.subVectors(pRightEye, pLeftEye).normalize();
    const earRight = this.scratchEarRight.subVectors(pRightEar, pLeftEar).normalize();
    const rightVec = this.scratchRight
      .set(0, 0, 0)
      .addScaledVector(eyeRight, 0.75)
      .addScaledVector(earRight, 0.25)
      .normalize();

    // Use balanced forehead-to-chin & glabella-to-philtrum up vector so neutral posture has flat pitch
    const faceUp = this.scratchFaceUp
      .subVectors(pForehead, pChin)
      .normalize()
      .addScaledVector(this.scratchEyeRight.subVectors(pForeheadMid, pPhiltrum).normalize(), 0.5)
      .normalize();
    const forwardVec = this.scratchForward.crossVectors(rightVec, faceUp);
    if (forwardVec.lengthSq() < 1e-6) return;
    forwardVec.normalize();
    const upVec = this.scratchUp.crossVectors(forwardVec, rightVec).normalize();

    this.scratchMat4.makeBasis(rightVec, upVec, forwardVec);
    const targetQuat = this.scratchQuat.setFromRotationMatrix(this.scratchMat4);
    this.lastTrackingSource = "landmarks";
    void facialTransformationMatrix;

    const euler = this.scratchEuler.setFromQuaternion(targetQuat, "YXZ");
    this.lastPitch = (euler.x * 180) / Math.PI;
    this.lastYaw = (euler.y * 180) / Math.PI;
    this.lastRoll = (euler.z * 180) / Math.PI;

    // Position and scale by anatomical anchor
    const config = this.activeConfig;
    const targetPos = this.scratchTargetPos.set(0, 0, 0);
    let baseWidth = faceWidth;

    switch (config.anchor) {
      case "head_top": {
        baseWidth = faceWidth * 1.12;
        // Landmark 10 is on the forehead, below the crown. Place the wearable above it
        // so its normalized lower edge sits on the head instead of across the face.
        targetPos
          .copy(pForehead)
          .addScaledVector(upVec, faceHeight * 0.12)
          .addScaledVector(forwardVec, -faceWidth * 0.20);
        break;
      }

      case "forehead": {
        baseWidth = faceWidth * 0.45;
        targetPos
          .copy(pForehead)
          .addScaledVector(forwardVec, faceWidth * 0.04)
          .addScaledVector(upVec, -faceHeight * 0.04);
        break;
      }

      case "eyes": {
        baseWidth = eyeDist * 1.44;
        targetPos
          .addVectors(pLeftEyeInner, pRightEyeInner)
          .multiplyScalar(0.5)
          .lerp(pNoseBridge, 0.45);
        break;
      }

      case "nose_mouth": {
        baseWidth = faceWidth * 0.96;
        targetPos
          .copy(pNoseTip)
          .addScaledVector(forwardVec, faceWidth * 0.02)
          .addScaledVector(upVec, -faceHeight * 0.14);
        break;
      }

      case "mustache": {
        baseWidth = mouthWidth * 1.35;
        targetPos
          .copy(pPhiltrum)
          .addScaledVector(forwardVec, faceWidth * 0.04)
          .addScaledVector(upVec, faceHeight * 0.015);
        break;
      }

      case "chin": {
        baseWidth = faceWidth * 0.92;
        const jawOffset = mouthOpenScore * faceHeight * 0.08;
        targetPos
          .copy(pChin)
          .addScaledVector(forwardVec, faceWidth * 0.03)
          .addScaledVector(upVec, faceHeight * 0.12 - jawOffset);
        break;
      }

      case "face_full": {
        baseWidth = faceWidth * 1.12;
        targetPos
          .addVectors(pNoseBridge, pPhiltrum)
          .multiplyScalar(0.5)
          .addScaledVector(forwardVec, faceWidth * 0.04);
        break;
      }

      case "ears": {
        baseWidth = faceWidth * 1.16;
        targetPos
          .addVectors(pLeftEar, pRightEar)
          .multiplyScalar(0.5)
          .addScaledVector(upVec, faceHeight * 0.02)
          .addScaledVector(forwardVec, -faceWidth * 0.15);
        break;
      }

      case "neck_body": {
        baseWidth = faceWidth * 2.2;
        targetPos
          .copy(pChin)
          .addScaledVector(upVec, -faceHeight * 0.35)
          .addScaledVector(forwardVec, -faceWidth * 0.1);
        break;
      }

      case "back": {
        baseWidth = faceWidth * 3.4;
        targetPos
          .copy(pChin)
          .addScaledVector(upVec, -faceHeight * 0.1)
          .addScaledVector(forwardVec, -faceWidth * 0.65);
        break;
      }

      default:
        targetPos.copy(pNoseBridge);
    }

    if (config.positionOffset) {
      const [dx, dy, dz] = config.positionOffset;
      targetPos
        .addScaledVector(rightVec, dx * faceWidth)
        .addScaledVector(upVec, dy * faceHeight)
        .addScaledVector(forwardVec, dz * faceWidth);
    }

    targetPos
      .addScaledVector(upVec, this.userHeightOffset * faceHeight)
      .addScaledVector(forwardVec, this.userDepthOffset * faceWidth);

    // Compensate perspective foreshortening so (x, y) stays locked on exact facial pixels at any Z
    const camDist = this.camera.position.z || 1000;
    const clampedZ = Math.max(-camDist * 0.4, Math.min(targetPos.z, camDist * 0.4));
    const perspFactor = (camDist - clampedZ) / camDist;
    targetPos.x *= perspFactor;
    targetPos.y *= perspFactor;
    targetPos.z = clampedZ;

    const targetModelScale = baseWidth * config.scaleMultiplier * this.userSizeMultiplier * perspFactor;
    const targetScale = this.scratchTargetScale.set(
      targetModelScale,
      targetModelScale,
      targetModelScale
    );
    this.lastScaleVal = targetModelScale;

    // Speed-adaptive EMA & Slerp: rock-steady at rest, crisp during quick head turns
    if (!this.hasFirstPose) {
      this.smoothedPos.copy(targetPos);
      this.smoothedQuat.copy(targetQuat);
      this.smoothedScale.copy(targetScale);
      this.hasFirstPose = true;
    } else {
      const posDelta = this.smoothedPos.distanceTo(targetPos);
      const rotDelta = this.smoothedQuat.angleTo(targetQuat);
      const scaleDelta = Math.abs(this.smoothedScale.x - targetScale.x);

      const posLerp = computeAdaptiveAlpha(posDelta, 0.28, 0.78, Math.max(10, faceWidth * 0.14));
      const rotSlerp = computeAdaptiveAlpha(rotDelta, 0.26, 0.74, 0.24);
      const scaleLerp = computeAdaptiveAlpha(scaleDelta, 0.22, 0.65, Math.max(6, faceWidth * 0.12));

      this.smoothedPos.lerp(targetPos, posLerp);
      this.smoothedQuat.slerp(targetQuat, rotSlerp);
      this.smoothedScale.lerp(targetScale, scaleLerp);
    }

    this.filterRoot.position.copy(this.smoothedPos);
    this.filterRoot.quaternion.copy(this.smoothedQuat);
    this.filterRoot.scale.copy(this.smoothedScale).multiplyScalar(this.acquisitionBlend);

    // Update Head Occluder: ONLY enabled for face/eye/side-arm wearables.
    // Disable for `head_top` hats/caps/crowns/ears so the invisible sphere NEVER cuts bites out of brims or crowns!
    if (this.headOccluderMesh) {
      const useOccluder = this.occluderEnabled && config.anchor !== "head_top" && config.anchor !== "back";
      this.headOccluderMesh.visible = useOccluder;
      if (useOccluder) {
        const headCenter = this.scratchHeadCenter
          .addVectors(pLeftEar, pRightEar)
          .multiplyScalar(0.5)
          .addScaledVector(upVec, -faceHeight * 0.02)
          .addScaledVector(forwardVec, -faceWidth * 0.42);
        const occZ = Math.max(-camDist * 0.4, Math.min(headCenter.z, camDist * 0.4));
        const occPersp = (camDist - occZ) / camDist;
        headCenter.x *= occPersp;
        headCenter.y *= occPersp;
        headCenter.z = occZ;
        this.headOccluderMesh.position.copy(headCenter);
        this.headOccluderMesh.quaternion.copy(this.smoothedQuat);
        this.headOccluderMesh.scale.set(
          faceWidth * 0.80 * occPersp,
          faceHeight * 0.72 * occPersp,
          faceWidth * 0.76 * occPersp
        );
      }
    }
  }

  public render(): void {
    if (this.contextLost) return;
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  public resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.canvas.width = width;
    this.canvas.height = height;
    this.updateCameraPosition(width, height);
    this.renderer.setSize(width, height, false);
  }

  public setVisible(visible: boolean): void {
    this.filterRoot.visible = visible && this.isCurrentlyTracking && this.modelLoaded;
    if (this.headOccluderMesh) {
      const useOccluder =
        visible &&
        this.isCurrentlyTracking &&
        this.occluderEnabled &&
        this.activeConfig.anchor !== "head_top" &&
        this.activeConfig.anchor !== "back";
      this.headOccluderMesh.visible = useOccluder;
    }
    if (!visible) {
      this.renderer.clear();
      this.hasFirstPose = false;
    }
  }

  public getActiveModel(): Model3DConfig {
    return this.activeConfig;
  }

  public getTelemetry(): HeadPoseTelemetry {
    return {
      isTracking: this.isCurrentlyTracking,
      pitchDeg: Math.round(this.lastPitch),
      yawDeg: Math.round(this.lastYaw),
      rollDeg: Math.round(this.lastRoll),
      scale: Math.round(this.lastScaleVal * 10) / 10,
      fps: this.currentFps,
      modelReady: this.modelLoaded,
      modelLoading: this.modelLoading,
      activeModelId: this.activeModelId,
      activeModelName: this.activeConfig?.name || "3D Filter",
      activeAnchor: this.activeConfig?.anchor || "eyes",
      trackingSource: this.lastTrackingSource,
    };
  }

  public destroy(): void {
    this.modelRequestSeq++;
    this.modelLoaded = false;
    this.isCurrentlyTracking = false;
    this.hasFirstPose = false;
    this.filterRoot.clear();
    if (this.handleContextLost) {
      this.canvas.removeEventListener("webglcontextlost", this.handleContextLost);
      this.handleContextLost = null;
    }
    if (this.handleContextRestored) {
      this.canvas.removeEventListener("webglcontextrestored", this.handleContextRestored);
      this.handleContextRestored = null;
    }
    for (const group of this.modelCache.values()) {
      disposeObject3DResources(group);
    }
    this.modelCache.clear();
    this.inFlightLoads.clear();
    if (this.headOccluderMesh) {
      disposeObject3DResources(this.headOccluderMesh);
      this.scene.remove(this.headOccluderMesh);
      this.headOccluderMesh = null;
    }
    if (this.woodTexture) {
      this.woodTexture.dispose();
      this.woodTexture = null;
    }
    this.frameMesh = null;
    this.handlesMesh = null;
    this.lensesMesh = null;
    this.renderer.dispose();
  }
}

export const FaceFilter3DManager = Glasses3DManager;
