/**
 * Three.js 3D Face Filter AR Manager.
 * Dynamically loads, normalizes, and fits 3D models onto detected MediaPipe face landmarks.
 * Automatically adjusts model scale, orientation (using facial transformation matrix & 6-DoF basis),
 * anatomical placement, and depth occlusion in real-time.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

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

/** Complete catalog of all 3D models from the models directory */
export const AVAILABLE_3D_MODELS: Model3DConfig[] = [
  // --- Hats & Caps ---
  {
    id: "cowboy_hat",
    name: "Cowboy Hat",
    category: "Hats & Caps",
    icon: "🤠",
    url: "/models/cowboy_hat_free.glb",
    anchor: "head_top",
    scaleMultiplier: 1.52,
    pivotOffset: [0, -0.44, 0],
    positionOffset: [0, 0.0, -0.02],
  },
  {
    id: "cap",
    name: "Baseball Cap",
    category: "Hats & Caps",
    icon: "🧢",
    url: "/models/cap.glb",
    anchor: "head_top",
    scaleMultiplier: 1.15,
    rotationOffset: [0, 180, 0],
    pivotOffset: [0, -0.45, 0],
    positionOffset: [0, 0.0, 0.04],
  },
  {
    id: "hat",
    name: "Classic Top Hat",
    category: "Hats & Caps",
    icon: "🎩",
    url: "/models/hat.glb",
    anchor: "head_top",
    scaleMultiplier: 1.22,
    pivotOffset: [0, -0.46, 0],
    positionOffset: [0, 0.0, 0],
  },
  {
    id: "military_hat",
    name: "Military Officer Beret",
    category: "Hats & Caps",
    icon: "🎖️",
    url: "/models/military_hat.glb",
    anchor: "head_top",
    scaleMultiplier: 1.12,
    pivotOffset: [0, -0.44, 0],
    positionOffset: [0, 0.0, 0.02],
  },
  {
    id: "kings_crown",
    name: "King's Crown",
    category: "Hats & Caps",
    icon: "👑",
    url: "/models/kings_crown.glb",
    anchor: "head_top",
    scaleMultiplier: 1.05,
    pivotOffset: [0, -0.46, 0],
    positionOffset: [0, 0.0, 0],
  },

  // --- Glasses & Eyes ---
  {
    id: "glasses3d",
    name: "Classic 3D Glasses",
    category: "Glasses & Eyes",
    icon: "🕶️",
    url: "/models/glasses/source/Glasses.gltf",
    anchor: "eyes",
    scaleMultiplier: 1.0,
    pivotOffset: [0, 0, 0.42],
    positionOffset: [0, 0.0, 0.01],
  },
  {
    id: "free_sunglasses",
    name: "Low-Poly Sunglasses",
    category: "Glasses & Eyes",
    icon: "😎",
    url: "/models/free_sunglasses_set_lowpoly.glb",
    anchor: "eyes",
    scaleMultiplier: 1.04,
    pivotOffset: [0, 0, 0.42],
    positionOffset: [0, 0.0, 0.01],
    keepMeshNames: ["Plane.001_Rayban_01_0"],
  },
  {
    id: "animatronic_eyes",
    name: "Cyber Animatronic Eyes",
    category: "Glasses & Eyes",
    icon: "🤖",
    url: "/models/animatronic__eyes.glb",
    anchor: "eyes",
    scaleMultiplier: 0.9,
    positionOffset: [0, 0.0, 0.04],
  },

  // --- Masks & Helmets ---
  {
    id: "face_mask",
    name: "Medical Face Mask",
    category: "Masks & Helmets",
    icon: "😷",
    url: "/models/face_mask.glb",
    anchor: "nose_mouth",
    scaleMultiplier: 1.0,
    positionOffset: [0, -0.02, 0.04],
  },
  {
    id: "churs_mask",
    name: "Churs Ritual Mask",
    category: "Masks & Helmets",
    icon: "🎭",
    url: "/models/churs_mask.glb",
    anchor: "face_full",
    scaleMultiplier: 1.15,
    positionOffset: [0, 0.02, 0.05],
  },
  {
    id: "shemagh_helmet",
    name: "Tactical Shemagh Helmet",
    category: "Masks & Helmets",
    icon: "🪖",
    url: "/models/helmet_mask_shemagh_pack.glb",
    anchor: "face_full",
    scaleMultiplier: 1.24,
    positionOffset: [0, 0.08, 0.0],
    keepMeshNames: ["Helmet_1_Prem_Helmet_1_Prem_0", "Helmet_1_Prem_Helmet_1_Glass_Prem_0"],
  },
  {
    id: "grotesque_helmet",
    name: "Knight Visor Helmet",
    category: "Masks & Helmets",
    icon: "⚔️",
    url: "/models/helmet_with_grotesque_visor.glb",
    anchor: "face_full",
    scaleMultiplier: 1.26,
    positionOffset: [0, 0.08, 0.02],
  },
  {
    id: "skynd_mask",
    name: "Band SKYND Mask",
    category: "Masks & Helmets",
    icon: "💀",
    url: "/models/the_official_father_mask_from_the_band_skynd.glb",
    anchor: "face_full",
    scaleMultiplier: 1.14,
    positionOffset: [0, 0.02, 0.04],
  },

  // --- Beards & Mustaches ---
  {
    id: "mustache_3d",
    name: "Classic 3D Mustache",
    category: "Beards & Mustaches",
    icon: "👨",
    url: "/models/mustache.glb",
    anchor: "mustache",
    scaleMultiplier: 1.15,
    positionOffset: [0, 0.01, 0.03],
  },
  {
    id: "bubble_mustache",
    name: "Bubble Moustache",
    category: "Beards & Mustaches",
    icon: "🫧",
    url: "/models/bfbbr-dream_bubble_moustache.glb",
    anchor: "mustache",
    scaleMultiplier: 1.18,
    positionOffset: [0, 0.01, 0.03],
  },
  {
    id: "full_beard",
    name: "Full 3D Beard",
    category: "Beards & Mustaches",
    icon: "🧔",
    url: "/models/beard_3d_model_free.glb",
    anchor: "chin",
    scaleMultiplier: 1.06,
    positionOffset: [0, 0.04, 0.03],
  },
  {
    id: "pubg_beard",
    name: "Tactical S7 Beard",
    category: "Beards & Mustaches",
    icon: "🪓",
    url: "/models/pubg_mobile_s7_beard.glb",
    anchor: "chin",
    scaleMultiplier: 1.02,
    positionOffset: [0, 0.03, 0.03],
  },

  // --- Ears & Horns ---
  {
    id: "bunny_ears",
    name: "Bunny Ears Headband",
    category: "Ears & Horns",
    icon: "🐰",
    url: "/models/bunny_ears_headband_no_textures.glb",
    anchor: "head_top",
    scaleMultiplier: 1.08,
    pivotOffset: [0, -0.45, 0],
    positionOffset: [0, 0.0, 0],
  },
  {
    id: "werewolf_ears",
    name: "Werewolf Ears",
    category: "Ears & Horns",
    icon: "🐺",
    url: "/models/aphmau_werewolf_ears_2.0.glb",
    anchor: "head_top",
    scaleMultiplier: 1.08,
    pivotOffset: [0, -0.38, 0],
    positionOffset: [0, 0.0, 0],
  },
  {
    id: "unicorn_horn",
    name: "Magical Unicorn Horn",
    category: "Ears & Horns",
    icon: "🦄",
    url: "/models/unicorn_horn.glb",
    anchor: "forehead",
    scaleMultiplier: 0.42,
    rotationOffset: [22, 0, 0],
    pivotOffset: [0, -0.45, 0],
    positionOffset: [0, 0.03, 0.05],
  },
  {
    id: "headphone",
    name: "Deer Ear Headphones",
    category: "Ears & Horns",
    icon: "🎧",
    url: "/models/headphone_with_deer_ear_lowpole.glb",
    anchor: "ears",
    scaleMultiplier: 1.15,
    positionOffset: [0, 0.04, 0.01],
  },

  // --- Body & Wings ---
  {
    id: "military_armor",
    name: "Combat Body Armor",
    category: "Body & Wings",
    icon: "🛡️",
    url: "/models/military_armor_3d_model.glb",
    anchor: "neck_body",
    scaleMultiplier: 2.2,
    positionOffset: [0, -0.16, -0.06],
  },
  {
    id: "wings",
    name: "Angel Wings",
    category: "Body & Wings",
    icon: "🪽",
    url: "/models/wings.glb",
    anchor: "back",
    scaleMultiplier: 3.4,
    positionOffset: [0, -0.06, -0.35],
  },
];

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
  private modelCache = new Map<string, THREE.Group>();
  private inFlightLoads = new Map<string, Promise<void>>();
  private modelRequestSeq = 0;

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

  // Tracking state & temporal smoothing
  private smoothedPos = new THREE.Vector3();
  private smoothedQuat = new THREE.Quaternion();
  private smoothedScale = new THREE.Vector3(1, 1, 1);
  private hasFirstPose = false;
  private isCurrentlyTracking = false;
  private lostFramesCount = 0;
  private readonly maxGraceFrames = 5;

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
    this.renderer.setSize(canvas.width || 640, canvas.height || 480, false);

    this.setupLighting();
    this.setupHeadOccluder();

    this.scene.add(this.filterRoot);
    this.filterRoot.visible = false;

    void this.setModel(this.activeModelId);
  }

  private setupLighting(): void {
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.6);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 2.4);
    dirLight1.position.set(0, 100, 250);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xaaccff, 1.2);
    dirLight2.position.set(-180, 50, 150);
    this.scene.add(dirLight2);

    const dirLight3 = new THREE.DirectionalLight(0xffeedd, 1.0);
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

    const loadPromise = new Promise<void>((resolve, reject) => {
      const loader = new GLTFLoader();

      if (modelId === "glasses3d" && !this.woodTexture) {
        const texLoader = new THREE.TextureLoader();
        texLoader.load(
          "/models/glasses/textures/brown_wood_panel_20131024_1589026876.jpg",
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

          // Apply calibration rotation BEFORE measuring bounds so pivot & scale axes match camera space
          const rotGroup = new THREE.Group();
          rotGroup.add(rawScene);
          if (config.rotationOffset) {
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

          this.modelCache.set(modelId, pivotGroup);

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
        },
        undefined,
        (error) => {
          console.error(`[Glasses3DManager] Failed to load model ${config.name}:`, error);
          if (this.modelRequestSeq === reqId) {
            this.modelLoading = false;
            this.modelLoaded = false;
          }
          reject(error);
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
    this.userSizeMultiplier = Math.max(0.4, Math.min(multiplier, 2.5));
  }

  public getSizeMultiplier(): number {
    return this.userSizeMultiplier;
  }

  public setHeightOffset(offset: number): void {
    this.userHeightOffset = Math.max(-0.5, Math.min(offset, 0.5));
  }

  public getHeightOffset(): number {
    return this.userHeightOffset;
  }

  public setDepthOffset(offset: number): void {
    this.userDepthOffset = Math.max(-0.5, Math.min(offset, 0.5));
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
      if (this.frameMesh) this.frameMesh.material = mat.clone();
      if (this.handlesMesh) this.handlesMesh.material = mat.clone();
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
        this.filterRoot.visible = false;
        if (this.headOccluderMesh) this.headOccluderMesh.visible = false;
      }
      return;
    }

    this.lostFramesCount = 0;
    this.isCurrentlyTracking = true;
    this.filterRoot.visible = true;

    const toPx = (lm: { x: number; y: number; z?: number }): THREE.Vector3 => {
      const zVal = lm.z ?? 0;
      return new THREE.Vector3(
        (lm.x - 0.5) * canvasW,
        -(lm.y - 0.5) * canvasH,
        -zVal * canvasW
      );
    };

    const pForehead = toPx(landmarks[LM_FOREHEAD_TOP]);
    const pForeheadMid = toPx(landmarks[LM_FOREHEAD_MID]);
    const pNoseBridge = toPx(landmarks[LM_NOSE_BRIDGE]);
    const pLeftEye = toPx(landmarks[LM_LEFT_EYE_OUTER]);
    const pLeftEyeInner = toPx(landmarks[LM_LEFT_EYE_INNER]);
    const pRightEye = toPx(landmarks[LM_RIGHT_EYE_OUTER]);
    const pRightEyeInner = toPx(landmarks[LM_RIGHT_EYE_INNER]);
    const pLeftEar = toPx(landmarks[LM_LEFT_EAR]);
    const pRightEar = toPx(landmarks[LM_RIGHT_EAR]);
    const pPhiltrum = toPx(landmarks[LM_PHILTRUM]);
    const pChin = toPx(landmarks[LM_CHIN]);
    const pLeftMouth = toPx(landmarks[LM_LEFT_MOUTH]);
    const pRightMouth = toPx(landmarks[LM_RIGHT_MOUTH]);

    // Face measurements
    const earDist = pLeftEar.distanceTo(pRightEar);
    const eyeDist = pLeftEye.distanceTo(pRightEye);
    const faceHeight = pForehead.distanceTo(pChin);
    const mouthWidth = pLeftMouth.distanceTo(pRightMouth);
    const faceWidth = earDist > 10.0 ? earDist : eyeDist * 1.5;

    // 3D Head Orientation Basis directly in landmark pixel space (1:1 roll/yaw/pitch alignment)
    const eyeRight = new THREE.Vector3().subVectors(pRightEye, pLeftEye).normalize();
    const earRight = new THREE.Vector3().subVectors(pRightEar, pLeftEar).normalize();
    const rightVec = new THREE.Vector3()
      .addScaledVector(eyeRight, 0.75)
      .addScaledVector(earRight, 0.25)
      .normalize();

    // Use glabella-to-philtrum plane so neutral straight-ahead posture has zero backward pitch skew
    const faceUp = new THREE.Vector3().subVectors(pForeheadMid, pPhiltrum).normalize();
    const forwardVec = new THREE.Vector3().crossVectors(rightVec, faceUp).normalize();
    const upVec = new THREE.Vector3().crossVectors(forwardVec, rightVec).normalize();

    const rotMatrix = new THREE.Matrix4().makeBasis(rightVec, upVec, forwardVec);
    const targetQuat = new THREE.Quaternion().setFromRotationMatrix(rotMatrix);
    this.lastTrackingSource = "landmarks";
    void facialTransformationMatrix;

    const euler = new THREE.Euler().setFromQuaternion(targetQuat, "YXZ");
    this.lastPitch = (euler.x * 180) / Math.PI;
    this.lastYaw = (euler.y * 180) / Math.PI;
    this.lastRoll = (euler.z * 180) / Math.PI;

    // Position and scale by anatomical anchor
    const config = this.activeConfig;
    const targetPos = new THREE.Vector3();
    let baseWidth = faceWidth;

    switch (config.anchor) {
      case "head_top": {
        baseWidth = faceWidth * 1.24;
        // LM_FOREHEAD_TOP (10) is mid-forehead; step up onto top of skull so rim sits at hairline
        targetPos
          .copy(pForehead)
          .addScaledVector(upVec, faceHeight * 0.24)
          .addScaledVector(forwardVec, -faceWidth * 0.14);
        break;
      }

      case "forehead": {
        baseWidth = faceWidth * 0.45;
        targetPos
          .copy(pForeheadMid)
          .addScaledVector(forwardVec, faceWidth * 0.05)
          .addScaledVector(upVec, faceHeight * 0.12);
        break;
      }

      case "eyes": {
        baseWidth = eyeDist * 1.48;
        const innerMid = new THREE.Vector3()
          .addVectors(pLeftEyeInner, pRightEyeInner)
          .multiplyScalar(0.5);
        innerMid.lerp(pNoseBridge, 0.45);
        targetPos.copy(innerMid);
        break;
      }

      case "nose_mouth": {
        baseWidth = faceWidth * 0.96;
        const pNoseTip = toPx(landmarks[LM_NOSE_TIP]);
        targetPos
          .copy(pNoseTip)
          .addScaledVector(forwardVec, faceWidth * 0.02)
          .addScaledVector(upVec, -faceHeight * 0.06);
        break;
      }

      case "mustache": {
        baseWidth = mouthWidth * 1.35;
        targetPos
          .copy(pPhiltrum)
          .add(forwardVec.clone().multiplyScalar(faceWidth * 0.03))
          .add(upVec.clone().multiplyScalar(faceHeight * 0.01));
        break;
      }

      case "chin": {
        baseWidth = faceWidth * 0.9;
        // Move with jaw opening if mouth opens
        const jawOffset = mouthOpenScore * faceHeight * 0.08;
        targetPos
          .copy(pChin)
          .add(forwardVec.clone().multiplyScalar(faceWidth * 0.02))
          .add(upVec.clone().multiplyScalar(faceHeight * 0.05 - jawOffset));
        break;
      }

      case "face_full": {
        baseWidth = faceWidth * 1.18;
        const pFaceCenter = new THREE.Vector3()
          .addVectors(pNoseBridge, pPhiltrum)
          .multiplyScalar(0.5);
        targetPos.copy(pFaceCenter).add(forwardVec.clone().multiplyScalar(faceWidth * 0.04));
        break;
      }

      case "ears": {
        baseWidth = faceWidth * 1.22;
        const headCenter = new THREE.Vector3()
          .addVectors(pLeftEar, pRightEar)
          .multiplyScalar(0.5)
          .add(upVec.clone().multiplyScalar(faceHeight * 0.22))
          .add(forwardVec.clone().multiplyScalar(-faceWidth * 0.12));
        targetPos.copy(headCenter);
        break;
      }

      case "neck_body": {
        baseWidth = faceWidth * 2.2;
        targetPos
          .copy(pChin)
          .add(upVec.clone().multiplyScalar(-faceHeight * 0.35))
          .add(forwardVec.clone().multiplyScalar(-faceWidth * 0.1));
        break;
      }

      case "back": {
        baseWidth = faceWidth * 3.4;
        targetPos
          .copy(pChin)
          .add(upVec.clone().multiplyScalar(-faceHeight * 0.1))
          .add(forwardVec.clone().multiplyScalar(-faceWidth * 0.65));
        break;
      }

      default:
        targetPos.copy(pNoseBridge);
    }

    if (config.positionOffset) {
      const [dx, dy, dz] = config.positionOffset;
      targetPos.add(rightVec.clone().multiplyScalar(dx * faceWidth));
      targetPos.add(upVec.clone().multiplyScalar(dy * faceHeight));
      targetPos.add(forwardVec.clone().multiplyScalar(dz * faceWidth));
    }

    targetPos.add(upVec.clone().multiplyScalar(this.userHeightOffset * faceHeight));
    targetPos.add(forwardVec.clone().multiplyScalar(this.userDepthOffset * faceWidth));

    // Compensate perspective foreshortening so (x, y) stays locked on exact facial pixels at any Z
    const camDist = this.camera.position.z || 1000;
    const clampedZ = Math.max(-camDist * 0.4, Math.min(targetPos.z, camDist * 0.4));
    const perspFactor = (camDist - clampedZ) / camDist;
    targetPos.x *= perspFactor;
    targetPos.y *= perspFactor;
    targetPos.z = clampedZ;

    const targetModelScale = baseWidth * config.scaleMultiplier * this.userSizeMultiplier * perspFactor;
    const targetScale = new THREE.Vector3(targetModelScale, targetModelScale, targetModelScale);
    this.lastScaleVal = targetModelScale;

    // Smoothing (adaptive EMA & Slerp)
    if (!this.hasFirstPose) {
      this.smoothedPos.copy(targetPos);
      this.smoothedQuat.copy(targetQuat);
      this.smoothedScale.copy(targetScale);
      this.hasFirstPose = true;
    } else {
      const posLerp = 0.55;
      const rotSlerp = 0.52;
      const scaleLerp = 0.42;

      this.smoothedPos.lerp(targetPos, posLerp);
      this.smoothedQuat.slerp(targetQuat, rotSlerp);
      this.smoothedScale.lerp(targetScale, scaleLerp);
    }

    this.filterRoot.position.copy(this.smoothedPos);
    this.filterRoot.quaternion.copy(this.smoothedQuat);
    this.filterRoot.scale.copy(this.smoothedScale);

    // Update Head Occluder position matching cranial center
    if (this.headOccluderMesh && this.occluderEnabled) {
      this.headOccluderMesh.visible = true;
      const headCenter = new THREE.Vector3()
        .addVectors(pLeftEar, pRightEar)
        .multiplyScalar(0.5)
        .addScaledVector(upVec, faceHeight * 0.1)
        .addScaledVector(forwardVec, -faceWidth * 0.22);
      const occZ = Math.max(-camDist * 0.4, Math.min(headCenter.z, camDist * 0.4));
      const occPersp = (camDist - occZ) / camDist;
      headCenter.x *= occPersp;
      headCenter.y *= occPersp;
      headCenter.z = occZ;
      this.headOccluderMesh.position.copy(headCenter);
      this.headOccluderMesh.quaternion.copy(this.smoothedQuat);
      const headScale = faceWidth * 1.05 * occPersp;
      this.headOccluderMesh.scale.set(headScale, headScale * 1.25, headScale * 1.1);
    }
  }

  public render(): void {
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
      this.headOccluderMesh.visible = visible && this.isCurrentlyTracking;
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
    this.modelLoaded = false;
    this.modelCache.clear();
    this.renderer.dispose();
  }
}

export const FaceFilter3DManager = Glasses3DManager;
