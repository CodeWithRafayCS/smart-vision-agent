/**
 * Full Body 3D AR Accessories & Pose Tracking Manager.
 * Uses MediaPipe Pose Landmarker 33-joint skeleton to dynamically fit and anchor
 * wearable accessories (body armor, angel wings, shoulder pieces) to human anatomical joints.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { computeAdaptiveAlpha } from "./arGeometry";
import { AVAILABLE_3D_MODELS, resolveModelUrl } from "./filterCatalog";
import { disposeObject3DResources } from "./glasses3DManager";
import { createProceduralBodyAccessory } from "./procedural3D";

const OPTIONAL_3D_HOSTED =
  import.meta.env.DEV ||
  (typeof __OPTIONAL_3D_MODELS_HOSTED__ !== "undefined" && __OPTIONAL_3D_MODELS_HOSTED__);

export interface PoseLandmark {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
}

export type BodyAccessoryType = "military_armor" | "wings" | "none";

export interface BodyTelemetry {
  isTracking: boolean;
  shoulderWidthPx: number;
  torsoHeightPx: number;
  bodyPitchDeg: number;
  bodyYawDeg: number;
  bodyRollDeg: number;
  activeAccessory: string;
}

// MediaPipe 33 Pose Landmark indices
export const POSE_NOSE = 0;
export const POSE_LEFT_SHOULDER = 11;
export const POSE_RIGHT_SHOULDER = 12;
export const POSE_LEFT_ELBOW = 13;
export const POSE_RIGHT_ELBOW = 14;
export const POSE_LEFT_WRIST = 15;
export const POSE_RIGHT_WRIST = 16;
export const POSE_LEFT_HIP = 23;
export const POSE_RIGHT_HIP = 24;
export const POSE_LEFT_KNEE = 25;
export const POSE_RIGHT_KNEE = 26;
export const POSE_LEFT_ANKLE = 27;
export const POSE_RIGHT_ANKLE = 28;

// Connecting lines for full body skeleton rendering
export const POSE_CONNECTIONS: [number, number][] = [
  // Torso
  [11, 12],
  [12, 24],
  [24, 23],
  [23, 11],
  // Left arm
  [11, 13],
  [13, 15],
  // Right arm
  [12, 14],
  [14, 16],
  // Left leg
  [23, 25],
  [25, 27],
  // Right leg
  [24, 26],
  [26, 28],
];

export class Body3DManager {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;

  private bodyRoot: THREE.Group = new THREE.Group();
  private activeAccessory: BodyAccessoryType = "none";
  private loadSeq: number = 0;

  private modelCache = new Map<string, THREE.Group>();
  private modelLoaded: boolean = false;
  private isTracking: boolean = false;

  // Smoothing & grace hold (reusable scratch vectors eliminate per-frame allocations)
  private smoothedPos = new THREE.Vector3();
  private smoothedQuat = new THREE.Quaternion();
  private smoothedScale = new THREE.Vector3(1, 1, 1);
  private acquisitionBlend = 1.0;
  private hasFirstPose = false;
  private lostFramesCount = 0;
  private readonly maxGraceFrames = 5;
  private readonly scratchPts = Array.from({ length: 4 }, () => new THREE.Vector3());
  private readonly scratchChest = new THREE.Vector3();
  private readonly scratchHip = new THREE.Vector3();
  private readonly scratchRight = new THREE.Vector3();
  private readonly scratchTorsoUp = new THREE.Vector3();
  private readonly scratchForward = new THREE.Vector3();
  private readonly scratchUp = new THREE.Vector3();
  private readonly scratchTargetPos = new THREE.Vector3();
  private readonly scratchTargetScale = new THREE.Vector3();
  private readonly scratchMat4 = new THREE.Matrix4();
  private readonly scratchQuat = new THREE.Quaternion();
  private readonly scratchEuler = new THREE.Euler(0, 0, 0, "YXZ");

  // Telemetry metrics
  private shoulderWidth = 0;
  private torsoHeight = 0;
  private bodyPitch = 0;
  private bodyYaw = 0;
  private bodyRoll = 0;

  // User calibration offsets
  private userScaleMultiplier = 1.0;
  private userYOffset = 0.0;
  private userZOffset = 0.0;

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
    this.renderer.setPixelRatio(1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.setSize(canvas.width || 640, canvas.height || 480, false);

    this.setupLighting();
    this.scene.add(this.bodyRoot);
    this.bodyRoot.visible = false;
  }

  private setupLighting(): void {
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x3b2f2a, 1.05);
    this.scene.add(hemiLight);

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.9);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 2.2);
    dirLight1.position.set(0, 150, 300);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 1.15);
    dirLight2.position.set(-200, 80, 200);
    this.scene.add(dirLight2);

    const dirLight3 = new THREE.DirectionalLight(0xfef08a, 0.95);
    dirLight3.position.set(200, -50, 200);
    this.scene.add(dirLight3);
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

  public async setAccessory(type: BodyAccessoryType): Promise<void> {
    if (this.activeAccessory === type && this.modelLoaded) {
      return;
    }

    this.activeAccessory = type;
    this.hasFirstPose = false;

    if (type === "none") {
      this.bodyRoot.clear();
      this.bodyRoot.visible = false;
      this.modelLoaded = true;
      return;
    }

    if (this.modelCache.has(type)) {
      this.bodyRoot.clear();
      this.bodyRoot.add(this.modelCache.get(type)!);
      this.modelLoaded = true;
      return;
    }

    const seq = ++this.loadSeq;
    const config = AVAILABLE_3D_MODELS.find((model) => model.id === type);
    if (!config) {
      this.modelLoaded = false;
      throw new Error(`No 3D model configuration found for body accessory '${type}'.`);
    }
    const url = resolveModelUrl(config.url);
    const loader = new GLTFLoader();

    return new Promise<void>((resolve) => {
      const finalizeScene = (rawScene: THREE.Group, skipCalibrationRotation: boolean) => {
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
        if (bbox.isEmpty()) bbox.setFromObject(rotGroup);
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

        rawScene.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const mesh = child as THREE.Mesh;
            if (mesh.material) {
              const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
              materials.forEach((mat) => {
                mat.side = THREE.DoubleSide;
              });
            }
          }
        });

        pivotGroup.add(normalizedGroup);
        if (seq !== this.loadSeq || this.activeAccessory !== type) {
          disposeObject3DResources(pivotGroup);
          resolve();
          return;
        }
        this.modelCache.set(type, pivotGroup);

        this.bodyRoot.clear();
        this.bodyRoot.add(pivotGroup);
        this.modelLoaded = true;
        resolve();
      };

      if (!OPTIONAL_3D_HOSTED) {
        finalizeScene(createProceduralBodyAccessory(type), true);
        return;
      }

      loader.load(
        url,
        (gltf) => finalizeScene(gltf.scene, false),
        undefined,
        () => {
          console.info(
            `[Body3DManager] 3D GLB unavailable for ${type}; using built-in procedural 3D accessory.`
          );
          finalizeScene(createProceduralBodyAccessory(type), true);
        }
      );
    });
  }

  public updateTracking(
    landmarks: PoseLandmark[] | null,
    canvasW: number,
    canvasH: number
  ): void {
    if (this.canvas.width !== canvasW || this.canvas.height !== canvasH) {
      this.resize(canvasW, canvasH);
    }

    if (!landmarks || landmarks.length < 25 || this.activeAccessory === "none" || !this.modelLoaded) {
      this.lostFramesCount++;
      if (this.lostFramesCount > this.maxGraceFrames || this.activeAccessory === "none" || !this.modelLoaded) {
        this.isTracking = false;
        this.hasFirstPose = false;
        this.acquisitionBlend = 0.86;
        this.bodyRoot.visible = false;
      } else if (this.isTracking) {
        const graceFactor = Math.max(0.88, 1 - this.lostFramesCount * 0.02);
        this.bodyRoot.scale.copy(this.smoothedScale).multiplyScalar(graceFactor);
      }
      return;
    }

    // Require both shoulders visible
    const lmLeftShoulder = landmarks[POSE_LEFT_SHOULDER];
    const lmRightShoulder = landmarks[POSE_RIGHT_SHOULDER];
    const lmLeftHip = landmarks[POSE_LEFT_HIP];
    const lmRightHip = landmarks[POSE_RIGHT_HIP];

    const minVis = 0.4;
    if (
      (lmLeftShoulder.visibility ?? 1) < minVis ||
      (lmRightShoulder.visibility ?? 1) < minVis
    ) {
      this.lostFramesCount++;
      if (this.lostFramesCount > this.maxGraceFrames) {
        this.isTracking = false;
        this.hasFirstPose = false;
        this.acquisitionBlend = 0.86;
        this.bodyRoot.visible = false;
      }
      return;
    }

    const wasTracking = this.isTracking;
    this.lostFramesCount = 0;
    this.isTracking = true;
    this.bodyRoot.visible = true;
    if (!wasTracking) {
      this.acquisitionBlend = 0.86;
    } else {
      this.acquisitionBlend = Math.min(1.0, this.acquisitionBlend + (1.0 - this.acquisitionBlend) * 0.3);
    }

    const writePx = (out: THREE.Vector3, lm: PoseLandmark): THREE.Vector3 => {
      const zVal = lm.z ?? 0;
      return out.set(
        (lm.x - 0.5) * canvasW,
        -(lm.y - 0.5) * canvasH,
        -zVal * canvasW
      );
    };

    const pLeftShoulder = writePx(this.scratchPts[0], lmLeftShoulder);
    const pRightShoulder = writePx(this.scratchPts[1], lmRightShoulder);
    const pLeftHip = writePx(this.scratchPts[2], lmLeftHip);
    const pRightHip = writePx(this.scratchPts[3], lmRightHip);

    // Anatomical body measurements
    this.shoulderWidth = pLeftShoulder.distanceTo(pRightShoulder);
    const chestCenter = this.scratchChest.addVectors(pLeftShoulder, pRightShoulder).multiplyScalar(0.5);
    const hipCenter = this.scratchHip.addVectors(pLeftHip, pRightHip).multiplyScalar(0.5);
    this.torsoHeight = chestCenter.distanceTo(hipCenter);

    if (!Number.isFinite(this.shoulderWidth) || this.shoulderWidth < 12 || this.torsoHeight < 12) {
      return;
    }

    // 3D Body Orientation Basis (Pose landmarks 11/12 are anatomical left/right; subject-left is viewer-right +X)
    const shoulderRight = this.scratchRight.subVectors(pLeftShoulder, pRightShoulder).normalize();
    const torsoUp = this.scratchTorsoUp.subVectors(chestCenter, hipCenter).normalize();
    const forwardVec = this.scratchForward.crossVectors(shoulderRight, torsoUp);
    if (forwardVec.lengthSq() < 1e-6) return;
    forwardVec.normalize();
    const upVec = this.scratchUp.crossVectors(forwardVec, shoulderRight).normalize();

    this.scratchMat4.makeBasis(shoulderRight, upVec, forwardVec);
    const targetQuat = this.scratchQuat.setFromRotationMatrix(this.scratchMat4);

    const euler = this.scratchEuler.setFromQuaternion(targetQuat, "YXZ");
    this.bodyPitch = Math.round((euler.x * 180) / Math.PI);
    this.bodyYaw = Math.round((euler.y * 180) / Math.PI);
    this.bodyRoll = Math.round((euler.z * 180) / Math.PI);

    // Position and scale
    const targetPos = this.scratchTargetPos.copy(chestCenter);
    const config = AVAILABLE_3D_MODELS.find((model) => model.id === this.activeAccessory);
    if (!config) return;
    const targetWidth = this.shoulderWidth * config.scaleMultiplier * this.userScaleMultiplier;

    if (this.activeAccessory === "wings") {
      // Subtle ambient breathing float for wings
      const hoverY = Math.sin(performance.now() * 0.0024) * this.shoulderWidth * 0.035;
      targetPos.addScaledVector(upVec, hoverY);
    }

    if (config.positionOffset) {
      const [dx, dy, dz] = config.positionOffset;
      targetPos
        .addScaledVector(shoulderRight, dx * this.shoulderWidth)
        .addScaledVector(upVec, dy * this.shoulderWidth)
        .addScaledVector(forwardVec, dz * this.shoulderWidth);
    }

    targetPos
      .addScaledVector(upVec, this.userYOffset * this.torsoHeight)
      .addScaledVector(forwardVec, this.userZOffset * this.shoulderWidth);

    // Perspective foreshortening compensation keeps torso anchoring aligned across aspect ratios
    const camDist = this.camera.position.z || 1000;
    const clampedZ = Math.max(-camDist * 0.4, Math.min(targetPos.z, camDist * 0.4));
    const perspFactor = (camDist - clampedZ) / camDist;
    targetPos.x *= perspFactor;
    targetPos.y *= perspFactor;
    targetPos.z = clampedZ;

    const scaledWidth = targetWidth * perspFactor;
    const targetScale = this.scratchTargetScale.set(scaledWidth, scaledWidth, scaledWidth);

    // Speed-adaptive smoothing
    if (!this.hasFirstPose) {
      this.smoothedPos.copy(targetPos);
      this.smoothedQuat.copy(targetQuat);
      this.smoothedScale.copy(targetScale);
      this.hasFirstPose = true;
    } else {
      const posDelta = this.smoothedPos.distanceTo(targetPos);
      const rotDelta = this.smoothedQuat.angleTo(targetQuat);
      const scaleDelta = Math.abs(this.smoothedScale.x - targetScale.x);

      this.smoothedPos.lerp(targetPos, computeAdaptiveAlpha(posDelta, 0.24, 0.68, Math.max(16, this.shoulderWidth * 0.18)));
      this.smoothedQuat.slerp(targetQuat, computeAdaptiveAlpha(rotDelta, 0.22, 0.62, 0.25));
      this.smoothedScale.lerp(targetScale, computeAdaptiveAlpha(scaleDelta, 0.20, 0.58, Math.max(12, this.shoulderWidth * 0.15)));
    }

    this.bodyRoot.position.copy(this.smoothedPos);
    this.bodyRoot.quaternion.copy(this.smoothedQuat);
    this.bodyRoot.scale.copy(this.smoothedScale).multiplyScalar(this.acquisitionBlend);
  }

  public render(): void {
    if (this.renderer && this.scene && this.camera && this.bodyRoot.visible) {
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
    this.bodyRoot.visible = visible && this.isTracking && this.modelLoaded;
    if (!visible) {
      this.renderer.clear();
      this.hasFirstPose = false;
    }
  }

  public setScale(multiplier: number): void {
    this.userScaleMultiplier = Math.max(0.4, Math.min(multiplier, 2.5));
  }

  public getTelemetry(): BodyTelemetry {
    return {
      isTracking: this.isTracking,
      shoulderWidthPx: Math.round(this.shoulderWidth),
      torsoHeightPx: Math.round(this.torsoHeight),
      bodyPitchDeg: this.bodyPitch,
      bodyYawDeg: this.bodyYaw,
      bodyRollDeg: this.bodyRoll,
      activeAccessory: this.activeAccessory,
    };
  }

  public destroy(): void {
    this.modelLoaded = false;
    this.isTracking = false;
    this.hasFirstPose = false;
    this.bodyRoot.clear();
    for (const group of this.modelCache.values()) {
      disposeObject3DResources(group);
    }
    this.modelCache.clear();
    this.renderer.dispose();
  }
}
