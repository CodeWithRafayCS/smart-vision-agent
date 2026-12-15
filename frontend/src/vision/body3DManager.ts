/**
 * Full Body 3D AR Accessories & Pose Tracking Manager.
 * Uses MediaPipe Pose Landmarker 33-joint skeleton to dynamically fit and anchor
 * wearable accessories (body armor, angel wings, shoulder pieces) to human anatomical joints.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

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
  private activeAccessory: BodyAccessoryType = "wings";

  private modelCache = new Map<string, THREE.Group>();
  private modelLoaded: boolean = false;
  private isTracking: boolean = false;

  // Smoothing
  private smoothedPos = new THREE.Vector3();
  private smoothedQuat = new THREE.Quaternion();
  private smoothedScale = new THREE.Vector3(1, 1, 1);
  private hasFirstPose = false;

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
    this.renderer.setSize(canvas.width || 640, canvas.height || 480, false);

    this.setupLighting();
    this.scene.add(this.bodyRoot);
    this.bodyRoot.visible = false;
  }

  private setupLighting(): void {
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.6);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 2.2);
    dirLight1.position.set(0, 150, 300);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 1.2);
    dirLight2.position.set(-200, 80, 200);
    this.scene.add(dirLight2);

    const dirLight3 = new THREE.DirectionalLight(0xfef08a, 1.0);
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

    const url = type === "wings" ? "/models/wings.glb" : "/models/military_armor_3d_model.glb";
    const loader = new GLTFLoader();

    return new Promise<void>((resolve, reject) => {
      loader.load(
        url,
        (gltf) => {
          const rawScene = gltf.scene;
          rawScene.updateMatrixWorld(true);

          const bbox = new THREE.Box3().setFromObject(rawScene);
          const size = new THREE.Vector3();
          bbox.getSize(size);
          const center = new THREE.Vector3();
          bbox.getCenter(center);

          const primaryDim = size.x > 0.001 ? size.x : Math.max(size.y, size.z, 0.001);
          const normScale = 1.0 / primaryDim;

          const pivotGroup = new THREE.Group();
          const normalizedGroup = new THREE.Group();

          rawScene.position.set(-center.x, -center.y, -center.z);
          normalizedGroup.add(rawScene);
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
          this.modelCache.set(type, pivotGroup);

          this.bodyRoot.clear();
          this.bodyRoot.add(pivotGroup);
          this.modelLoaded = true;
          resolve();
        },
        undefined,
        (err) => {
          console.error(`[Body3DManager] Failed to load body accessory ${type}:`, err);
          this.modelLoaded = false;
          reject(err);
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
      this.isTracking = false;
      this.bodyRoot.visible = false;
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
      this.isTracking = false;
      this.bodyRoot.visible = false;
      return;
    }

    this.isTracking = true;
    this.bodyRoot.visible = true;

    const toPx = (lm: PoseLandmark): THREE.Vector3 => {
      const zVal = lm.z ?? 0;
      return new THREE.Vector3(
        (lm.x - 0.5) * canvasW,
        -(lm.y - 0.5) * canvasH,
        -zVal * canvasW
      );
    };

    const pLeftShoulder = toPx(lmLeftShoulder);
    const pRightShoulder = toPx(lmRightShoulder);
    const pLeftHip = toPx(lmLeftHip);
    const pRightHip = toPx(lmRightHip);

    // Anatomical body measurements
    this.shoulderWidth = pLeftShoulder.distanceTo(pRightShoulder);
    const chestCenter = new THREE.Vector3().addVectors(pLeftShoulder, pRightShoulder).multiplyScalar(0.5);
    const hipCenter = new THREE.Vector3().addVectors(pLeftHip, pRightHip).multiplyScalar(0.5);
    this.torsoHeight = chestCenter.distanceTo(hipCenter);

    // 3D Body Orientation Basis
    const shoulderRight = new THREE.Vector3().subVectors(pRightShoulder, pLeftShoulder).normalize();
    const torsoUp = new THREE.Vector3().subVectors(chestCenter, hipCenter).normalize();
    const forwardVec = new THREE.Vector3().crossVectors(shoulderRight, torsoUp).normalize();
    const upVec = new THREE.Vector3().crossVectors(forwardVec, shoulderRight).normalize();

    const rotMatrix = new THREE.Matrix4().makeBasis(shoulderRight, upVec, forwardVec);
    const targetQuat = new THREE.Quaternion().setFromRotationMatrix(rotMatrix);

    const euler = new THREE.Euler().setFromQuaternion(targetQuat, "YXZ");
    this.bodyPitch = Math.round((euler.x * 180) / Math.PI);
    this.bodyYaw = Math.round((euler.y * 180) / Math.PI);
    this.bodyRoll = Math.round((euler.z * 180) / Math.PI);

    // Position and scale
    const targetPos = new THREE.Vector3().copy(chestCenter);
    let targetWidth = this.shoulderWidth;

    if (this.activeAccessory === "wings") {
      targetWidth = this.shoulderWidth * 2.8 * this.userScaleMultiplier;
      // Position wings slightly behind upper spine
      targetPos.add(forwardVec.clone().multiplyScalar(-this.shoulderWidth * 0.35));
      targetPos.add(upVec.clone().multiplyScalar(this.shoulderWidth * 0.1));
    } else if (this.activeAccessory === "military_armor") {
      targetWidth = this.shoulderWidth * 1.35 * this.userScaleMultiplier;
      targetPos.add(upVec.clone().multiplyScalar(-this.torsoHeight * 0.15));
      targetPos.add(forwardVec.clone().multiplyScalar(this.shoulderWidth * 0.05));
    }

    targetPos.add(upVec.clone().multiplyScalar(this.userYOffset * this.torsoHeight));
    targetPos.add(forwardVec.clone().multiplyScalar(this.userZOffset * this.shoulderWidth));

    const targetScale = new THREE.Vector3(targetWidth, targetWidth, targetWidth);

    // Smoothing
    if (!this.hasFirstPose) {
      this.smoothedPos.copy(targetPos);
      this.smoothedQuat.copy(targetQuat);
      this.smoothedScale.copy(targetScale);
      this.hasFirstPose = true;
    } else {
      this.smoothedPos.lerp(targetPos, 0.40);
      this.smoothedQuat.slerp(targetQuat, 0.35);
      this.smoothedScale.lerp(targetScale, 0.35);
    }

    this.bodyRoot.position.copy(this.smoothedPos);
    this.bodyRoot.quaternion.copy(this.smoothedQuat);
    this.bodyRoot.scale.copy(this.smoothedScale);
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
    this.modelCache.clear();
    this.renderer.dispose();
  }
}
