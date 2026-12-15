/**
 * MediaPipe Tasks for Web Vision Manager.
 * Initializes and manages GestureRecognizer, FaceLandmarker (with transformation matrices & blendshapes),
 * and PoseLandmarker for real-time video inference.
 */

import {
  FilesetResolver,
  GestureRecognizer,
  FaceLandmarker,
  PoseLandmarker,
} from "@mediapipe/tasks-vision";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.1/wasm";

const GESTURE_TASK_LOCAL = "/models/gesture_recognizer.task";
const GESTURE_TASK_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task";

const FACE_TASK_LOCAL = "/models/face_landmarker.task";
const FACE_TASK_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

const POSE_TASK_LOCAL = "/models/pose_landmarker.task";
const POSE_TASK_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";

class MediaPipeVisionManager {
  private visionWasm: any = null;
  private gestureRecognizer: GestureRecognizer | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;

  private async ensureWasm(): Promise<any> {
    if (!this.visionWasm) {
      this.visionWasm = await FilesetResolver.forVisionTasks(WASM_URL);
    }
    return this.visionWasm;
  }

  public async getGestureRecognizer(): Promise<GestureRecognizer | null> {
    if (this.gestureRecognizer) return this.gestureRecognizer;

    try {
      const wasm = await this.ensureWasm();
      try {
        // Try local asset first
        this.gestureRecognizer = await GestureRecognizer.createFromOptions(wasm, {
          baseOptions: { modelAssetPath: GESTURE_TASK_LOCAL },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.5,
        });
      } catch {
        // Fallback to remote CDN
        this.gestureRecognizer = await GestureRecognizer.createFromOptions(wasm, {
          baseOptions: { modelAssetPath: GESTURE_TASK_REMOTE },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.5,
        });
      }
      return this.gestureRecognizer;
    } catch (err) {
      console.warn("[MediaPipeLoader] Could not load GestureRecognizer:", err);
      return null;
    }
  }

  public async getFaceLandmarker(): Promise<FaceLandmarker | null> {
    if (this.faceLandmarker) return this.faceLandmarker;

    try {
      const wasm = await this.ensureWasm();
      const options = {
        runningMode: "VIDEO" as const,
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFacialTransformationMatrixes: true,
        outputFaceBlendshapes: true,
      };

      try {
        this.faceLandmarker = await FaceLandmarker.createFromOptions(wasm, {
          ...options,
          baseOptions: { modelAssetPath: FACE_TASK_LOCAL },
        });
      } catch {
        this.faceLandmarker = await FaceLandmarker.createFromOptions(wasm, {
          ...options,
          baseOptions: { modelAssetPath: FACE_TASK_REMOTE },
        });
      }
      return this.faceLandmarker;
    } catch (err) {
      console.warn("[MediaPipeLoader] Could not load FaceLandmarker:", err);
      return null;
    }
  }

  public async getPoseLandmarker(): Promise<PoseLandmarker | null> {
    if (this.poseLandmarker) return this.poseLandmarker;

    try {
      const wasm = await this.ensureWasm();
      const options = {
        runningMode: "VIDEO" as const,
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      };

      try {
        this.poseLandmarker = await PoseLandmarker.createFromOptions(wasm, {
          ...options,
          baseOptions: { modelAssetPath: POSE_TASK_LOCAL },
        });
      } catch {
        this.poseLandmarker = await PoseLandmarker.createFromOptions(wasm, {
          ...options,
          baseOptions: { modelAssetPath: POSE_TASK_REMOTE },
        });
      }
      return this.poseLandmarker;
    } catch (err) {
      console.warn("[MediaPipeLoader] Could not load PoseLandmarker:", err);
      return null;
    }
  }

  public close(): void {
    if (this.gestureRecognizer) {
      this.gestureRecognizer.close();
      this.gestureRecognizer = null;
    }
    if (this.faceLandmarker) {
      this.faceLandmarker.close();
      this.faceLandmarker = null;
    }
    if (this.poseLandmarker) {
      this.poseLandmarker.close();
      this.poseLandmarker = null;
    }
  }
}

export const visionManager = new MediaPipeVisionManager();
