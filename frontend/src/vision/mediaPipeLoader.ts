/**
 * MediaPipe Tasks for Web loader and manager.
 * Initializes GestureRecognizer and FaceLandmarker using @mediapipe/tasks-vision.
 */

import { FilesetResolver, GestureRecognizer, FaceLandmarker } from "@mediapipe/tasks-vision";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.1/wasm";
const GESTURE_TASK_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task";
const FACE_TASK_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

class MediaPipeVisionManager {
  private visionWasm: any = null;
  private gestureRecognizer: GestureRecognizer | null = null;
  private faceLandmarker: FaceLandmarker | null = null;


  public async getGestureRecognizer(): Promise<GestureRecognizer | null> {
    if (this.gestureRecognizer) return this.gestureRecognizer;

    try {
      if (!this.visionWasm) {
        this.visionWasm = await FilesetResolver.forVisionTasks(WASM_URL);
      }
      this.gestureRecognizer = await GestureRecognizer.createFromOptions(this.visionWasm, {
        baseOptions: {
          modelAssetPath: GESTURE_TASK_URL,
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
      });
      return this.gestureRecognizer;
    } catch (err) {
      console.warn("[MediaPipeLoader] Could not load GestureRecognizer:", err);
      return null;
    }
  }

  public async getFaceLandmarker(): Promise<FaceLandmarker | null> {
    if (this.faceLandmarker) return this.faceLandmarker;

    try {
      if (!this.visionWasm) {
        this.visionWasm = await FilesetResolver.forVisionTasks(WASM_URL);
      }
      this.faceLandmarker = await FaceLandmarker.createFromOptions(this.visionWasm, {
        baseOptions: {
          modelAssetPath: FACE_TASK_URL,
        },
        runningMode: "VIDEO",
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
      });
      return this.faceLandmarker;
    } catch (err) {
      console.warn("[MediaPipeLoader] Could not load FaceLandmarker:", err);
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
  }
}

export const visionManager = new MediaPipeVisionManager();
