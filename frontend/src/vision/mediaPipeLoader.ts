/**
 * MediaPipe Tasks for Web Vision Manager.
 * Serves local WASM and .task weights first (matching models/manifest.json),
 * with safe CDN fallbacks and in-flight load deduplication.
 */

import {
  FilesetResolver,
  GestureRecognizer,
  FaceLandmarker,
  PoseLandmarker,
  ImageSegmenter,
  FaceDetector,
  ObjectDetector,
  ImageClassifier,
} from "@mediapipe/tasks-vision";

const WASM_LOCAL_URL = "/wasm";
const WASM_REMOTE_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.1/wasm";

const GESTURE_TASK_LOCAL = "/models/gesture_recognizer.task";
const GESTURE_TASK_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task";

const FACE_TASK_LOCAL = "/models/face_landmarker.task";
const FACE_TASK_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

const POSE_TASK_LOCAL = "/models/pose_landmarker_full.task";
const POSE_TASK_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";

const SEGMENTER_MODEL_LOCAL = "/models/mediapipe/image_segmenter/selfie_segmenter_landscape.tflite";
const SEGMENTER_MODEL_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite";

const FACE_DETECT_LOCAL = "/models/mediapipe/face_detector/blaze_face_short_range.tflite";
const FACE_DETECT_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite";

const OBJECT_DETECT_LOCAL = "/models/mediapipe/object_detector/efficientdet_lite0.tflite";
const OBJECT_DETECT_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/latest/efficientdet_lite0.tflite";

const IMAGE_CLASSIFY_LOCAL = "/models/mediapipe/image_classifier/efficientnet_lite0.tflite";
const IMAGE_CLASSIFY_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/image_classifier/efficientnet_lite0/int8/latest/efficientnet_lite0.tflite";

class MediaPipeVisionManager {
  private lastGestureTimestampMs = 0;
  private lastFaceTimestampMs = 0;
  private lastSegmenterTimestampMs = 0;

  /**
   * Shared strictly-monotonic timestamp for the singleton GestureRecognizer so
   * switching between Mystic VFX, MotionSense, Air Draw, Creative Studio, and Hand Gestures never
   * triggers silent MediaPipe `Packet timestamp mismatch` exceptions.
   */
  public nextGestureTimestamp(nowMs: number = performance.now()): number {
    const next = Math.max(this.lastGestureTimestampMs + 1, Math.floor(nowMs));
    this.lastGestureTimestampMs = next;
    return next;
  }

  public nextFaceTimestamp(nowMs: number = performance.now()): number {
    const next = Math.max(this.lastFaceTimestampMs + 1, Math.floor(nowMs));
    this.lastFaceTimestampMs = next;
    return next;
  }

  public nextSegmenterTimestamp(nowMs: number = performance.now()): number {
    const next = Math.max(this.lastSegmenterTimestampMs + 1, Math.floor(nowMs));
    this.lastSegmenterTimestampMs = next;
    return next;
  }

  private visionWasm: any = null;
  private wasmLoadPromise: Promise<any> | null = null;

  private gestureRecognizer: GestureRecognizer | null = null;
  private gestureLoadPromise: Promise<GestureRecognizer | null> | null = null;

  private faceLandmarker: FaceLandmarker | null = null;
  private faceLoadPromise: Promise<FaceLandmarker | null> | null = null;

  private poseLandmarker: PoseLandmarker | null = null;
  private poseLoadPromise: Promise<PoseLandmarker | null> | null = null;

  private imageSegmenter: ImageSegmenter | null = null;
  private segmenterLoadPromise: Promise<ImageSegmenter | null> | null = null;

  private faceDetector: FaceDetector | null = null;
  private faceDetectorLoadPromise: Promise<FaceDetector | null> | null = null;

  private imageFaceDetector: FaceDetector | null = null;
  private imageFaceDetectorLoadPromise: Promise<FaceDetector | null> | null = null;

  private objectDetector: ObjectDetector | null = null;
  private objectDetectorLoadPromise: Promise<ObjectDetector | null> | null = null;

  private imageClassifier: ImageClassifier | null = null;
  private imageClassifierLoadPromise: Promise<ImageClassifier | null> | null = null;

  private imagePoseLandmarker: PoseLandmarker | null = null;
  private imagePoseLoadPromise: Promise<PoseLandmarker | null> | null = null;

  private imageSegmenterSnapshot: ImageSegmenter | null = null;
  private imageSegmenterSnapshotLoadPromise: Promise<ImageSegmenter | null> | null = null;

  private async ensureWasm(): Promise<any> {
    if (this.visionWasm) return this.visionWasm;
    if (this.wasmLoadPromise) return this.wasmLoadPromise;

    this.wasmLoadPromise = (async () => {
      try {
        this.visionWasm = await FilesetResolver.forVisionTasks(WASM_LOCAL_URL);
        return this.visionWasm;
      } catch (err) {
        console.warn("[MediaPipeLoader] Local /wasm init failed; falling back to CDN WASM:", err);
        this.visionWasm = await FilesetResolver.forVisionTasks(WASM_REMOTE_URL);
        return this.visionWasm;
      }
    })();

    try {
      return await this.wasmLoadPromise;
    } finally {
      this.wasmLoadPromise = null;
    }
  }

  private async createWithFallback<T>(
    label: string,
    localAssetPath: string,
    remoteAssetPath: string,
    factory: (wasm: any, assetPath: string) => Promise<T>
  ): Promise<T | null> {
    try {
      const wasm = await this.ensureWasm();
      try {
        return await factory(wasm, localAssetPath);
      } catch (localErr) {
        console.warn(
          `[MediaPipeLoader] Local ${label} failed (${localAssetPath}); trying CDN fallback:`,
          localErr
        );
        return await factory(wasm, remoteAssetPath);
      }
    } catch (err) {
      console.warn(`[MediaPipeLoader] Could not load ${label}:`, err);
      return null;
    }
  }

  public async getGestureRecognizer(): Promise<GestureRecognizer | null> {
    if (this.gestureRecognizer) return this.gestureRecognizer;
    if (this.gestureLoadPromise) return this.gestureLoadPromise;

    this.gestureLoadPromise = this.createWithFallback(
      "GestureRecognizer",
      GESTURE_TASK_LOCAL,
      GESTURE_TASK_REMOTE,
      (wasm, modelAssetPath) =>
        GestureRecognizer.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.5,
        })
    ).then((instance) => {
      this.gestureRecognizer = instance;
      return instance;
    });

    try {
      return await this.gestureLoadPromise;
    } finally {
      this.gestureLoadPromise = null;
    }
  }

  public async getFaceLandmarker(): Promise<FaceLandmarker | null> {
    if (this.faceLandmarker) return this.faceLandmarker;
    if (this.faceLoadPromise) return this.faceLoadPromise;

    this.faceLoadPromise = this.createWithFallback(
      "FaceLandmarker",
      FACE_TASK_LOCAL,
      FACE_TASK_REMOTE,
      (wasm, modelAssetPath) =>
        FaceLandmarker.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "VIDEO",
          numFaces: 1,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
          outputFacialTransformationMatrixes: false,
          outputFaceBlendshapes: true,
        })
    ).then((instance) => {
      this.faceLandmarker = instance;
      return instance;
    });

    try {
      return await this.faceLoadPromise;
    } finally {
      this.faceLoadPromise = null;
    }
  }

  public async getPoseLandmarker(): Promise<PoseLandmarker | null> {
    if (this.poseLandmarker) return this.poseLandmarker;
    if (this.poseLoadPromise) return this.poseLoadPromise;

    this.poseLoadPromise = this.createWithFallback(
      "PoseLandmarker",
      POSE_TASK_LOCAL,
      POSE_TASK_REMOTE,
      (wasm, modelAssetPath) =>
        PoseLandmarker.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        })
    ).then((instance) => {
      this.poseLandmarker = instance;
      return instance;
    });

    try {
      return await this.poseLoadPromise;
    } finally {
      this.poseLoadPromise = null;
    }
  }

  public async getImageSegmenter(): Promise<ImageSegmenter | null> {
    if (this.imageSegmenter) return this.imageSegmenter;
    if (this.segmenterLoadPromise) return this.segmenterLoadPromise;

    this.segmenterLoadPromise = this.createWithFallback(
      "ImageSegmenter",
      SEGMENTER_MODEL_LOCAL,
      SEGMENTER_MODEL_REMOTE,
      (wasm, modelAssetPath) =>
        ImageSegmenter.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "VIDEO",
          outputCategoryMask: true,
          outputConfidenceMasks: false,
        })
    ).then((instance) => {
      this.imageSegmenter = instance;
      return instance;
    });

    try {
      return await this.segmenterLoadPromise;
    } finally {
      this.segmenterLoadPromise = null;
    }
  }

  public async getFaceDetector(): Promise<FaceDetector | null> {
    if (this.faceDetector) return this.faceDetector;
    if (this.faceDetectorLoadPromise) return this.faceDetectorLoadPromise;

    this.faceDetectorLoadPromise = this.createWithFallback(
      "FaceDetector",
      FACE_DETECT_LOCAL,
      FACE_DETECT_REMOTE,
      (wasm, modelAssetPath) =>
        FaceDetector.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "VIDEO",
          minDetectionConfidence: 0.5,
        })
    ).then((instance) => {
      this.faceDetector = instance;
      return instance;
    });

    try {
      return await this.faceDetectorLoadPromise;
    } finally {
      this.faceDetectorLoadPromise = null;
    }
  }

  public async getImageFaceDetector(): Promise<FaceDetector | null> {
    if (this.imageFaceDetector) return this.imageFaceDetector;
    if (this.imageFaceDetectorLoadPromise) return this.imageFaceDetectorLoadPromise;

    this.imageFaceDetectorLoadPromise = this.createWithFallback(
      "FaceDetector(IMAGE)",
      FACE_DETECT_LOCAL,
      FACE_DETECT_REMOTE,
      (wasm, modelAssetPath) =>
        FaceDetector.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "IMAGE",
          minDetectionConfidence: 0.4,
        })
    ).then((instance) => {
      this.imageFaceDetector = instance;
      return instance;
    });

    try {
      return await this.imageFaceDetectorLoadPromise;
    } finally {
      this.imageFaceDetectorLoadPromise = null;
    }
  }

  public async getObjectDetector(minScore: number = 0.28): Promise<ObjectDetector | null> {
    if (this.objectDetector) return this.objectDetector;
    if (this.objectDetectorLoadPromise) return this.objectDetectorLoadPromise;

    this.objectDetectorLoadPromise = this.createWithFallback(
      "ObjectDetector",
      OBJECT_DETECT_LOCAL,
      OBJECT_DETECT_REMOTE,
      (wasm, modelAssetPath) =>
        ObjectDetector.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "IMAGE",
          scoreThreshold: minScore,
          maxResults: 12,
        })
    ).then((instance) => {
      this.objectDetector = instance;
      return instance;
    });

    try {
      return await this.objectDetectorLoadPromise;
    } finally {
      this.objectDetectorLoadPromise = null;
    }
  }

  public async getImageClassifier(maxResults: number = 5): Promise<ImageClassifier | null> {
    if (this.imageClassifier) return this.imageClassifier;
    if (this.imageClassifierLoadPromise) return this.imageClassifierLoadPromise;

    this.imageClassifierLoadPromise = this.createWithFallback(
      "ImageClassifier",
      IMAGE_CLASSIFY_LOCAL,
      IMAGE_CLASSIFY_REMOTE,
      (wasm, modelAssetPath) =>
        ImageClassifier.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "IMAGE",
          maxResults,
        })
    ).then((instance) => {
      this.imageClassifier = instance;
      return instance;
    });

    try {
      return await this.imageClassifierLoadPromise;
    } finally {
      this.imageClassifierLoadPromise = null;
    }
  }

  public async getImagePoseLandmarker(): Promise<PoseLandmarker | null> {
    if (this.imagePoseLandmarker) return this.imagePoseLandmarker;
    if (this.imagePoseLoadPromise) return this.imagePoseLoadPromise;

    this.imagePoseLoadPromise = this.createWithFallback(
      "PoseLandmarker(IMAGE)",
      POSE_TASK_LOCAL,
      POSE_TASK_REMOTE,
      (wasm, modelAssetPath) =>
        PoseLandmarker.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "IMAGE",
          numPoses: 1,
          minPoseDetectionConfidence: 0.45,
          minPosePresenceConfidence: 0.45,
        })
    ).then((instance) => {
      this.imagePoseLandmarker = instance;
      return instance;
    });

    try {
      return await this.imagePoseLoadPromise;
    } finally {
      this.imagePoseLoadPromise = null;
    }
  }

  public async getImageSegmenterSnapshot(): Promise<ImageSegmenter | null> {
    if (this.imageSegmenterSnapshot) return this.imageSegmenterSnapshot;
    if (this.imageSegmenterSnapshotLoadPromise) return this.imageSegmenterSnapshotLoadPromise;

    this.imageSegmenterSnapshotLoadPromise = this.createWithFallback(
      "ImageSegmenter(IMAGE)",
      SEGMENTER_MODEL_LOCAL,
      SEGMENTER_MODEL_REMOTE,
      (wasm, modelAssetPath) =>
        ImageSegmenter.createFromOptions(wasm, {
          baseOptions: { modelAssetPath },
          runningMode: "IMAGE",
          outputCategoryMask: true,
          outputConfidenceMasks: false,
        })
    ).then((instance) => {
      this.imageSegmenterSnapshot = instance;
      return instance;
    });

    try {
      return await this.imageSegmenterSnapshotLoadPromise;
    } finally {
      this.imageSegmenterSnapshotLoadPromise = null;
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
    if (this.imageSegmenter) {
      this.imageSegmenter.close();
      this.imageSegmenter = null;
    }
    if (this.faceDetector) {
      this.faceDetector.close();
      this.faceDetector = null;
    }
    if (this.imageFaceDetector) {
      this.imageFaceDetector.close();
      this.imageFaceDetector = null;
    }
    if (this.objectDetector) {
      this.objectDetector.close();
      this.objectDetector = null;
    }
    if (this.imageClassifier) {
      this.imageClassifier.close();
      this.imageClassifier = null;
    }
    if (this.imagePoseLandmarker) {
      this.imagePoseLandmarker.close();
      this.imagePoseLandmarker = null;
    }
    if (this.imageSegmenterSnapshot) {
      this.imageSegmenterSnapshot.close();
      this.imageSegmenterSnapshot = null;
    }
  }
}

export const visionManager = new MediaPipeVisionManager();
