import { MutableRefObject, useCallback, useEffect, useRef, useState } from "react";
import {
  ApiHttpError,
  clearVisualMemoryRequest,
  DetectedObjectItem,
  detectObjectsInFrame,
  extractTextFromFrame,
  isBackendAvailable,
  ObjectInventorySummary,
  OCRResponse,
  SceneEventItem,
  TrackedObjectSummary,
  VisualMemorySnapshotResponse,
} from "../api/client";
import {
  browserClearVisualMemory,
  browserDetectObjects,
  browserExtractText,
} from "../vision/browserVisionEngine";
import { DashboardMode } from "../components/ModeTabs";
import {
  ClientOverlaySmoother,
  computeGlassesPlacement,
  computeHatPlacement,
  computeMustachePlacement,
} from "../vision/arGeometry";
import { Body3DManager, BodyTelemetry } from "../vision/body3DManager";
import { CanvasDrawer } from "../vision/canvasDrawer";
import {
  ExpressionScores,
  ExpressionStates,
  FacialExpressionEngine,
} from "../vision/expressionEngine";
import { AVAILABLE_3D_MODELS, FILTER_CYCLE } from "../vision/filterCatalog";
import {
  ClientGestureActionTrigger,
  ClientGestureStabilityTracker,
  DEFAULT_GESTURE_MAPPINGS,
  GESTURE_CONFIDENCE_THRESHOLD_DEFAULT,
  GESTURE_NONE,
  GestureIgnoreReason,
  HandSide,
  isSafeGestureAction,
  resolveHandGesture,
  SafeGestureActionId,
  selectPrimaryHandGesture,
} from "../vision/gestureRules";
import { Glasses3DManager, HeadPoseTelemetry } from "../vision/glasses3DManager";
import { visionManager } from "../vision/mediaPipeLoader";

const MODEL_3D_IDS = new Set(AVAILABLE_3D_MODELS.map((m) => m.id));

interface UseVisionPipelineArgs {
  videoRef: MutableRefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  isPreviewPaused?: boolean;
  tickFps: () => void;
  currentMode: DashboardMode;
  mirrorCamera: boolean;
  devModeRef: MutableRefObject<boolean>;
  activeFilterRef: MutableRefObject<string>;
  setActiveFilter: (next: string | ((prev: string) => string)) => void;
  clearOverlays: () => void;
  glasses3DManagerRef: MutableRefObject<Glasses3DManager | null>;
  body3DManagerRef: MutableRefObject<Body3DManager | null>;
  filterImagesRef: MutableRefObject<Record<string, HTMLImageElement>>;
  onVisionError: (err: string | null) => void;
  ocrIntervalMs?: number;
  gestureControlEnabled?: boolean;
  gestureMappings?: Record<string, SafeGestureActionId>;
  gestureMinConfidence?: number;
  onGestureAction?: (actionId: SafeGestureActionId) => boolean;
}

export function useVisionPipeline({
  videoRef,
  isStreaming,
  isPreviewPaused = false,
  tickFps,
  currentMode,
  mirrorCamera,
  devModeRef,
  activeFilterRef,
  setActiveFilter,
  clearOverlays,
  glasses3DManagerRef,
  body3DManagerRef,
  filterImagesRef,
  onVisionError,
  ocrIntervalMs = 2000,
  gestureControlEnabled = true,
  gestureMappings = DEFAULT_GESTURE_MAPPINGS,
  gestureMinConfidence = GESTURE_CONFIDENCE_THRESHOLD_DEFAULT,
  onGestureAction,
}: UseVisionPipelineArgs) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCtxRef = useRef<CanvasRenderingContext2D | null>(null);
  const overlayCanvasElRef = useRef<HTMLCanvasElement | null>(null);
  const inferenceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const inferenceCtxRef = useRef<CanvasRenderingContext2D | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCtxRef = useRef<CanvasRenderingContext2D | null>(null);
  const canvasHasDrawingRef = useRef<boolean>(false);
  const inferenceMaxWidthRef = useRef<number>(640);

  const currentModeRef = useRef<DashboardMode>(currentMode);
  const mirrorCameraRef = useRef<boolean>(mirrorCamera);
  const isPreviewPausedRef = useRef<boolean>(isPreviewPaused);
  const gestureControlEnabledRef = useRef<boolean>(gestureControlEnabled);
  const gestureMappingsRef = useRef<Record<string, SafeGestureActionId>>(gestureMappings);
  const gestureMinConfidenceRef = useRef<number>(gestureMinConfidence);
  const onGestureActionRef = useRef<((actionId: SafeGestureActionId) => boolean) | undefined>(
    onGestureAction
  );
  const lastTelemetryUiUpdateRef = useRef<number>(-Infinity);
  const toastTimeoutRef = useRef<number | null>(null);

  const stabilityTrackerRef = useRef(new ClientGestureStabilityTracker(7, 5));
  const actionTriggerRef = useRef(new ClientGestureActionTrigger(0.65));
  const overlaySmootherRef = useRef(new ClientOverlaySmoother());
  const overlayAlphaRef = useRef<number>(0);
  const expressionEngineRef = useRef(new FacialExpressionEngine());
  const [arTrackingStatus, setArTrackingStatus] = useState<
    "idle" | "loading" | "searching" | "tracking"
  >("idle");
  const setArTrackingStatusIfChanged = useCallback(
    (next: "idle" | "loading" | "searching" | "tracking") => {
      setArTrackingStatus((prev) => (prev === next ? prev : next));
    },
    []
  );

  const [detectedObjects, setDetectedObjects] = useState<DetectedObjectItem[]>([]);
  const detectedObjectsRef = useRef<DetectedObjectItem[]>([]);
  const [trackingEnabled, setTrackingEnabled] = useState<boolean>(true);
  const trackingEnabledRef = useRef<boolean>(true);
  const [trackedObjects, setTrackedObjects] = useState<TrackedObjectSummary[]>([]);
  const [objectInventory, setObjectInventory] = useState<ObjectInventorySummary | null>(null);
  const [recentEvents, setRecentEvents] = useState<SceneEventItem[]>([]);
  const [cameraMotionDetected, setCameraMotionDetected] = useState<boolean>(false);

  const [continuousOcrEnabled, setContinuousOcrEnabled] = useState<boolean>(false);
  const [continuousOcrProcessing, setContinuousOcrProcessing] = useState<boolean>(false);
  const [continuousOcrResult, setContinuousOcrResult] = useState<OCRResponse | null>(null);
  const ocrInFlightRef = useRef<boolean>(false);
  const lastOcrVideoTimeRef = useRef<number>(-1);
  const lastOcrFrameSigRef = useRef<string>("");
  const lastOcrOutcomeRef = useRef<string>("");
  const objectsOverlayDirtyRef = useRef<boolean>(true);
  const objectPollStateRef = useRef({
    inFlight: false,
    nextAllowedAtMs: 0,
    consecutiveFailures: 0,
  });

  const [detectedGesture, setDetectedGesture] = useState<string>(GESTURE_NONE);
  const [gestureConfidence, setGestureConfidence] = useState<number>(0);
  const [detectedHandedness, setDetectedHandedness] = useState<HandSide>("Unknown");
  const [stableGesture, setStableGesture] = useState<string>(GESTURE_NONE);
  const [actionToast, setActionToast] = useState<string | null>(null);
  const [lastTriggeredAction, setLastTriggeredAction] = useState<string | null>(null);
  const [gestureIgnoredReason, setGestureIgnoredReason] = useState<GestureIgnoreReason | null>(null);
  const [gestureIgnoredMessage, setGestureIgnoredMessage] = useState<string | null>(null);
  const [gestureAwaitingNeutral, setGestureAwaitingNeutral] = useState<boolean>(false);
  const [cooldownProgress, setCooldownProgress] = useState<number>(1.0);
  const [landmarksCount, setLandmarksCount] = useState<number>(0);
  const [poseTelemetry, setPoseTelemetry] = useState<HeadPoseTelemetry | null>(null);
  const [bodyTelemetry, setBodyTelemetry] = useState<BodyTelemetry | null>(null);

  const [expressionScores, setExpressionScores] = useState<ExpressionScores>({
    smile: 0,
    mouthOpen: 0,
    blinkLeft: 0,
    blinkRight: 0,
    browRaise: 0,
    cheekPuff: 0,
    pucker: 0,
  });
  const [expressionStates, setExpressionStates] = useState<ExpressionStates>({
    isSmiling: false,
    isMouthOpen: false,
    isBlinking: false,
    isWinkingLeft: false,
    isWinkingRight: false,
    isBrowRaised: false,
    isCheekPuff: false,
    primaryExpression: "neutral",
  });

  useEffect(() => {
    currentModeRef.current = currentMode;
    objectsOverlayDirtyRef.current = true;
  }, [currentMode]);

  useEffect(() => {
    mirrorCameraRef.current = mirrorCamera;
    objectsOverlayDirtyRef.current = true;
  }, [mirrorCamera]);

  useEffect(() => {
    trackingEnabledRef.current = trackingEnabled;
    objectsOverlayDirtyRef.current = true;
  }, [trackingEnabled]);

  useEffect(() => {
    isPreviewPausedRef.current = isPreviewPaused;
  }, [isPreviewPaused]);

  useEffect(() => {
    gestureControlEnabledRef.current = gestureControlEnabled;
    if (!gestureControlEnabled) {
      stabilityTrackerRef.current.reset();
      actionTriggerRef.current.reset();
      setStableGesture((prev) => (prev === GESTURE_NONE ? prev : GESTURE_NONE));
      setGestureAwaitingNeutral((prev) => (prev ? false : prev));
      setGestureIgnoredReason((prev) => (prev === "disabled" ? prev : "disabled"));
      setGestureIgnoredMessage((prev) =>
        prev === "Gesture control is disabled." ? prev : "Gesture control is disabled."
      );
    } else {
      setGestureIgnoredReason((prev) => (prev === "disabled" ? null : prev));
      setGestureIgnoredMessage((prev) => (prev === "Gesture control is disabled." ? null : prev));
    }
  }, [gestureControlEnabled]);

  useEffect(() => {
    gestureMappingsRef.current = gestureMappings;
  }, [gestureMappings]);

  useEffect(() => {
    gestureMinConfidenceRef.current = gestureMinConfidence;
  }, [gestureMinConfidence]);

  useEffect(() => {
    onGestureActionRef.current = onGestureAction;
  }, [onGestureAction]);

  const setDetections = useCallback((dets: DetectedObjectItem[]) => {
    detectedObjectsRef.current = dets;
    objectsOverlayDirtyRef.current = true;
    setDetectedObjects(dets);
  }, []);

  const resetModeTelemetry = useCallback((leavingMode?: DashboardMode | null) => {
    setLandmarksCount((prev) => (prev === 0 ? prev : 0));
    if (!leavingMode || leavingMode !== "filters") {
      setPoseTelemetry((prev) => (prev === null ? prev : null));
    }
    if (!leavingMode || leavingMode !== "body") {
      setBodyTelemetry((prev) => (prev === null ? prev : null));
    }
    if (!leavingMode || (leavingMode !== "filters" && leavingMode !== "body")) {
      overlayAlphaRef.current = 0;
      overlaySmootherRef.current.reset();
      setArTrackingStatusIfChanged("idle");
    }
    if (!leavingMode || leavingMode !== "gestures") {
      stabilityTrackerRef.current.reset();
      actionTriggerRef.current.reset();
      setDetectedGesture((prev) => (prev === GESTURE_NONE ? prev : GESTURE_NONE));
      setGestureConfidence((prev) => (prev === 0 ? prev : 0));
      setDetectedHandedness((prev) => (prev === "Unknown" ? prev : "Unknown"));
      setStableGesture((prev) => (prev === GESTURE_NONE ? prev : GESTURE_NONE));
      setGestureAwaitingNeutral((prev) => (prev ? false : prev));
      setGestureIgnoredReason((prev) => (prev === null ? prev : null));
      setGestureIgnoredMessage((prev) => (prev === null ? prev : null));
      setCooldownProgress((prev) => (prev === 1.0 ? prev : 1.0));
    }
  }, []);

  const resetTrackingState = useCallback(() => {
    detectedObjectsRef.current = [];
    objectsOverlayDirtyRef.current = true;
    setDetectedObjects((prev) => (prev.length === 0 ? prev : []));
    setTrackedObjects((prev) => (prev.length === 0 ? prev : []));
    setObjectInventory((prev) => (prev === null ? prev : null));
    setRecentEvents((prev) => (prev.length === 0 ? prev : []));
    setCameraMotionDetected((prev) => (prev ? false : prev));
  }, []);

  const applyMemorySnapshot = useCallback((snapshot: VisualMemorySnapshotResponse) => {
    setTrackedObjects(snapshot.active_tracks ?? []);
    setRecentEvents((snapshot.events ?? []).slice(-8).reverse());
    setCameraMotionDetected(Boolean(snapshot.camera_motion_detected));
  }, []);

  const clearVisualMemory = useCallback(async () => {
    resetTrackingState();
    browserClearVisualMemory();
    if (!isBackendAvailable()) return;
    try {
      await clearVisualMemoryRequest();
    } catch {
      // Backend might be unavailable; local tracking UI state is cleared immediately
    }
  }, [resetTrackingState]);

  const captureVideoFrameBase64 = useCallback(
    (video: HTMLVideoElement, maxWidth: number = 640, quality: number = 0.85): string | null => {
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const targetW = Math.min(vw, maxWidth);
      const targetH = Math.max(1, Math.round((vh / vw) * targetW));

      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement("canvas");
        captureCtxRef.current = captureCanvasRef.current.getContext("2d", { alpha: false });
      }
      const offscreen = captureCanvasRef.current;
      const octx = captureCtxRef.current;
      if (!octx) return null;

      if (offscreen.width !== targetW || offscreen.height !== targetH) {
        offscreen.width = targetW;
        offscreen.height = targetH;
      }
      octx.drawImage(video, 0, 0, targetW, targetH);
      return offscreen.toDataURL("image/jpeg", quality).split(",")[1];
    },
    []
  );

  useEffect(() => {
    if (!isStreaming) {
      resetTrackingState();
      resetModeTelemetry();
      setContinuousOcrEnabled(false);
      setContinuousOcrProcessing(false);
      setContinuousOcrResult(null);
      ocrInFlightRef.current = false;
      lastOcrVideoTimeRef.current = -1;
      lastOcrFrameSigRef.current = "";
      lastOcrOutcomeRef.current = "";
    }
  }, [isStreaming, resetTrackingState, resetModeTelemetry]);

  // Independent throttled continuous OCR loop (strictly outside RAF render loop, never overlaps)
  useEffect(() => {
    if (!isStreaming || !continuousOcrEnabled) {
      setContinuousOcrProcessing(false);
      if (!continuousOcrEnabled) {
        setContinuousOcrResult(null);
        lastOcrFrameSigRef.current = "";
        lastOcrOutcomeRef.current = "";
      }
      return;
    }

    let cancelled = false;
    let timerId: number | null = null;
    let activeController: AbortController | null = null;
    const effectiveInterval = Math.max(800, ocrIntervalMs);

    const scheduleNext = (delayMs: number) => {
      if (cancelled) return;
      timerId = window.setTimeout(() => {
        void runContinuousOcrStep();
      }, delayMs);
    };

    const runContinuousOcrStep = async () => {
      if (cancelled || ocrInFlightRef.current) return;

      const video = videoRef.current;
      if (!video || video.readyState < 2 || video.currentTime === lastOcrVideoTimeRef.current) {
        scheduleNext(effectiveInterval);
        return;
      }

      const b64 = captureVideoFrameBase64(video, 720, 0.85);
      if (!b64) {
        scheduleNext(effectiveInterval);
        return;
      }

      const frameSig = `${b64.length}:${b64.slice(0, 64)}:${b64.slice(-64)}`;
      if (frameSig === lastOcrFrameSigRef.current) {
        lastOcrVideoTimeRef.current = video.currentTime;
        scheduleNext(effectiveInterval);
        return;
      }

      lastOcrVideoTimeRef.current = video.currentTime;
      lastOcrFrameSigRef.current = frameSig;
      ocrInFlightRef.current = true;
      setContinuousOcrProcessing(true);

      const controller = new AbortController();
      activeController = controller;

      try {
        const res = isBackendAvailable()
          ? await extractTextFromFrame(b64, "en-US", controller.signal)
          : await browserExtractText(b64);
        if (cancelled) return;
        const outcomeSig = `${res.status}|${res.text}|${res.error ?? ""}`;
        if (outcomeSig !== lastOcrOutcomeRef.current) {
          lastOcrOutcomeRef.current = outcomeSig;
          setContinuousOcrResult(res);
        }
      } catch (err) {
        if (cancelled || (err instanceof DOMException && err.name === "AbortError")) {
          return;
        }
        const message = err instanceof Error ? err.message : "Continuous OCR failed.";
        const outcomeSig = `error||${message}`;
        if (outcomeSig !== lastOcrOutcomeRef.current) {
          lastOcrOutcomeRef.current = outcomeSig;
          setContinuousOcrResult({
            status: "error",
            available: false,
            engine: null,
            language: "en-US",
            text: "",
            lines: [],
            blocks: [],
            confidence_supported: false,
            average_confidence: null,
            error: message,
          });
        }
      } finally {
        ocrInFlightRef.current = false;
        activeController = null;
        if (!cancelled) {
          setContinuousOcrProcessing(false);
          scheduleNext(effectiveInterval);
        }
      }
    };

    // Start first read quickly once opted-in, then throttle subsequent polls cleanly
    scheduleNext(50);

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      if (activeController) {
        activeController.abort();
      }
      ocrInFlightRef.current = false;
      setContinuousOcrProcessing(false);
    };
  }, [isStreaming, continuousOcrEnabled, ocrIntervalMs, captureVideoFrameBase64, videoRef]);

  // Unified single-RAF inference & rendering loop
  useEffect(() => {
    if (!isStreaming) return;

    let animId = 0;
    let cancelled = false;
    let lastVideoTime = -1;
    let lastModeSeen: DashboardMode | null = null;
    let lastMirrorSeen = mirrorCameraRef.current;
    let previewTelemetryReset = false;
    let lastBodyAccessoryRequested: string | null = null;
    let lastRuntimeErrAt = 0;
    let detectController: AbortController | null = null;

    const cancelInFlightObjectDetection = () => {
      if (detectController) {
        detectController.abort();
        detectController = null;
      }
      objectPollStateRef.current.inFlight = false;
    };

    let cachedGestureRecognizer: Awaited<ReturnType<typeof visionManager.getGestureRecognizer>> = null;
    let cachedFaceLandmarker: Awaited<ReturnType<typeof visionManager.getFaceLandmarker>> = null;
    let cachedPoseLandmarker: Awaited<ReturnType<typeof visionManager.getPoseLandmarker>> = null;
    let loadingGesture = false;
    let loadingFace = false;
    let loadingPose = false;

    const getInferenceInputSource = (
      video: HTMLVideoElement,
      vw: number,
      vh: number
    ): HTMLVideoElement | HTMLCanvasElement => {
      const maxWidth = inferenceMaxWidthRef.current;
      if (vw <= maxWidth || vw <= 0 || vh <= 0) {
        return video;
      }
      if (!inferenceCanvasRef.current) {
        inferenceCanvasRef.current = document.createElement("canvas");
        inferenceCtxRef.current = inferenceCanvasRef.current.getContext("2d", {
          alpha: false,
          willReadFrequently: false,
        });
      }
      const infCanvas = inferenceCanvasRef.current;
      const infCtx = inferenceCtxRef.current;
      if (!infCtx) return video;

      const targetW = maxWidth;
      const targetH = Math.max(1, Math.round((vh / vw) * targetW));
      if (infCanvas.width !== targetW || infCanvas.height !== targetH) {
        infCanvas.width = targetW;
        infCanvas.height = targetH;
      }
      infCtx.drawImage(video, 0, 0, targetW, targetH);
      return infCanvas;
    };

    const clearOverlayIfNeeded = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
      if (canvasHasDrawingRef.current) {
        ctx.clearRect(0, 0, width, height);
        canvasHasDrawingRef.current = false;
      }
    };

    const renderLoop = () => {
      if (cancelled) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video && canvas && video.readyState >= 2) {
        const vw = video.videoWidth;
        const vh = video.videoHeight;
        let canvasResized = false;

        if (vw > 0 && vh > 0 && (canvas.width !== vw || canvas.height !== vh)) {
          canvas.width = vw;
          canvas.height = vh;
          canvasHasDrawingRef.current = false;
          objectsOverlayDirtyRef.current = true;
          canvasResized = true;
        }

        if (overlayCanvasElRef.current !== canvas) {
          overlayCanvasElRef.current = canvas;
          overlayCtxRef.current = canvas.getContext("2d");
        }
        const ctx = overlayCtxRef.current;
        if (ctx) {
          const mode = currentModeRef.current;
          const filter = activeFilterRef.current;
          const mirrored = mirrorCameraRef.current;
          const nowMs = performance.now();

          if (mode !== lastModeSeen) {
            clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
            objectsOverlayDirtyRef.current = true;
            previewTelemetryReset = false;
            if (lastModeSeen === "objects" && mode !== "objects") {
              cancelInFlightObjectDetection();
            }
            if (lastModeSeen !== null) {
              resetModeTelemetry(mode);
            }
            lastModeSeen = mode;
          }
          if (mirrored !== lastMirrorSeen) {
            objectsOverlayDirtyRef.current = true;
            lastMirrorSeen = mirrored;
          }

          const hasNewVideoFrame = video.currentTime !== lastVideoTime;

          try {
            if (mode === "gestures") {
              glasses3DManagerRef.current?.setVisible(false);
              body3DManagerRef.current?.setVisible(false);

              if (!cachedGestureRecognizer && !loadingGesture) {
                loadingGesture = true;
                void visionManager
                  .getGestureRecognizer()
                  .then((rec) => {
                    if (cancelled) return;
                    if (rec) {
                      cachedGestureRecognizer = rec;
                      onVisionError(null);
                    } else {
                      onVisionError("Hand gesture model failed to load. Check /models/gesture_recognizer.task or /wasm.");
                    }
                  })
                  .finally(() => {
                    loadingGesture = false;
                  });
              }

              if (isPreviewPausedRef.current) {
                if (nowMs - lastTelemetryUiUpdateRef.current > 120) {
                  lastTelemetryUiUpdateRef.current = nowMs;
                  setGestureIgnoredReason((prev) => (prev === "preview_paused" ? prev : "preview_paused"));
                  setGestureIgnoredMessage((prev) =>
                    prev === "Camera preview is paused." ? prev : "Camera preview is paused."
                  );
                }
              } else if (hasNewVideoFrame && cachedGestureRecognizer) {
                lastVideoTime = video.currentTime;
                tickFps();
                clearOverlayIfNeeded(ctx, canvas.width, canvas.height);

                const inputSource = getInferenceInputSource(video, vw, vh);
                const result = cachedGestureRecognizer.recognizeForVideo(inputSource, nowMs);

                if (result.landmarks && result.landmarks.length > 0) {
                  const handEntries: Array<{
                    gesture: string;
                    confidence: number;
                    isOK: boolean;
                    handedness: string | null;
                  }> = [];
                  let totalLandmarks = 0;
                  const resultAny = result as unknown as {
                    handednesses?: Array<Array<{ categoryName?: string }>>;
                    handedness?: Array<Array<{ categoryName?: string }>>;
                  };
                  const handednessList = resultAny.handednesses ?? resultAny.handedness;

                  for (let i = 0; i < result.landmarks.length; i++) {
                    const lms = result.landmarks[i];
                    totalLandmarks += lms.length;
                    const handClassified = resolveHandGesture(lms, result.gestures?.[i], 0.12);
                    const handednessLabel = handednessList?.[i]?.[0]?.categoryName ?? null;
                    CanvasDrawer.drawHandSkeleton(ctx, lms, canvas.width, canvas.height, handClassified.isOK);
                    canvasHasDrawingRef.current = true;
                    handEntries.push({ ...handClassified, handedness: handednessLabel });
                  }

                  const minConfidence = gestureMinConfidenceRef.current;
                  const selection = selectPrimaryHandGesture(handEntries, minConfidence);
                  const gestureForStability =
                    selection.conflict || selection.lowConfidenceRejected
                      ? GESTURE_NONE
                      : selection.gesture;
                  const stable = gestureControlEnabledRef.current
                    ? stabilityTrackerRef.current.update(gestureForStability)
                    : GESTURE_NONE;

                  const triggerOutcome = actionTriggerRef.current.processSafe({
                    enabled: gestureControlEnabledRef.current,
                    isStreaming: true,
                    previewPaused: isPreviewPausedRef.current,
                    trackingLost: false,
                    multiHandConflict: selection.conflict,
                    lowConfidenceRejected: selection.lowConfidenceRejected,
                    rawGesture: selection.gesture,
                    stableGesture: stable,
                    confidence: selection.confidence,
                    minConfidence,
                    mappings: gestureMappingsRef.current,
                  });

                  if (nowMs - lastTelemetryUiUpdateRef.current > 120) {
                    lastTelemetryUiUpdateRef.current = nowMs;
                    if (devModeRef.current) {
                      setLandmarksCount(totalLandmarks);
                    }
                    setDetectedGesture(selection.gesture);
                    setGestureConfidence(selection.confidence);
                    setDetectedHandedness(selection.handedness);
                    setStableGesture(stable);
                    setCooldownProgress(triggerOutcome.cooldownProgress);
                    setGestureAwaitingNeutral(triggerOutcome.awaitingNeutral);
                    setGestureIgnoredReason(triggerOutcome.ignoredReason);
                    setGestureIgnoredMessage(triggerOutcome.ignoredMessage);
                  }

                  if (
                    gestureControlEnabledRef.current &&
                    triggerOutcome.actionId &&
                    isSafeGestureAction(triggerOutcome.actionId) &&
                    triggerOutcome.actionId !== "none"
                  ) {
                    let executed = false;
                    if (onGestureActionRef.current) {
                      executed = onGestureActionRef.current(triggerOutcome.actionId);
                    } else if (triggerOutcome.actionId === "next_filter") {
                      setActiveFilter((prev) => {
                        const idx = FILTER_CYCLE.indexOf(prev);
                        const nextIdx = (idx + 1) % FILTER_CYCLE.length;
                        return FILTER_CYCLE[nextIdx];
                      });
                      executed = true;
                    } else if (triggerOutcome.actionId === "clear_overlays") {
                      clearOverlays();
                      executed = true;
                    }

                    if (executed) {
                      const label = triggerOutcome.actionLabel ?? triggerOutcome.actionId;
                      setLastTriggeredAction(label);
                      setActionToast(`ACTION: ${label}`);
                      setGestureIgnoredReason(null);
                      setGestureIgnoredMessage(null);
                      if (toastTimeoutRef.current) clearTimeout(toastTimeoutRef.current);
                      toastTimeoutRef.current = window.setTimeout(() => setActionToast(null), 1600);
                    }
                  }
                } else {
                  stabilityTrackerRef.current.reset();
                  const lostOutcome = actionTriggerRef.current.processSafe({
                    enabled: gestureControlEnabledRef.current,
                    isStreaming: true,
                    previewPaused: isPreviewPausedRef.current,
                    trackingLost: true,
                    rawGesture: GESTURE_NONE,
                    stableGesture: GESTURE_NONE,
                    confidence: 0,
                    minConfidence: gestureMinConfidenceRef.current,
                    mappings: gestureMappingsRef.current,
                  });
                  if (nowMs - lastTelemetryUiUpdateRef.current > 120) {
                    lastTelemetryUiUpdateRef.current = nowMs;
                    if (devModeRef.current) {
                      setLandmarksCount(0);
                    }
                    setDetectedGesture(GESTURE_NONE);
                    setGestureConfidence(0);
                    setDetectedHandedness("Unknown");
                    setStableGesture(GESTURE_NONE);
                    setCooldownProgress(lostOutcome.cooldownProgress);
                    setGestureAwaitingNeutral(false);
                    setGestureIgnoredReason(lostOutcome.ignoredReason);
                    setGestureIgnoredMessage(lostOutcome.ignoredMessage);
                  }
                }
              }
            } else if (mode === "body" || filter === "wings" || filter === "military_armor") {
              glasses3DManagerRef.current?.setVisible(false);

              if (!cachedPoseLandmarker && !loadingPose) {
                loadingPose = true;
                setArTrackingStatusIfChanged("loading");
                void visionManager
                  .getPoseLandmarker()
                  .then((pl) => {
                    if (cancelled) return;
                    if (pl) {
                      cachedPoseLandmarker = pl;
                      setArTrackingStatusIfChanged("searching");
                      onVisionError(null);
                    } else {
                      setArTrackingStatusIfChanged("idle");
                      onVisionError("Pose tracking model failed to load. Check /models/pose_landmarker_full.task or /wasm.");
                    }
                  })
                  .finally(() => {
                    loadingPose = false;
                  });
              }

              if (hasNewVideoFrame && cachedPoseLandmarker) {
                lastVideoTime = video.currentTime;
                tickFps();
                clearOverlayIfNeeded(ctx, canvas.width, canvas.height);

                const inputSource = getInferenceInputSource(video, vw, vh);
                const result = cachedPoseLandmarker.detectForVideo(inputSource, nowMs);

                if (result.landmarks && result.landmarks.length > 0) {
                  setArTrackingStatusIfChanged("tracking");
                  const poseLms = result.landmarks[0];
                  CanvasDrawer.drawPoseSkeleton(ctx, poseLms, canvas.width, canvas.height);
                  canvasHasDrawingRef.current = true;

                  if (body3DManagerRef.current) {
                    const accessory = filter === "military_armor" ? "military_armor" : "wings";
                    body3DManagerRef.current.setVisible(true);
                    if (lastBodyAccessoryRequested !== accessory) {
                      lastBodyAccessoryRequested = accessory;
                      void body3DManagerRef.current.setAccessory(accessory).catch((err) => {
                        const detail = err instanceof Error ? err.message : "Failed to load body accessory";
                        onVisionError(`Unable to load 3D accessory '${accessory}': ${detail}`);
                      });
                    }
                    body3DManagerRef.current.updateTracking(poseLms, canvas.width, canvas.height);
                    body3DManagerRef.current.render();
                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      lastTelemetryUiUpdateRef.current = nowMs;
                      setLandmarksCount(poseLms.length);
                      setBodyTelemetry(body3DManagerRef.current.getTelemetry());
                    }
                  }
                } else {
                  setArTrackingStatusIfChanged("searching");
                  body3DManagerRef.current?.updateTracking(null, canvas.width, canvas.height);
                  body3DManagerRef.current?.render();
                  if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                    lastTelemetryUiUpdateRef.current = nowMs;
                    setLandmarksCount(0);
                    setBodyTelemetry(null);
                  }
                }
              }
            } else if (mode === "filters") {
              body3DManagerRef.current?.setVisible(false);

              if (!cachedFaceLandmarker && !loadingFace) {
                loadingFace = true;
                setArTrackingStatusIfChanged("loading");
                void visionManager
                  .getFaceLandmarker()
                  .then((fl) => {
                    if (cancelled) return;
                    if (fl) {
                      cachedFaceLandmarker = fl;
                      setArTrackingStatusIfChanged("searching");
                      onVisionError(null);
                    } else {
                      setArTrackingStatusIfChanged("idle");
                      onVisionError("Face landmarker failed to load. Check /models/face_landmarker.task or /wasm.");
                    }
                  })
                  .finally(() => {
                    loadingFace = false;
                  });
              }

              if (hasNewVideoFrame && cachedFaceLandmarker) {
                lastVideoTime = video.currentTime;
                tickFps();

                const inputSource = getInferenceInputSource(video, vw, vh);
                const result = cachedFaceLandmarker.detectForVideo(inputSource, nowMs);

                if (result.faceLandmarks && result.faceLandmarks.length > 0) {
                  setArTrackingStatusIfChanged("tracking");
                  overlayAlphaRef.current = Math.min(1, overlayAlphaRef.current + 0.25);
                  const faceLms = result.faceLandmarks[0];

                  let mouthOpenScore = 0.0;
                  if (result.faceBlendshapes && result.faceBlendshapes.length > 0) {
                    const expr = expressionEngineRef.current.processBlendshapes(
                      result.faceBlendshapes[0].categories
                    );
                    mouthOpenScore = expr.scores.mouthOpen;
                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      setExpressionScores(expr.scores);
                      setExpressionStates(expr.states);
                    }
                  }

                  const matrixRaw = result.facialTransformationMatrixes?.[0]?.data ?? null;
                  const is3D = MODEL_3D_IDS.has(filter);

                  if (is3D) {
                    clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
                    if (glasses3DManagerRef.current) {
                      glasses3DManagerRef.current.setVisible(true);
                      glasses3DManagerRef.current.updateTracking(
                        faceLms,
                        canvas.width,
                        canvas.height,
                        matrixRaw,
                        mouthOpenScore
                      );
                      glasses3DManagerRef.current.render();
                      if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                        lastTelemetryUiUpdateRef.current = nowMs;
                        setLandmarksCount(faceLms.length);
                        setPoseTelemetry(glasses3DManagerRef.current.getTelemetry());
                      }
                    }
                  } else if (filter !== "none") {
                    clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
                    glasses3DManagerRef.current?.setVisible(false);

                    const img = filterImagesRef.current[filter];
                    if (img) {
                      let transform = { cx: 0, cy: 0, width: 0, angleDeg: 0 };
                      if (filter === "glasses") {
                        transform = computeGlassesPlacement(faceLms, canvas.width, canvas.height);
                      } else if (filter === "hat_2d") {
                        transform = computeHatPlacement(faceLms, canvas.width, canvas.height);
                      } else if (filter === "mustache_2d" || filter === "mustache") {
                        transform = computeMustachePlacement(faceLms, canvas.width, canvas.height);
                      }

                      if (transform.width > 10) {
                        const smoothed = overlaySmootherRef.current.smooth(
                          transform.cx,
                          transform.cy,
                          transform.width,
                          transform.angleDeg
                        );
                        CanvasDrawer.drawAROverlay(
                          ctx,
                          img,
                          smoothed.cx,
                          smoothed.cy,
                          smoothed.w,
                          smoothed.angle,
                          overlayAlphaRef.current
                        );
                        canvasHasDrawingRef.current = true;
                      }
                    }
                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      lastTelemetryUiUpdateRef.current = nowMs;
                      setLandmarksCount(faceLms.length);
                      setPoseTelemetry(null);
                    }
                  } else {
                    clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
                    glasses3DManagerRef.current?.setVisible(false);
                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      lastTelemetryUiUpdateRef.current = nowMs;
                      setLandmarksCount(faceLms.length);
                      setPoseTelemetry(null);
                    }
                  }
                } else {
                  setArTrackingStatusIfChanged("searching");
                  overlayAlphaRef.current = Math.max(0, overlayAlphaRef.current - 0.25);
                  clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
                  overlaySmootherRef.current.reset();
                  if (glasses3DManagerRef.current) {
                    glasses3DManagerRef.current.updateTracking(null, canvas.width, canvas.height);
                    glasses3DManagerRef.current.render();
                  }
                  if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                    lastTelemetryUiUpdateRef.current = nowMs;
                    setLandmarksCount(0);
                    setPoseTelemetry(null);
                  }
                }
              }
            } else if (mode === "objects") {
              glasses3DManagerRef.current?.setVisible(false);
              body3DManagerRef.current?.setVisible(false);

              if (hasNewVideoFrame) {
                lastVideoTime = video.currentTime;
                tickFps();
              }

              const pollState = objectPollStateRef.current;
              if (!pollState.inFlight && nowMs >= pollState.nextAllowedAtMs) {
                const base64 = captureVideoFrameBase64(video, 512, 0.78);
                if (base64) {
                  pollState.inFlight = true;
                  const controller = new AbortController();
                  detectController = controller;
                  const detectPromise = isBackendAvailable()
                    ? detectObjectsInFrame(base64, 0.28, trackingEnabledRef.current, controller.signal)
                    : browserDetectObjects(base64, 0.28, trackingEnabledRef.current);
                  detectPromise
                    .then((res) => {
                      if (
                        cancelled ||
                        controller.signal.aborted ||
                        currentModeRef.current !== "objects"
                      ) {
                        return;
                      }
                      const dets = res.detections ?? [];
                      pollState.consecutiveFailures = 0;
                      pollState.nextAllowedAtMs = performance.now() + 350;
                      setDetections(dets);
                      setObjectInventory(res.inventory ?? null);
                      if (trackingEnabledRef.current) {
                        setTrackedObjects(res.tracks ?? []);
                        setCameraMotionDetected(Boolean(res.camera_motion_detected));
                        const newEvents = res.events ?? [];
                        if (newEvents.length > 0) {
                          setRecentEvents((prev) => [...newEvents.slice().reverse(), ...prev].slice(0, 8));
                        }
                      } else {
                        setTrackedObjects([]);
                        setCameraMotionDetected(false);
                      }
                      onVisionError(null);
                    })
                    .catch((err) => {
                      if (
                        cancelled ||
                        controller.signal.aborted ||
                        (err instanceof DOMException && err.name === "AbortError") ||
                        currentModeRef.current !== "objects"
                      ) {
                        return;
                      }
                      pollState.consecutiveFailures += 1;
                      const isUnavailable = err instanceof ApiHttpError && err.status === 503;
                      const backoffMs = isUnavailable
                        ? 15000
                        : Math.min(15000, 1000 * Math.pow(2, pollState.consecutiveFailures - 1));
                      pollState.nextAllowedAtMs = performance.now() + backoffMs;
                      const reason = err instanceof Error ? err.message : "Object detection failed";
                      onVisionError(`${reason} (retrying in ${Math.round(backoffMs / 1000)}s).`);
                    })
                    .finally(() => {
                      if (detectController === controller) {
                        detectController = null;
                        pollState.inFlight = false;
                      }
                    });
                } else {
                  pollState.nextAllowedAtMs = nowMs + 350;
                }
              }

              if (objectsOverlayDirtyRef.current || canvasResized) {
                clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
                if (detectedObjectsRef.current.length > 0) {
                  CanvasDrawer.drawObjectDetections(
                    ctx,
                    detectedObjectsRef.current,
                    canvas.width,
                    canvas.height,
                    mirrored,
                    trackingEnabledRef.current
                  );
                  canvasHasDrawingRef.current = true;
                }
                objectsOverlayDirtyRef.current = false;
              }
            } else {
              glasses3DManagerRef.current?.setVisible(false);
              body3DManagerRef.current?.setVisible(false);
              clearOverlayIfNeeded(ctx, canvas.width, canvas.height);
              if (hasNewVideoFrame) {
                lastVideoTime = video.currentTime;
                tickFps();
              }
              if (!previewTelemetryReset) {
                previewTelemetryReset = true;
                setLandmarksCount(0);
                setPoseTelemetry(null);
                setBodyTelemetry(null);
              }
            }
          } catch (err) {
            if (nowMs - lastRuntimeErrAt > 3000) {
              lastRuntimeErrAt = nowMs;
              const detail = err instanceof Error ? err.message : "Vision frame processing error";
              console.warn("[useVisionPipeline] Runtime error:", err);
              onVisionError(`Vision runtime warning: ${detail}`);
            }
          }
        }
      }

      animId = requestAnimationFrame(renderLoop);
    };

    animId = requestAnimationFrame(renderLoop);

    return () => {
      cancelled = true;
      cancelAnimationFrame(animId);
      cancelInFlightObjectDetection();
    };
  }, [
    activeFilterRef,
    body3DManagerRef,
    captureVideoFrameBase64,
    clearOverlays,
    devModeRef,
    filterImagesRef,
    glasses3DManagerRef,
    isStreaming,
    onVisionError,
    resetModeTelemetry,
    setActiveFilter,
    setDetections,
    tickFps,
    videoRef,
  ]);

  return {
    canvasRef,
    captureVideoFrameBase64,
    detectedObjects,
    setDetections,
    trackingEnabled,
    setTrackingEnabled,
    trackedObjects,
    objectInventory,
    recentEvents,
    cameraMotionDetected,
    applyMemorySnapshot,
    resetTrackingState,
    clearVisualMemory,
    continuousOcrEnabled,
    setContinuousOcrEnabled,
    continuousOcrProcessing,
    continuousOcrResult,
    detectedGesture,
    gestureConfidence,
    detectedHandedness,
    stableGesture,
    actionToast,
    lastTriggeredAction,
    gestureIgnoredReason,
    gestureIgnoredMessage,
    gestureAwaitingNeutral,
    cooldownProgress,
    landmarksCount,
    arTrackingStatus,
    poseTelemetry,
    bodyTelemetry,
    expressionScores,
    expressionStates,
  };
}
