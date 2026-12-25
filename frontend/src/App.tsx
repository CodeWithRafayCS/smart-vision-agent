import { useCallback, useEffect, useRef, useState } from "react";
import {
  classifyFrame,
  detectFacesMediaPipe,
  estimatePoseFrame,
  fetchBackendHealth,
  HealthResponse,
  isBackendAvailable,
  MediaPipeFaceDetectResponse,
  segmentFrame,
  setBackendAvailable,
  UltralyticsClassifyResponse,
  UltralyticsPoseResponse,
  UltralyticsSegmentResponse,
} from "./api/client";
import {
  browserClassifyFrame,
  browserDetectFaces,
  browserEstimatePose,
  browserSegmentFrame,
  getBrowserStandaloneHealth,
} from "./vision/browserVisionEngine";
import { CameraView } from "./components/CameraView";
import { MiraCore3D } from "./components/mira/MiraCore3D";
import { MiraDial } from "./components/mira/MiraDial";
import { HudState, MiraField } from "./components/mira/MiraField";
import { ARjsLab } from "./components/mira/ARjsLab";
import { MediaPipeLab, SelfieBgMode } from "./components/mira/MediaPipeLab";
import { MiraOverviewPanel } from "./components/mira/MiraOverviewPanel";
import { MiraRing } from "./components/mira/MiraRing";
import { MiraStatusBar } from "./components/mira/MiraStatusBar";
import { UltralyticsLab, YoloLiveMode, YoloTask } from "./components/mira/UltralyticsLab";
import { DashboardMode, ModeTabs } from "./components/ModeTabs";
import { SettingsModal } from "./components/SettingsModal";
import { TelemetryPanel } from "./components/TelemetryPanel";
import { useARFilters } from "./hooks/useARFilters";
import { useCamera } from "./hooks/useCamera";
import { useJarvisAssistant } from "./hooks/useJarvisAssistant";
import { useVisionPipeline } from "./hooks/useVisionPipeline";
import { micLevel, startMic, stopMic } from "./mira/micLevel";
import { enterMira, tickMiraVoice } from "./mira/miraStage";
import { clearVoiceEnergy, setVoiceEnergy } from "./mira/voiceEnergy";
import { AVAILABLE_3D_MODELS, FILTER_CYCLE } from "./vision/filterCatalog";
import {
  CanonicalGesture,
  DEFAULT_GESTURE_MAPPINGS,
  GESTURE_CONFIDENCE_THRESHOLD_DEFAULT,
  isSafeGestureAction,
  SafeGestureActionId,
  sanitizeGestureMappings,
} from "./vision/gestureRules";
import { speechService } from "./vision/speechService";
import { visionManager } from "./vision/mediaPipeLoader";
import {
  AIR_BRUSH_PALETTE,
  AirDrawEngine,
  captureCompositeScreenshot,
} from "./vision/airDrawEngine";
import {
  ARWaypoint,
  drawLocationARCompass,
  GeoCoords,
} from "./vision/arjsEngine";
import {
  ClientMotionGestureTracker,
  drawNeonMotionSkeleton,
} from "./vision/motionsenseDrawer";
import { drawPoseOverlay, drawSegmentationOverlay } from "./vision/ultralyticsDrawer";
import { OverlayOwner, OverlayOwnershipController } from "./vision/overlayOwnership";
import {
  ElementId,
  MysticControlPanel,
  MysticEngine,
  MysticSnapshot,
  SPELL_REGISTRY,
  SpellId,
} from "./features/mystic-vfx";
import {
  AirScribblesEngine,
  AirScribblesSnapshot,
  AirStringsEngine,
  AirStringsSnapshot,
  CatsCradleEngine,
  CatsCradleSnapshot,
  CreativeStudioPanel,
  StudioExperienceId,
  XRayMirrorEngine,
  XRayMirrorSnapshot,
} from "./features/creative-studio";
import "./styles/app.css";
import "./components/mira/mira-hud.css";

const DASHBOARD_MODE_ORDER: DashboardMode[] = [
  "filters",
  "body",
  "objects",
  "gestures",
  "preview",
];

const INITIAL_MYSTIC_SNAPSHOT: MysticSnapshot = {
  enabled: false,
  activeSpell: "none",
  element: "arcane",
  quality: "medium",
  intensity: 0.9,
  gesture: "none",
  gesturePhase: "IDLE",
  gestureConfidence: 0,
  handedness: "unknown",
  chargeLevel: 0,
  portalScale: 1,
  rotationRad: 0,
  particleCount: 0,
  fps: 0,
  shakeAmount: 0,
  webgpuSupported: false,
};

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [checking, setChecking] = useState<boolean>(false);

  const [currentMode, setCurrentMode] = useState<DashboardMode>("filters");
  const [devMode, setDevMode] = useState<boolean>(false);
  const devModeRef = useRef<boolean>(false);
  const [mirrorCamera, setMirrorCamera] = useState<boolean>(true);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [visionDrawerOpen, setVisionDrawerOpen] = useState<boolean>(false);
  const [dialOpen, setDialOpen] = useState<boolean>(false);
  const [showTelemetryInDrawer, setShowTelemetryInDrawer] = useState<boolean>(false);
  const [showYoloLabInDrawer, setShowYoloLabInDrawer] = useState<boolean>(false);
  const [showMediaPipeLabInDrawer, setShowMediaPipeLabInDrawer] = useState<boolean>(false);
  const [showArjsLabInDrawer, setShowArjsLabInDrawer] = useState<boolean>(false);
  const [showMysticLabInDrawer, setShowMysticLabInDrawer] = useState<boolean>(false);
  const [visionError, setVisionError] = useState<string | null>(null);

  // Unified Mystic VFX Engine (isolated overlay canvas, reuses existing camera + MediaPipe)
  const mysticEngineRef = useRef<MysticEngine | null>(null);
  const mysticCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const preMysticModeRef = useRef<DashboardMode>("filters");
  const mirrorCameraRef = useRef<boolean>(mirrorCamera);
  const [mysticSnapshot, setMysticSnapshot] = useState<MysticSnapshot>(INITIAL_MYSTIC_SNAPSHOT);

  // Separate Interactive Creative Studio Modes (Air Strings, Air Scribbles, Cat's Cradle, X-Ray Mirror)
  const studioHostRef = useRef<HTMLDivElement | null>(null);
  const [activeExperience, setActiveExperience] = useState<StudioExperienceId>("none");
  const airStringsRef = useRef<AirStringsEngine | null>(null);
  const airScribblesRef = useRef<AirScribblesEngine | null>(null);
  const catsCradleRef = useRef<CatsCradleEngine | null>(null);
  const xrayMirrorRef = useRef<XRayMirrorEngine | null>(null);
  const [airStringsSnap, setAirStringsSnap] = useState<AirStringsSnapshot | null>(null);
  const [airScribblesSnap, setAirScribblesSnap] = useState<AirScribblesSnapshot | null>(null);
  const [catsCradleSnap, setCatsCradleSnap] = useState<CatsCradleSnapshot | null>(null);
  const [xrayMirrorSnap, setXrayMirrorSnap] = useState<XRayMirrorSnapshot | null>(null);

  // Keep mirror setting synced across Mystic & Studio engines
  useEffect(() => {
    mirrorCameraRef.current = mirrorCamera;
    mysticEngineRef.current?.setMirrored(mirrorCamera);
    airStringsRef.current?.setMirrored(mirrorCamera);
    airScribblesRef.current?.setMirrored(mirrorCamera);
    catsCradleRef.current?.setMirrored(mirrorCamera);
    xrayMirrorRef.current?.setMirrored(mirrorCamera);
  }, [mirrorCamera]);

  // AR.js Location-Based AR compass HUD state
  const [locationArEnabled, setLocationArEnabled] = useState<boolean>(false);
  const [locationArStatus, setLocationArStatus] = useState<string | null>(null);
  const locationCoordsRef = useRef<GeoCoords | null>(null);
  const locationHeadingRef = useRef<number>(0);
  const locationAnchorRef = useRef<ARWaypoint | null>(null);

  // Integrated Ultralytics YOLO26 live overlay & shared result state
  const yoloOverlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayOwnershipRef = useRef<OverlayOwnershipController | null>(null);
  const yoloInFlightRef = useRef<boolean>(false);
  const [yoloLiveMode, setYoloLiveMode] = useState<YoloLiveMode>("off");
  const [yoloRunningTask, setYoloRunningTask] = useState<YoloTask | null>(null);
  const [yoloError, setYoloError] = useState<string | null>(null);
  const [yoloSegResult, setYoloSegResult] = useState<UltralyticsSegmentResponse | null>(null);
  const [yoloPoseResult, setYoloPoseResult] = useState<UltralyticsPoseResponse | null>(null);
  const [yoloClsResult, setYoloClsResult] = useState<UltralyticsClassifyResponse | null>(null);
  const [yoloActiveResultTask, setYoloActiveResultTask] = useState<YoloTask | null>(null);

  // Voice-controllable MediaPipe Selfie Segmentation & BlazeFace state (runs even with drawer closed)
  const mpMaskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mpBgMode, setMpBgMode] = useState<SelfieBgMode>("off");
  const [mpBgStatus, setMpBgStatus] = useState<string | null>(null);
  const [mpFaceResult, setMpFaceResult] = useState<MediaPipeFaceDetectResponse | null>(null);
  const [mpDetectingFaces, setMpDetectingFaces] = useState<boolean>(false);
  const [mpError, setMpError] = useState<string | null>(null);

  // MotionSense neon full-body + 21-point hand skeleton mode (voice & drawer synced)
  const [motionSenseEnabled, setMotionSenseEnabled] = useState<boolean>(false);
  const [motionGestureLabel, setMotionGestureLabel] = useState<string | null>(null);
  const motionTrackerRef = useRef<ClientMotionGestureTracker | null>(null);

  // AI Vision Control Center: Finger Air Drawing, Screenshots, and Video Recording
  const airDrawEngineRef = useRef<AirDrawEngine | null>(null);
  const [airDrawEnabled, setAirDrawEnabled] = useState<boolean>(false);
  const [brushColorIdx, setBrushColorIdx] = useState<number>(0);
  const brushColorIdxRef = useRef<number>(0);
  const [shutterFlash, setShutterFlash] = useState<boolean>(false);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);

  const [gestureControlEnabled, setGestureControlEnabled] = useState<boolean>(false);
  const [gestureMinConfidence, setGestureMinConfidence] = useState<number>(
    GESTURE_CONFIDENCE_THRESHOLD_DEFAULT
  );
  const [gestureMappings, setGestureMappings] = useState<
    Record<CanonicalGesture, SafeGestureActionId>
  >(() => sanitizeGestureMappings(DEFAULT_GESTURE_MAPPINGS));

  // MIRA-HUD voice-first state
  const [voiceArmed, setVoiceArmed] = useState<boolean>(false);
  const [isListening, setIsListening] = useState<boolean>(false);
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [previewHudState, setPreviewHudState] = useState<HudState | null>(null);
  const [liveSubtitle, setLiveSubtitle] = useState<string | null>(null);
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null);

  const voiceArmedRef = useRef<boolean>(false);
  const isSpeakingRef = useRef<boolean>(false);
  const isProcessingRef = useRef<boolean>(false);
  const dispatchingRef = useRef<boolean>(false);
  const reListenTimerRef = useRef<number | null>(null);
  const startListenRef = useRef<() => void>(() => {});
  const hudStateRef = useRef<HudState>("idle");

  useEffect(() => {
    enterMira();
  }, []);

  useEffect(() => {
    devModeRef.current = devMode;
  }, [devMode]);

  useEffect(() => {
    voiceArmedRef.current = voiceArmed;
  }, [voiceArmed]);

  const checkBackend = useCallback(async () => {
    setChecking(true);
    setBackendError(null);
    try {
      const data = await fetchBackendHealth();
      setBackendAvailable(true);
      setHealth(data);
    } catch {
      setBackendAvailable(false);
      setHealth(getBrowserStandaloneHealth());
      setBackendError(null);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    void checkBackend();
  }, [checkBackend]);

  const {
    videoRef,
    isStreaming,
    isPaused,
    error: cameraError,
    resolution,
    fps,
    facingMode,
    tickFps,
    startCamera,
    switchCamera,
    stopCamera,
    togglePausePreview,
  } = useCamera(30);

  const arFilters = useARFilters(setVisionError);

  const handleSafeGestureAction = useCallback(
    (actionId: SafeGestureActionId): boolean => {
      if (!isSafeGestureAction(actionId) || actionId === "none") {
        return false;
      }
      switch (actionId) {
        case "next_tab":
          setCurrentMode((prev) => {
            const idx = DASHBOARD_MODE_ORDER.indexOf(prev);
            return DASHBOARD_MODE_ORDER[(idx + 1) % DASHBOARD_MODE_ORDER.length];
          });
          return true;
        case "prev_tab":
          setCurrentMode((prev) => {
            const idx = DASHBOARD_MODE_ORDER.indexOf(prev);
            return DASHBOARD_MODE_ORDER[
              (idx - 1 + DASHBOARD_MODE_ORDER.length) % DASHBOARD_MODE_ORDER.length
            ];
          });
          return true;
        case "toggle_settings_panel":
          setIsSettingsOpen((prev) => !prev);
          return true;
        case "toggle_dev_panel":
          setDevMode((prev) => !prev);
          return true;
        case "scroll_down":
          window.scrollBy({ top: 320, behavior: "smooth" });
          return true;
        case "scroll_up":
          window.scrollBy({ top: -320, behavior: "smooth" });
          return true;
        case "pause_resume_preview":
          if (!isStreaming) return false;
          togglePausePreview();
          return true;
        case "next_filter":
          arFilters.setActiveFilter((prev) => {
            const idx = FILTER_CYCLE.indexOf(prev);
            return FILTER_CYCLE[(idx + 1) % FILTER_CYCLE.length];
          });
          return true;
        case "clear_overlays":
          arFilters.clearOverlays();
          return true;
        case "toggle_object_mode":
          setCurrentMode((prev) => (prev === "objects" ? "gestures" : "objects"));
          return true;
        default:
          return false;
      }
    },
    [arFilters, isStreaming, togglePausePreview]
  );

  const handleChangeGestureMapping = useCallback(
    (gesture: CanonicalGesture, actionId: SafeGestureActionId) => {
      const safeAction = isSafeGestureAction(actionId) ? actionId : "none";
      setGestureMappings((prev) =>
        sanitizeGestureMappings({
          ...prev,
          [gesture]: safeAction,
        })
      );
    },
    []
  );

  const handleResetGestureMappings = useCallback(() => {
    setGestureMappings(sanitizeGestureMappings(DEFAULT_GESTURE_MAPPINGS));
    setGestureMinConfidence(GESTURE_CONFIDENCE_THRESHOLD_DEFAULT);
  }, []);

  const vision = useVisionPipeline({
    videoRef,
    isStreaming,
    isPreviewPaused: isPaused,
    tickFps,
    currentMode,
    mirrorCamera,
    devModeRef,
    activeFilterRef: arFilters.activeFilterRef,
    setActiveFilter: arFilters.setActiveFilter,
    clearOverlays: arFilters.clearOverlays,
    glasses3DManagerRef: arFilters.glasses3DManagerRef,
    body3DManagerRef: arFilters.body3DManagerRef,
    filterImagesRef: arFilters.filterImagesRef,
    onVisionError: setVisionError,
    ocrIntervalMs: health?.ocr_continuous_interval_ms,
    gestureControlEnabled,
    gestureMappings,
    gestureMinConfidence,
    onGestureAction: handleSafeGestureAction,
  });

  const clearOverlayCanvasOnly = useCallback(() => {
    const canvas = yoloOverlayCanvasRef.current;
    if (canvas) {
      canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const releaseSpecificOverlayOwner = useCallback((prev: Exclude<OverlayOwner, "none">) => {
    switch (prev) {
      case "location_ar":
        setLocationArEnabled(false);
        break;
      case "motionsense":
        setMotionSenseEnabled(false);
        break;
      case "air_draw":
        airDrawEngineRef.current?.endStroke();
        setAirDrawEnabled(false);
        break;
      case "mediapipe_bg":
        setMpBgMode("off");
        break;
      case "mediapipe_faces":
        setMpFaceResult(null);
        break;
      case "yolo_segment":
      case "yolo_pose":
        setYoloLiveMode("off");
        setYoloActiveResultTask(null);
        break;
    }
  }, []);

  const claimOverlayOwner = useCallback(
    (owner: Exclude<OverlayOwner, "none">): number => {
      setActiveExperience("none");
      mysticEngineRef.current?.setEnabled(false);
      if (!overlayOwnershipRef.current) {
        overlayOwnershipRef.current = new OverlayOwnershipController();
      }
      return overlayOwnershipRef.current.acquire(
        owner,
        releaseSpecificOverlayOwner,
        clearOverlayCanvasOnly
      ).token;
    },
    [clearOverlayCanvasOnly, releaseSpecificOverlayOwner]
  );

  const releaseOverlayOwner = useCallback(
    (owner: Exclude<OverlayOwner, "none">, token?: number) => {
      overlayOwnershipRef.current?.release(owner, token, clearOverlayCanvasOnly);
    },
    [clearOverlayCanvasOnly]
  );

  const releaseAllOverlayOwners = useCallback(() => {
    if (!overlayOwnershipRef.current) {
      clearOverlayCanvasOnly();
      return;
    }
    overlayOwnershipRef.current.clearAll(releaseSpecificOverlayOwner, clearOverlayCanvasOnly);
  }, [clearOverlayCanvasOnly, releaseSpecificOverlayOwner]);

  const clearYoloOverlay = useCallback(() => {
    setYoloLiveMode("off");
    setYoloActiveResultTask(null);
    setYoloError(null);
    releaseOverlayOwner("yolo_segment");
    releaseOverlayOwner("yolo_pose");
    clearOverlayCanvasOnly();
  }, [clearOverlayCanvasOnly, releaseOverlayOwner]);

  const syncYoloOverlaySize = useCallback((): {
    canvas: HTMLCanvasElement;
    ctx: CanvasRenderingContext2D;
    w: number;
    h: number;
  } | null => {
    const canvas = yoloOverlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return null;
    const w = video.videoWidth || canvas.clientWidth || 1280;
    const h = video.videoHeight || canvas.clientHeight || 720;
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.clearRect(0, 0, w, h);
    return { canvas, ctx, w, h };
  }, [videoRef]);

  const runUltralyticsTask = useCallback(
    async (task: YoloTask, enableLive: boolean = false, quiet: boolean = false): Promise<string> => {
      if (yoloInFlightRef.current && quiet) return "";
      const video = videoRef.current;
      // Wait briefly if compound command just called open_camera
      if (video && video.srcObject && video.readyState < 2 && !quiet) {
        const deadline = Date.now() + 1800;
        while (video.readyState < 2 && Date.now() < deadline) {
          await new Promise((r) => window.setTimeout(r, 80));
        }
      }
      if (!video || video.readyState < 2) {
        const msg = "Please open the camera first so YOLO26 can analyze the live feed.";
        if (!quiet) setYoloError(msg);
        return msg;
      }

      const b64 = vision.captureVideoFrameBase64(video, 640, 0.85);
      if (!b64) {
        const msg = "Could not capture a frame from the camera.";
        if (!quiet) setYoloError(msg);
        return msg;
      }

      yoloInFlightRef.current = true;
      if (!quiet) {
        setYoloRunningTask(task);
        setYoloError(null);
      }

      let claimToken = 0;
      if (task === "segment" || task === "pose") {
        claimToken = claimOverlayOwner(task === "segment" ? "yolo_segment" : "yolo_pose");
      }
      try {
        if (task === "segment") {
          const res = isBackendAvailable()
            ? await segmentFrame(b64, 0.3)
            : await browserSegmentFrame(b64);
          if (!overlayOwnershipRef.current?.isOwner("yolo_segment", claimToken)) return "";
          setYoloSegResult(res);
          setYoloActiveResultTask("segment");
          const target = syncYoloOverlaySize();
          if (target) {
            drawSegmentationOverlay(target.ctx, target.w, target.h, res.instances, mirrorCamera);
          }
          if (enableLive) setYoloLiveMode("segment");
          if (res.count === 0) return "No objects were segmented in this frame.";
          const top = res.instances
            .slice(0, 3)
            .map((i) => `${i.label} (${Math.round(i.confidence * 100)}%)`)
            .join(", ");
          return enableLive
            ? `Live segmentation active. Currently showing ${top}.`
            : `Segmented ${res.count} object${res.count === 1 ? "" : "s"}: ${top}.`;
        }

        if (task === "pose") {
          const res = isBackendAvailable()
            ? await estimatePoseFrame(b64, 0.3)
            : await browserEstimatePose(b64);
          if (!overlayOwnershipRef.current?.isOwner("yolo_pose", claimToken)) return "";
          setYoloPoseResult(res);
          setYoloActiveResultTask("pose");
          const target = syncYoloOverlaySize();
          if (target) {
            drawPoseOverlay(target.ctx, target.w, target.h, res.poses);
          }
          if (enableLive) setYoloLiveMode("pose");
          if (res.count === 0) return "I did not detect a body pose in this frame.";
          const vis = res.poses[0].keypoints.filter((k) => (k.confidence ?? 0) >= 0.35).length;
          return enableLive
            ? `Live pose overlay active with ${vis} of 17 keypoints visible.`
            : `Detected ${res.count} person${res.count === 1 ? "" : "s"} with ${vis} of 17 keypoints visible.`;
        }

        const res = isBackendAvailable()
          ? await classifyFrame(b64, 5)
          : await browserClassifyFrame(b64, 5);
        setYoloClsResult(res);
        setYoloActiveResultTask("classify");
        const top = res.predictions[0];
        if (!top) return "Could not classify this frame.";
        return `Top classification is ${top.label.replace(/_/g, " ")} at ${Math.round(top.confidence * 100)}% confidence.`;
      } catch (err) {
        const msg = err instanceof Error ? err.message : `YOLO26 ${task} failed.`;
        if (!quiet) setYoloError(msg);
        return `YOLO26 ${task} failed: ${msg}`;
      } finally {
        yoloInFlightRef.current = false;
        if (!quiet) setYoloRunningTask(null);
      }
    },
    [claimOverlayOwner, mirrorCamera, syncYoloOverlaySize, videoRef, vision]
  );

  // Throttled real-time overlay loop when Live Masks or Live Pose is active
  useEffect(() => {
    if (!isStreaming || isPaused || yoloLiveMode === "off") return;
    setMpBgMode("off");
    void runUltralyticsTask(yoloLiveMode, false, true);
    const id = window.setInterval(() => {
      void runUltralyticsTask(yoloLiveMode, false, true);
    }, 450);
    return () => window.clearInterval(id);
  }, [isPaused, isStreaming, runUltralyticsTask, yoloLiveMode]);

  // Real-time MediaPipe Selfie Segmentation background effect (works even when drawer is closed!)
  useEffect(() => {
    if (mpBgMode === "off" || !isStreaming || isPaused) {
      setMpBgStatus(null);
      if (mpBgMode === "off" && yoloLiveMode === "off") {
        const c = yoloOverlayCanvasRef.current;
        c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
      }
      return;
    }

    let cancelled = false;
    let raf = 0;
    let lastVideoTime = -1;

    const start = async () => {
      setMpBgStatus("Loading…");
      const segmenter = await visionManager.getImageSegmenter();
      if (cancelled) return;
      if (!segmenter) {
        setMpError("Could not load MediaPipe ImageSegmenter.");
        setMpBgMode("off");
        return;
      }
      setMpError(null);
      setMpBgStatus(mpBgMode === "blur" ? "Blur ON" : "Violet ON");
      if (!mpMaskCanvasRef.current) {
        mpMaskCanvasRef.current = document.createElement("canvas");
      }

      const mpToken = claimOverlayOwner("mediapipe_bg");
      const render = () => {
        if (cancelled || !overlayOwnershipRef.current?.isOwner("mediapipe_bg", mpToken)) return;
        raf = requestAnimationFrame(render);
        const video = videoRef.current;
        const overlay = yoloOverlayCanvasRef.current;
        const maskCanvas = mpMaskCanvasRef.current;
        if (!video || !overlay || !maskCanvas || video.readyState < 2) return;
        if (video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;

        const w = video.videoWidth || 640;
        const h = video.videoHeight || 360;
        if (overlay.width !== w) overlay.width = w;
        if (overlay.height !== h) overlay.height = h;
        const ctx = overlay.getContext("2d");
        if (!ctx) return;

        try {
          const result = segmenter.segmentForVideo(video, performance.now());
          const catMask = result.categoryMask;
          if (!catMask) return;
          const mw = catMask.width;
          const mh = catMask.height;
          if (maskCanvas.width !== mw) maskCanvas.width = mw;
          if (maskCanvas.height !== mh) maskCanvas.height = mh;
          const mctx = maskCanvas.getContext("2d");
          if (!mctx) return;
          const maskData = catMask.getAsUint8Array();
          const imgData = mctx.createImageData(mw, mh);
          const d = imgData.data;
          for (let i = 0; i < maskData.length; i++) {
            const isBg = maskData[i] !== 0;
            const p = i * 4;
            if (isBg) {
              if (mpBgMode === "violet") {
                d[p] = 18;
                d[p + 1] = 8;
                d[p + 2] = 42;
                d[p + 3] = 232;
              } else {
                d[p + 3] = 255;
              }
            } else {
              d[p + 3] = 0;
            }
          }
          mctx.putImageData(imgData, 0, 0);
          catMask.close();

          ctx.clearRect(0, 0, w, h);
          if (mpBgMode === "violet") {
            ctx.drawImage(maskCanvas, 0, 0, w, h);
          } else {
            ctx.save();
            ctx.filter = "blur(14px) brightness(0.75)";
            ctx.drawImage(video, 0, 0, w, h);
            ctx.restore();
            ctx.globalCompositeOperation = "destination-in";
            ctx.drawImage(maskCanvas, 0, 0, w, h);
            ctx.globalCompositeOperation = "source-over";
          }
        } catch {
          // Keep live loop resilient on transient timestamp gaps
        }
      };

      raf = requestAnimationFrame(render);
    };

    void start();
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
    };
  }, [isPaused, isStreaming, mpBgMode, videoRef, yoloLiveMode]);

  const handleSetBgMode = useCallback((mode: SelfieBgMode) => {
    if (mode !== "off") {
      mysticEngineRef.current?.setEnabled(false);
      claimOverlayOwner("mediapipe_bg");
    } else {
      releaseOverlayOwner("mediapipe_bg");
    }
    setMpFaceResult(null);
    setMpBgMode(mode);
  }, [claimOverlayOwner, releaseOverlayOwner]);

  const handleDetectFaces = useCallback(async (): Promise<string> => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) {
      const msg = "Open the camera first so BlazeFace can detect faces.";
      setMpError(msg);
      return msg;
    }
    const b64 = vision.captureVideoFrameBase64(video, 640, 0.85);
    if (!b64) {
      const msg = "Could not capture a frame from the camera.";
      setMpError(msg);
      return msg;
    }
    mysticEngineRef.current?.setEnabled(false);
    const faceToken = claimOverlayOwner("mediapipe_faces");
    setMpDetectingFaces(true);
    setMpError(null);
    try {
      const res = isBackendAvailable()
        ? await detectFacesMediaPipe(b64, 0.45)
        : await browserDetectFaces(b64, 0.45);
      if (!overlayOwnershipRef.current?.isOwner("mediapipe_faces", faceToken)) return "";
      setMpFaceResult(res);
      const target = syncYoloOverlaySize();
      if (target) {
        res.faces.forEach((f, idx) => {
          const x = f.box.x1 * target.w;
          const y = f.box.y1 * target.h;
          const bw = (f.box.x2 - f.box.x1) * target.w;
          const bh = (f.box.y2 - f.box.y1) * target.h;
          target.ctx.strokeStyle = "#38bdf8";
          target.ctx.lineWidth = 2.5;
          target.ctx.strokeRect(x, y, bw, bh);
          for (const kp of f.keypoints) {
            target.ctx.beginPath();
            target.ctx.arc(kp.x * target.w, kp.y * target.h, 3.5, 0, Math.PI * 2);
            target.ctx.fillStyle = "#f5a623";
            target.ctx.fill();
          }
          const tag = `Face #${idx + 1} ${(f.confidence * 100).toFixed(0)}%`;
          target.ctx.save();
          target.ctx.font = "600 13px 'Share Tech Mono', ui-monospace, monospace";
          const tw = target.ctx.measureText(tag).width + 12;
          const ty = Math.max(0, y - 24);
          if (mirrorCamera) {
            target.ctx.translate(x + tw / 2, ty + 11);
            target.ctx.scale(-1, 1);
            target.ctx.fillStyle = "rgba(8,4,18,0.84)";
            target.ctx.fillRect(-tw / 2, -11, tw, 22);
            target.ctx.fillStyle = "#bae6fd";
            target.ctx.fillText(tag, -tw / 2 + 6, 4);
          } else {
            target.ctx.fillStyle = "rgba(8,4,18,0.84)";
            target.ctx.fillRect(x, ty, tw, 22);
            target.ctx.fillStyle = "#bae6fd";
            target.ctx.fillText(tag, x + 6, ty + 15);
          }
          target.ctx.restore();
        });
      }
      return res.count === 0
        ? "No faces detected in the frame."
        : `BlazeFace detected ${res.count} face${res.count === 1 ? "" : "s"}.`;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Face detection failed.";
      setMpError(msg);
      return msg;
    } finally {
      setMpDetectingFaces(false);
    }
  }, [mirrorCamera, syncYoloOverlaySize, videoRef, vision]);

  const clearMediaPipeOverlay = useCallback(() => {
    setMpBgMode("off");
    setMpFaceResult(null);
    setMpError(null);
    const c = yoloOverlayCanvasRef.current;
    c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
  }, []);

  // Real-time MotionSense neon skeleton + wave/raised-hand loop (runs with zero drawer open!)
  useEffect(() => {
    if (!motionSenseEnabled || !isStreaming || isPaused) {
      setMotionGestureLabel(null);
      motionTrackerRef.current?.reset();
      return;
    }

    let cancelled = false;
    let raf = 0;
    let lastVideoTime = -1;
    let lastPoseTs = 0;

    const start = async () => {
      const [poseLandmarker, gestureRecognizer] = await Promise.all([
        visionManager.getPoseLandmarker(),
        visionManager.getGestureRecognizer(),
      ]);
      if (cancelled) return;
      if (!poseLandmarker && !gestureRecognizer) {
        setVisionError("Could not load MediaPipe Pose/Hands for MotionSense.");
        setMotionSenseEnabled(false);
        return;
      }

      // Reusable 480x270 inference buffer for fast WASM + low RAM on 7.5 GB / Intel iGPU
      const inferCanvas = document.createElement("canvas");
      inferCanvas.width = 480;
      inferCanvas.height = 270;
      const inferCtx = inferCanvas.getContext("2d", { willReadFrequently: false });

      const msToken = claimOverlayOwner("motionsense");
      const render = () => {
        if (cancelled || !overlayOwnershipRef.current?.isOwner("motionsense", msToken)) return;
        raf = requestAnimationFrame(render);
        const video = videoRef.current;
        const overlay = yoloOverlayCanvasRef.current;
        if (!video || !overlay || video.readyState < 2) return;
        if (video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;

        const w = 960;
        const h = 540;
        if (overlay.width !== w) overlay.width = w;
        if (overlay.height !== h) overlay.height = h;
        const ctx = overlay.getContext("2d");
        if (!ctx) return;

        let input: HTMLVideoElement | HTMLCanvasElement = video;
        if (inferCtx) {
          inferCtx.drawImage(video, 0, 0, inferCanvas.width, inferCanvas.height);
          input = inferCanvas;
        }

        const now = Math.floor(performance.now());
        let posePts = null;
        let handLists: Array<Array<{ x: number; y: number; z?: number }>> = [];

        if (poseLandmarker) {
          try {
            const pTs = Math.max(lastPoseTs + 1, now);
            lastPoseTs = pTs;
            const pRes = poseLandmarker.detectForVideo(input, pTs);
            posePts = pRes.landmarks?.[0] ?? null;
          } catch {
            // Isolate pose errors so hands still render cleanly
          }
        }
        if (gestureRecognizer) {
          try {
            const hTs = visionManager.nextGestureTimestamp(now);
            const hRes = gestureRecognizer.recognizeForVideo(input, hTs);
            handLists = hRes.landmarks ?? [];
          } catch {
            // Isolate hand errors so pose still renders cleanly
          }
        }

        ctx.clearRect(0, 0, w, h);
        drawNeonMotionSkeleton(ctx, w, h, posePts, handLists);
        const gesture = motionTrackerRef.current?.detect(posePts) ?? null;
        setMotionGestureLabel((prev) => (prev === gesture ? prev : gesture));
      };

      raf = requestAnimationFrame(render);
    };

    void start();
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      const c = yoloOverlayCanvasRef.current;
      c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    };
  }, [isPaused, isStreaming, motionSenseEnabled, videoRef]);

  useEffect(() => {
    brushColorIdxRef.current = brushColorIdx;
  }, [brushColorIdx]);

  // Real-time Finger Air Drawing loop (index finger up = draw, open palm = pause, thumbs up = next color)
  useEffect(() => {
    if (!airDrawEnabled || !isStreaming || isPaused) {
      airDrawEngineRef.current?.endStroke();
      return;
    }
    let cancelled = false;
    let raf = 0;
    let lastVideoTime = -1;

    const start = async () => {
      const recognizer = await visionManager.getGestureRecognizer();
      if (cancelled) return;
      if (!recognizer) {
        setVisionError("Could not load MediaPipe GestureRecognizer for air drawing.");
        setAirDrawEnabled(false);
        return;
      }

      // Reusable 480x270 inference buffer: 16x fewer pixels than 1080p for fast WASM + low RAM
      const inferCanvas = document.createElement("canvas");
      inferCanvas.width = 480;
      inferCanvas.height = 270;
      const inferCtx = inferCanvas.getContext("2d", { willReadFrequently: false });

      const adToken = claimOverlayOwner("air_draw");
      const render = () => {
        if (cancelled || !overlayOwnershipRef.current?.isOwner("air_draw", adToken)) return;
        raf = requestAnimationFrame(render);
        const video = videoRef.current;
        const overlay = yoloOverlayCanvasRef.current;
        if (!video || !overlay || video.readyState < 2) return;
        if (video.currentTime === lastVideoTime) return;
        lastVideoTime = video.currentTime;

        // Render Air Draw overlay at 960x540 (CSS-scaled over 1080p) to keep Intel iGPU buttery smooth
        const w = 960;
        const h = 540;
        if (overlay.width !== w) overlay.width = w;
        if (overlay.height !== h) overlay.height = h;
        const ctx = overlay.getContext("2d");
        if (!ctx) return;

        let hand = null;
        try {
          let input: HTMLVideoElement | HTMLCanvasElement = video;
          if (inferCtx) {
            inferCtx.drawImage(video, 0, 0, inferCanvas.width, inferCanvas.height);
            input = inferCanvas;
          }
          const res = recognizer.recognizeForVideo(input, visionManager.nextGestureTimestamp());
          hand = res.landmarks?.[0] ?? null;
        } catch {
          return;
        }

        const color = AIR_BRUSH_PALETTE[brushColorIdxRef.current]?.hex ?? "#00ffff";
        const step = airDrawEngineRef.current?.stepHand(hand, color);
        if (step?.colorGesture) {
          setBrushColorIdx((prev) => (prev + 1) % AIR_BRUSH_PALETTE.length);
        }
        const tip = hand && hand.length > 8 ? hand[8] : null;
        airDrawEngineRef.current?.render(ctx, w, h, tip, color);
      };

      raf = requestAnimationFrame(render);
    };

    void start();
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      airDrawEngineRef.current?.endStroke();
    };
  }, [airDrawEnabled, isPaused, isStreaming, videoRef]);

  const handleSetAirDrawing = useCallback((enabled: boolean) => {
    if (enabled) {
      setActiveExperience("none");
      mysticEngineRef.current?.setEnabled(false);
      claimOverlayOwner("air_draw");
    } else {
      airDrawEngineRef.current?.endStroke();
      releaseOverlayOwner("air_draw");
    }
    setAirDrawEnabled(enabled);
  }, [claimOverlayOwner, releaseOverlayOwner]);

  const handleClearDrawing = useCallback(() => {
    airDrawEngineRef.current?.clear();
    const c = yoloOverlayCanvasRef.current;
    if (c) c.getContext("2d")?.clearRect(0, 0, c.width, c.height);
  }, []);

  const handleUndoDrawing = useCallback(() => {
    airDrawEngineRef.current?.undo();
    const c = yoloOverlayCanvasRef.current;
    if (c) {
      const ctx = c.getContext("2d");
      if (ctx) {
        const color = AIR_BRUSH_PALETTE[brushColorIdxRef.current]?.hex ?? "#00ffff";
        airDrawEngineRef.current?.render(ctx, c.width, c.height, null, color);
      }
    }
  }, []);

  const handleNextBrushColor = useCallback((): string => {
    const nextIdx = (brushColorIdxRef.current + 1) % AIR_BRUSH_PALETTE.length;
    setBrushColorIdx(nextIdx);
    const chosen = AIR_BRUSH_PALETTE[nextIdx];
    return `Switched brush color to ${chosen.name}.`;
  }, []);

  const handleTakeScreenshot = useCallback((): string => {
    const video = videoRef.current;
    if (!video || !isStreaming || video.readyState < 2) {
      return "Open the camera first to capture a screenshot.";
    }
    setShutterFlash(true);
    window.setTimeout(() => setShutterFlash(false), 350);
    const studioCanvases = studioHostRef.current
      ? Array.from(studioHostRef.current.querySelectorAll("canvas"))
      : [];
    const filename = captureCompositeScreenshot(
      video,
      [
        vision.canvasRef.current,
        arFilters.bodyCanvasRef.current,
        arFilters.threeCanvasRef.current,
        yoloOverlayCanvasRef.current,
        mysticSnapshot.enabled ? mysticCanvasRef.current : null,
        ...studioCanvases,
      ],
      mirrorCamera
    );
    return filename ? "Screenshot saved to your downloads." : "Could not capture screenshot.";
  }, [
    arFilters.bodyCanvasRef,
    arFilters.threeCanvasRef,
    isStreaming,
    mirrorCamera,
    mysticSnapshot.enabled,
    videoRef,
    vision.canvasRef,
  ]);

  const handleSetRecording = useCallback(
    (enabled: boolean): string => {
      if (enabled) {
        if (isRecording) return "Recording is already active.";
        const stream = videoRef.current?.srcObject as MediaStream | null;
        if (!stream || typeof MediaRecorder === "undefined") {
          return "Open the camera first to start recording.";
        }
        try {
          const recorder = new MediaRecorder(stream, {
            mimeType: MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
              ? "video/webm;codecs=vp9"
              : "video/webm",
          });
          recordedChunksRef.current = [];
          recorder.ondataavailable = (ev) => {
            if (ev.data && ev.data.size > 0) recordedChunksRef.current.push(ev.data);
          };
          recorder.onstop = () => {
            const blob = new Blob(recordedChunksRef.current, { type: "video/webm" });
            recordedChunksRef.current = [];
            if (blob.size > 0) {
              const url = URL.createObjectURL(blob);
              const a = document.createElement("a");
              a.href = url;
              a.download = `jarvis-recording-${Date.now()}.webm`;
              a.click();
              window.setTimeout(() => URL.revokeObjectURL(url), 4000);
            }
          };
          mediaRecorderRef.current = recorder;
          recorder.start(250);
          setIsRecording(true);
          return "Recording started. Say stop recording when done.";
        } catch {
          return "Could not start video recording on this browser.";
        }
      } else {
        const rec = mediaRecorderRef.current;
        if (rec && rec.state !== "inactive") {
          rec.stop();
        }
        mediaRecorderRef.current = null;
        setIsRecording(false);
        return "Recording stopped and downloading.";
      }
    },
    [isRecording, videoRef]
  );

  const handleSetMotionSense = useCallback((enabled: boolean) => {
    if (enabled) {
      setActiveExperience("none");
      mysticEngineRef.current?.setEnabled(false);
      claimOverlayOwner("motionsense");
    } else {
      releaseOverlayOwner("motionsense");
    }
    setMotionSenseEnabled(enabled);
  }, [claimOverlayOwner, releaseOverlayOwner]);

  // AR.js Location-Based AR live GPS + compass HUD loop (zero WebGL conflict)
  useEffect(() => {
    if (!locationArEnabled || !isStreaming) {
      setLocationArStatus(null);
      return;
    }

    let watchId: number | null = null;
    if (typeof navigator !== "undefined" && navigator.geolocation) {
      setLocationArStatus("Acquiring GPS…");
      watchId = navigator.geolocation.watchPosition(
        (pos) => {
          locationCoordsRef.current = {
            latitude: pos.coords.latitude,
            longitude: pos.coords.longitude,
          };
          setLocationArStatus("GPS Active");
        },
        () => {
          setLocationArStatus("Compass Ready (GPS denied/unavailable)");
        },
        { enableHighAccuracy: true, maximumAge: 5000 }
      );
    } else {
      setLocationArStatus("Compass Only");
    }

    const onOrient = (ev: DeviceOrientationEvent) => {
      const webkitHeading = (ev as unknown as { webkitCompassHeading?: number }).webkitCompassHeading;
      if (typeof webkitHeading === "number" && !Number.isNaN(webkitHeading)) {
        locationHeadingRef.current = webkitHeading;
      } else if (typeof ev.alpha === "number") {
        locationHeadingRef.current = (360 - ev.alpha) % 360;
      }
    };
    window.addEventListener("deviceorientation", onOrient);

    const locToken = claimOverlayOwner("location_ar");
    const id = window.setInterval(() => {
      if (!overlayOwnershipRef.current?.isOwner("location_ar", locToken)) return;
      const overlay = yoloOverlayCanvasRef.current;
      if (!overlay) return;
      const w = 960;
      const h = 540;
      if (overlay.width !== w) overlay.width = w;
      if (overlay.height !== h) overlay.height = h;
      const ctx = overlay.getContext("2d");
      if (!ctx) return;
      drawLocationARCompass(
        ctx,
        w,
        h,
        locationHeadingRef.current,
        locationCoordsRef.current,
        locationAnchorRef.current
      );
    }, 120);

    return () => {
      window.clearInterval(id);
      window.removeEventListener("deviceorientation", onOrient);
      if (watchId !== null && navigator.geolocation) {
        navigator.geolocation.clearWatch(watchId);
      }
      const c = yoloOverlayCanvasRef.current;
      c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    };
  }, [isStreaming, locationArEnabled]);

  const handleSetLocationAR = useCallback((enabled: boolean) => {
    if (enabled) {
      setActiveExperience("none");
      mysticEngineRef.current?.setEnabled(false);
      claimOverlayOwner("location_ar");
    } else {
      releaseOverlayOwner("location_ar");
    }
    setLocationArEnabled(enabled);
  }, [claimOverlayOwner, releaseOverlayOwner]);

  // Lifecycle-safe initialization & cleanup of mutable vision engines (no render-time construction)
  useEffect(() => {
    overlayOwnershipRef.current = new OverlayOwnershipController();
    const mysticEngine = new MysticEngine();
    mysticEngine.setMirrored(mirrorCameraRef.current);
    mysticEngineRef.current = mysticEngine;
    motionTrackerRef.current = new ClientMotionGestureTracker(15, 0.008);
    airDrawEngineRef.current = new AirDrawEngine();
    const unsub = mysticEngine.subscribe((snap) => setMysticSnapshot(snap));
    return () => {
      unsub();
      mysticEngine.dispose();
      mysticEngineRef.current = null;
      motionTrackerRef.current = null;
      airDrawEngineRef.current = null;
    };
  }, []);

  // Start / stop Mystic VFX isolated loop only when enabled & camera is live
  useEffect(() => {
    const engine = mysticEngineRef.current;
    if (!engine) return;
    if (!mysticSnapshot.enabled || !isStreaming || isPaused) {
      engine.stopLoop();
      return;
    }
    const video = videoRef.current;
    const canvas = mysticCanvasRef.current;
    if (!video || !canvas) return;
    engine.startLoop(video, canvas);
    return () => {
      engine.stopLoop();
    };
  }, [isPaused, isStreaming, mysticSnapshot.enabled, videoRef]);

  // Start / stop active Creative Studio experience (Air Strings, Air Scribbles, Cat's Cradle, X-Ray Mirror)
  useEffect(() => {
    if (activeExperience === "none" || !isStreaming || isPaused) {
      return;
    }
    const host = studioHostRef.current;
    const video = videoRef.current;
    if (!host || !video) return;

    const m = mirrorCameraRef.current;
    if (activeExperience === "air_strings") {
      const eng = new AirStringsEngine(host, video, m, setAirStringsSnap);
      airStringsRef.current = eng;
      eng.start();
      return () => {
        eng.dispose();
        airStringsRef.current = null;
        setAirStringsSnap(null);
      };
    }
    if (activeExperience === "air_scribbles") {
      const eng = new AirScribblesEngine(host, video, m, setAirScribblesSnap);
      airScribblesRef.current = eng;
      eng.start();
      return () => {
        eng.dispose();
        airScribblesRef.current = null;
        setAirScribblesSnap(null);
      };
    }
    if (activeExperience === "cats_cradle") {
      const eng = new CatsCradleEngine(host, video, m, setCatsCradleSnap);
      catsCradleRef.current = eng;
      eng.start();
      return () => {
        eng.dispose();
        catsCradleRef.current = null;
        setCatsCradleSnap(null);
      };
    }
    if (activeExperience === "xray_mirror") {
      const eng = new XRayMirrorEngine(host, video, m, setXrayMirrorSnap);
      xrayMirrorRef.current = eng;
      eng.start();
      return () => {
        eng.dispose();
        xrayMirrorRef.current = null;
        setXrayMirrorSnap(null);
      };
    }
    return;
  }, [activeExperience, isPaused, isStreaming, videoRef]);

  const handleSelectStudioExperience = useCallback(
    (next: StudioExperienceId) => {
      setActiveExperience((prev) => {
        const resolved = prev === next ? "none" : next;
        if (resolved !== "none") {
          releaseAllOverlayOwners();
          mysticEngineRef.current?.setEnabled(false);
          setShowMysticLabInDrawer(false);
          setShowArjsLabInDrawer(false);
          setShowMediaPipeLabInDrawer(false);
          setShowYoloLabInDrawer(false);
          setCurrentMode((m) => {
            if (m !== "preview") preMysticModeRef.current = m;
            return "preview";
          });
        } else {
          setCurrentMode((m) => (m === "preview" ? preMysticModeRef.current : m));
        }
        return resolved;
      });
    },
    [releaseAllOverlayOwners]
  );

  const handleSetStudioExperienceVoice = useCallback(
    (experience: string) => {
      const valid: StudioExperienceId[] = [
        "none",
        "air_strings",
        "air_scribbles",
        "cats_cradle",
        "xray_mirror",
      ];
      const next = (valid.includes(experience as StudioExperienceId)
        ? experience
        : "none") as StudioExperienceId;
      if (next !== "none") {
        releaseAllOverlayOwners();
        mysticEngineRef.current?.setEnabled(false);
        setShowMysticLabInDrawer(false);
        setCurrentMode((m) => {
          if (m !== "preview") preMysticModeRef.current = m;
          return "preview";
        });
      } else {
        setCurrentMode((m) => (m === "preview" ? preMysticModeRef.current : m));
      }
      setActiveExperience(next);
    },
    [releaseAllOverlayOwners]
  );

  const handleSetMysticMode = useCallback((enabled: boolean) => {
    if (enabled) {
      setActiveExperience("none");
      releaseAllOverlayOwners();
      // Pause competing Face/Pose/Gesture inference in useVisionPipeline so Mystic runs at full speed
      setCurrentMode((prev) => {
        if (prev !== "preview") preMysticModeRef.current = prev;
        return "preview";
      });
    } else {
      setCurrentMode((prev) => (prev === "preview" ? preMysticModeRef.current : prev));
    }
    mysticEngineRef.current?.setEnabled(enabled);
  }, [releaseAllOverlayOwners]);

  const handleCastMysticSpell = useCallback((spell: string) => {
    if (spell !== "none" && !(spell in SPELL_REGISTRY)) return;
    if (spell !== "none") {
      setActiveExperience("none");
      releaseAllOverlayOwners();
      setCurrentMode((prev) => {
        if (prev !== "preview") preMysticModeRef.current = prev;
        return "preview";
      });
    }
    mysticEngineRef.current?.castSpell(spell as SpellId);
  }, [releaseAllOverlayOwners]);

  const handleSetMysticElement = useCallback((element: string) => {
    mysticEngineRef.current?.setElement(element as ElementId);
  }, []);

  const handleClearMysticSpells = useCallback(() => {
    mysticEngineRef.current?.deactivateAll();
  }, []);

  const handleDropARAnchor = useCallback(() => {
    const coords = locationCoordsRef.current;
    if (!coords) {
      setLocationArStatus("Waiting for GPS fix to drop waypoint");
      return;
    }
    locationAnchorRef.current = {
      id: `wp-${Date.now()}`,
      label: "AR WAYPOINT",
      coords: { ...coords },
    };
    setLocationArStatus("Waypoint anchored");
  }, []);

  const handleOpenCamera = useCallback(async (): Promise<boolean> => {
    return startCamera(1920, 1080);
  }, [startCamera]);

  const stopCameraRef = useRef<() => void>(() => {});

  const jarvis = useJarvisAssistant({
    videoRef,
    captureVideoFrameBase64: vision.captureVideoFrameBase64,
    setDetections: vision.setDetections,
    currentMode,
    setCurrentMode,
    activeFilterRef: arFilters.activeFilterRef,
    glassesScaleRef: arFilters.glassesScaleRef,
    glassesStyleRef: arFilters.glassesStyleRef,
    setActiveFilter: arFilters.setActiveFilter,
    setGlassesStyle: arFilters.setGlassesStyle,
    setGlassesScale: arFilters.setGlassesScale,
    applyPositionDelta: arFilters.applyPositionDelta,
    clearOverlays: arFilters.clearOverlays,
    body3DManagerRef: arFilters.body3DManagerRef,
    onVisionError: setVisionError,
    onMemoryCleared: vision.resetTrackingState,
    onMemorySnapshot: vision.applyMemorySnapshot,
    onOpenCamera: handleOpenCamera,
    onCloseCamera: () => stopCameraRef.current(),
    onRunUltralyticsTask: (task, live) => runUltralyticsTask(task, Boolean(live), false),
    onSetBackgroundEffect: handleSetBgMode,
    onDetectFaces: handleDetectFaces,
    onSetMotionSense: handleSetMotionSense,
    onSetAirDrawing: handleSetAirDrawing,
    onClearDrawing: handleClearDrawing,
    onUndoDrawing: handleUndoDrawing,
    onNextBrushColor: handleNextBrushColor,
    onTakeScreenshot: handleTakeScreenshot,
    onSetRecording: handleSetRecording,
    onSetLocationAR: handleSetLocationAR,
    onSetMysticMode: handleSetMysticMode,
    onCastMysticSpell: handleCastMysticSpell,
    onSetMysticElement: handleSetMysticElement,
    onClearMysticSpells: handleClearMysticSpells,
    onSetStudioExperience: handleSetStudioExperienceVoice,
  });

  const handleStopCamera = useCallback(() => {
    releaseAllOverlayOwners();
    mysticEngineRef.current?.setEnabled(false);
    setActiveExperience("none");
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
      mediaRecorderRef.current = null;
    }
    setIsRecording(false);
    setAirDrawEnabled(false);
    airDrawEngineRef.current?.clear();
    clearYoloOverlay();
    clearMediaPipeOverlay();
    setMotionSenseEnabled(false);
    setMotionGestureLabel(null);
    stopCamera();
    jarvis.clearFrameCache();
    void vision.clearVisualMemory();
  }, [clearMediaPipeOverlay, clearYoloOverlay, jarvis, stopCamera, vision]);

  useEffect(() => {
    stopCameraRef.current = handleStopCamera;
  }, [handleStopCamera]);

  useEffect(() => {
    isProcessingRef.current = jarvis.isAssistantProcessing;
  }, [jarvis.isAssistantProcessing]);

  // Keep subtitle synced with JARVIS's latest reply
  useEffect(() => {
    const last = jarvis.chatMessages[jarvis.chatMessages.length - 1];
    if (last && last.sender === "jarvis" && last.id !== "init-1") {
      setLiveSubtitle(last.text);
    }
  }, [jarvis.chatMessages]);

  const clearReListenTimer = useCallback(() => {
    if (reListenTimerRef.current !== null) {
      window.clearTimeout(reListenTimerRef.current);
      reListenTimerRef.current = null;
    }
  }, []);

  const scheduleReListen = useCallback(
    (delayMs: number = 380) => {
      clearReListenTimer();
      if (!voiceArmedRef.current) return;
      reListenTimerRef.current = window.setTimeout(() => {
        reListenTimerRef.current = null;
        if (
          voiceArmedRef.current &&
          !isSpeakingRef.current &&
          !speechService.isSpeaking() &&
          !isProcessingRef.current &&
          !dispatchingRef.current
        ) {
          startListenRef.current();
        }
      }, delayMs);
    },
    [clearReListenTimer]
  );

  const startContinuousListen = useCallback(() => {
    if (
      !voiceArmedRef.current ||
      isSpeakingRef.current ||
      speechService.isSpeaking() ||
      isProcessingRef.current
    )
      return;
    setPreviewHudState(null);
    setVoiceNotice(null);

    if (!speechService.isRecognitionSupported()) {
      setVoiceArmed(false);
      voiceArmedRef.current = false;
      setVoiceNotice("Speech recognition is not supported in this browser (try Chrome or Edge).");
      return;
    }

    void startMic();

    const started = speechService.startListening({
      onStateChange: (st) => {
        if (st === "listening" || st === "transcribing") {
          setIsListening(true);
        } else {
          setIsListening(false);
          if (
            voiceArmedRef.current &&
            !isSpeakingRef.current &&
            !speechService.isSpeaking() &&
            !isProcessingRef.current &&
            !dispatchingRef.current
          ) {
            scheduleReListen(320);
          }
        }
      },
      onResult: (transcript, isFinal) => {
        setLiveSubtitle(transcript);
        if (!isFinal) return;

        dispatchingRef.current = true;
        speechService.stopListening();
        stopMic();
        clearVoiceEnergy("input");
        setIsListening(false);

        void jarvis.handleSendCommand(transcript).finally(() => {
          dispatchingRef.current = false;
          if (voiceArmedRef.current && !isSpeakingRef.current && !speechService.isSpeaking()) {
            scheduleReListen(420);
          }
        });
      },
      onError: (err) => {
        const lower = err.toLowerCase();
        if (lower.includes("denied") || lower.includes("not-allowed") || lower.includes("not supported")) {
          setVoiceArmed(false);
          voiceArmedRef.current = false;
          setIsListening(false);
          stopMic();
          clearVoiceEnergy("input");
          clearReListenTimer();
          setVoiceNotice(err);
          return;
        }
        // Transient recognition error: re-arm silently if still hands-free
        if (voiceArmedRef.current && !isSpeakingRef.current && !isProcessingRef.current) {
          scheduleReListen(700);
        }
      },
    });

    if (!started) {
      setIsListening(false);
      stopMic();
    }
  }, [clearReListenTimer, jarvis, scheduleReListen]);

  useEffect(() => {
    startListenRef.current = startContinuousListen;
  }, [startContinuousListen]);

  // Subscribe to TTS speaking lifecycle so orb reacts and hands-free re-arms cleanly
  useEffect(() => {
    const unsub = speechService.addSpeakingListener((speaking) => {
      isSpeakingRef.current = speaking;
      setIsSpeaking(speaking);
      if (speaking) {
        clearReListenTimer();
        stopMic();
        clearVoiceEnergy("input");
      } else {
        clearVoiceEnergy("output");
        if (voiceArmedRef.current && !isProcessingRef.current && !dispatchingRef.current) {
          scheduleReListen(480);
        }
      }
    });
    return () => {
      unsub();
    };
  }, [clearReListenTimer, scheduleReListen]);

  // Clean up mic / recognition / timers on unmount
  useEffect(() => {
    return () => {
      clearReListenTimer();
      stopMic();
      speechService.stopListening();
      speechService.stopSpeaking();
      clearVoiceEnergy("input");
      clearVoiceEnergy("output");
    };
  }, [clearReListenTimer]);

  const handleOrbToggle = useCallback(() => {
    speechService.unlockAudio();
    setPreviewHudState(null);

    if (isSpeakingRef.current) {
      // Interrupt JARVIS and jump straight back into listening
      speechService.stopSpeaking();
      setVoiceArmed(true);
      voiceArmedRef.current = true;
      scheduleReListen(120);
      return;
    }

    if (voiceArmedRef.current) {
      setVoiceArmed(false);
      voiceArmedRef.current = false;
      setIsListening(false);
      clearReListenTimer();
      speechService.stopListening();
      stopMic();
      clearVoiceEnergy("input");
      setVoiceNotice(null);
    } else {
      setVoiceArmed(true);
      voiceArmedRef.current = true;
      startContinuousListen();
    }
  }, [clearReListenTimer, scheduleReListen, startContinuousListen]);

  // Derived HUD state (live voice state overrides idle; design-dial preview overrides only when clicked)
  const liveHudState: HudState = isSpeaking
    ? "speaking"
    : jarvis.isAssistantProcessing
    ? "thinking"
    : isListening || voiceArmed
    ? "listening"
    : "idle";
  const hudState: HudState = previewHudState ?? liveHudState;
  useEffect(() => {
    hudStateRef.current = hudState;
  }, [hudState]);

  // Single lightweight RAF loop feeding real mic energy / speech envelope into the HUD stage
  useEffect(() => {
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduced) return;

    let raf = 0;
    let last = performance.now();
    let t = 0;
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      t += dt;
      const st = hudStateRef.current;

      let inputE = 0;
      let outputE = 0;
      if (st === "listening") {
        const liveMic = micLevel();
        // Use real microphone loudness when available; subtle breathing floor if previewing state
        inputE = liveMic !== null ? liveMic : previewHudState === "listening" ? 0.25 + 0.15 * Math.sin(t * 4) : 0.08;
        setVoiceEnergy("input", inputE);
        clearVoiceEnergy("output");
      } else if (st === "speaking") {
        // Syllable-cadence envelope driving ring, light lines, and sound bar in sync with voice
        outputE =
          0.22 +
          0.4 * Math.abs(Math.sin(t * 7.4)) +
          0.24 * Math.abs(Math.sin(t * 13.1)) * Math.abs(Math.cos(t * 3.1));
        setVoiceEnergy("output", outputE);
        clearVoiceEnergy("input");
      } else {
        clearVoiceEnergy("input");
        clearVoiceEnergy("output");
      }

      tickMiraVoice(dt, {
        speaking: st === "speaking",
        listening: st === "listening",
        energy: outputE,
        inputEnergy: inputE,
      });

      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [previewHudState]);

  const active3DModel = AVAILABLE_3D_MODELS.find((m) => m.id === arFilters.activeFilter);
  const toastMessage =
    motionGestureLabel ||
    visionError ||
    cameraError ||
    voiceNotice ||
    jarvis.cloudNotice ||
    vision.actionToast;

  const statusSubtitle =
    liveSubtitle ||
    (jarvis.executingStatus ? jarvis.executingStatus : null) ||
    (voiceArmed && hudState === "listening"
      ? 'Listening… try "Open camera", "Put on cowboy hat", or "What do you see?"'
      : null);

  return (
    <div className="mira-shell">
      {/* Ambient MIRA-HUD WebGL layers (shown when camera is off to save WebGL contexts during AR) */}
      {!isStreaming && (
        <>
          <MiraField state={hudState} />
          <MiraCore3D state={hudState} />
          <div className="mira-orb-stage" aria-hidden="true">
            <div className="mira-orb-scale">
              <MiraRing state={hudState} />
            </div>
          </div>
        </>
      )}

      {/* Keep CameraView mounted so videoRef preserves its live MediaStream across standby/live */}
      <div
        className="mira-camera-layer"
        style={
          isStreaming
            ? undefined
            : { opacity: 0, pointerEvents: "none", visibility: "hidden" }
        }
        aria-hidden={!isStreaming}
      >
        <CameraView
          videoRef={videoRef}
          canvasRef={vision.canvasRef}
          threeCanvasRef={arFilters.threeCanvasRef}
          bodyCanvasRef={arFilters.bodyCanvasRef}
          yoloOverlayCanvasRef={yoloOverlayCanvasRef}
          mysticCanvasRef={mysticSnapshot.enabled ? mysticCanvasRef : undefined}
          studioHostRef={studioHostRef}
          studioActive={activeExperience !== "none"}
          isStreaming={isStreaming}
          isPaused={isPaused}
          fps={fps}
          error={cameraError}
          actionToast={vision.actionToast}
          mirrorCamera={mirrorCamera}
          onStart={() => void startCamera(1920, 1080)}
          onStop={handleStopCamera}
          onTogglePause={togglePausePreview}
        />
      </div>

      {/* Top-left glowing violet filament overview */}
      <MiraOverviewPanel
        backendOnline={health?.status === "ok"}
        geminiAvailable={Boolean(health?.gemini_available)}
        geminiModel={health?.gemini_model}
        objectModelName={health?.object_model_name}
        ultralyticsVersion={health?.ultralytics_version}
        isStreaming={isStreaming}
        voiceEnabled={jarvis.voiceResponses}
        reasoningMode={jarvis.reasoningMode}
        onChangeReasoningMode={jarvis.setReasoningMode}
        onToggleVoice={() => jarvis.setVoiceResponses(!jarvis.voiceResponses)}
        onToggleCamera={() => (isStreaming ? handleStopCamera() : void startCamera(1920, 1080))}
        onOpenVisionDrawer={() => setVisionDrawerOpen(true)}
        onOpenSettings={() => setIsSettingsOpen(true)}
        lastEngineUsed={jarvis.lastEngineUsed}
        cloudConsent={jarvis.cloudConsent}
        onToggleCloudConsent={() => jarvis.setCloudConsent((prev) => !prev)}
      />

      {/* Top-right floating minimal pills */}
      <div className="mira-top-right-pills">
        <button
          type="button"
          className={`mira-hud-pill ${dialOpen ? "active" : ""}`}
          aria-pressed={dialOpen}
          onClick={() => setDialOpen((o) => !o)}
        >
          {dialOpen ? "Close dial" : "Design dial"}
        </button>
        <button
          type="button"
          className={`mira-hud-pill ${visionDrawerOpen ? "active" : ""}`}
          aria-pressed={visionDrawerOpen}
          onClick={() => setVisionDrawerOpen((o) => !o)}
        >
          {visionDrawerOpen ? "Hide Vision / AR" : "Vision / AR"}
        </button>
        <button
          type="button"
          className={`mira-hud-pill ${isStreaming ? "cam-live" : ""}`}
          onClick={() => (isStreaming ? handleStopCamera() : void startCamera(1920, 1080))}
        >
          {isStreaming ? "Close Camera" : "Open Camera"}
        </button>
      </div>

      {/* Centered orb voice button (minimizes into glowing corner mic orb when camera is live) */}
      <button
        type="button"
        className={`mira-tap ${isStreaming ? "camera-active" : ""}`}
        aria-label={
          isSpeaking
            ? "Stop JARVIS speaking and listen"
            : voiceArmed
            ? "Stop continuous voice listening"
            : "Start hands-free voice listening"
        }
        aria-pressed={voiceArmed}
        onClick={handleOrbToggle}
      >
        {isStreaming ? (
          <span aria-hidden="true">{isSpeaking ? "◉" : voiceArmed ? "●" : "◎"}</span>
        ) : null}
      </button>

      {/* Bottom equalizer status bar + live subtitle */}
      {!visionDrawerOpen && (
        <MiraStatusBar state={hudState} subtitle={statusSubtitle} compact={isStreaming} />
      )}

      {/* Floating toast notice (errors / cloud fallback / gesture action) */}
      {toastMessage && (
        <div className="mira-toast" role="alert">
          <span>{toastMessage}</span>
          {(visionError || voiceNotice) && (
            <button
              type="button"
              className="mira-drawer-btn"
              style={{ marginLeft: 10 }}
              onClick={() => {
                setVisionError(null);
                setVoiceNotice(null);
              }}
            >
              Dismiss
            </button>
          )}
        </div>
      )}

      {/* Recording indicator & screenshot shutter flash */}
      {isRecording && (
        <div className="mira-rec-badge" role="status" aria-live="polite">
          ● REC
        </div>
      )}
      {shutterFlash && <div className="mira-shutter-flash" aria-hidden="true" />}

      {/* Live MIRA Design Dial */}
      {dialOpen && (
        <MiraDial
          onClose={() => {
            setDialOpen(false);
            setPreviewHudState(null);
          }}
          state={hudState}
          onPreviewState={(s) => setPreviewHudState(s === "idle" ? null : s)}
        />
      )}

      {/* Optional slide-up AR / Vision / Tracking / OCR / Gesture Studio drawer */}
      {visionDrawerOpen && (
        <section className="mira-vision-drawer" aria-label="Vision and AR Controls">
          <div className="mira-vision-drawer-head">
            <span>
              VISION &amp; AR STUDIO {resolution ? `· ${resolution.width}×${resolution.height}` : ""}
              {isStreaming && fps > 0 ? ` · ${fps.toFixed(1)} FPS` : ""}
            </span>
            <div className="mira-vision-drawer-actions">
              <button
                type="button"
                className={`mira-drawer-btn ${airDrawEnabled ? "active" : ""}`}
                aria-pressed={airDrawEnabled}
                onClick={() => handleSetAirDrawing(!airDrawEnabled)}
              >
                {airDrawEnabled ? "● Air Draw" : "Air Draw"}
              </button>
              <button
                type="button"
                className="mira-drawer-btn"
                title={`Switch camera (current: ${facingMode})`}
                onClick={() => void switchCamera()}
                disabled={!isStreaming}
              >
                Flip Cam
              </button>
              <button
                type="button"
                className="mira-drawer-btn"
                onClick={() => void handleTakeScreenshot()}
              >
                Shot
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${isRecording ? "active" : ""}`}
                aria-pressed={isRecording}
                onClick={() => void handleSetRecording(!isRecording)}
              >
                {isRecording ? "■ Stop Rec" : "Rec"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${motionSenseEnabled ? "active" : ""}`}
                aria-pressed={motionSenseEnabled}
                onClick={() => handleSetMotionSense(!motionSenseEnabled)}
              >
                {motionSenseEnabled ? "● MotionSense ON" : "MotionSense"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${showMysticLabInDrawer || mysticSnapshot.enabled ? "active" : ""}`}
                aria-pressed={showMysticLabInDrawer}
                onClick={() => {
                  setShowMysticLabInDrawer((prev) => {
                    const next = !prev;
                    if (next) {
                      setShowArjsLabInDrawer(false);
                      setShowMediaPipeLabInDrawer(false);
                      setShowYoloLabInDrawer(false);
                    }
                    return next;
                  });
                }}
              >
                {mysticSnapshot.enabled ? "● Mystic VFX" : "Mystic VFX"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${activeExperience === "air_strings" ? "active" : ""}`}
                aria-pressed={activeExperience === "air_strings"}
                onClick={() => handleSelectStudioExperience("air_strings")}
              >
                {activeExperience === "air_strings" ? "● Air Strings" : "Air Strings"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${activeExperience === "air_scribbles" ? "active" : ""}`}
                aria-pressed={activeExperience === "air_scribbles"}
                onClick={() => handleSelectStudioExperience("air_scribbles")}
              >
                {activeExperience === "air_scribbles" ? "● Air Scribbles" : "Air Scribbles"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${activeExperience === "cats_cradle" ? "active" : ""}`}
                aria-pressed={activeExperience === "cats_cradle"}
                onClick={() => handleSelectStudioExperience("cats_cradle")}
              >
                {activeExperience === "cats_cradle" ? "● Cat's Cradle" : "Cat's Cradle"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${activeExperience === "xray_mirror" ? "active" : ""}`}
                aria-pressed={activeExperience === "xray_mirror"}
                onClick={() => handleSelectStudioExperience("xray_mirror")}
              >
                {activeExperience === "xray_mirror" ? "● X-Ray Mirror" : "X-Ray Mirror"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${showArjsLabInDrawer ? "active" : ""}`}
                onClick={() => {
                  setShowArjsLabInDrawer((prev) => {
                    const next = !prev;
                    if (next) {
                      setShowMediaPipeLabInDrawer(false);
                      setShowYoloLabInDrawer(false);
                    }
                    return next;
                  });
                }}
              >
                {showArjsLabInDrawer ? "Hide AR.js" : "AR.js"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${showMediaPipeLabInDrawer ? "active" : ""}`}
                onClick={() => {
                  setShowMediaPipeLabInDrawer((prev) => {
                    const next = !prev;
                    if (next) {
                      setShowYoloLabInDrawer(false);
                      clearYoloOverlay();
                    }
                    return next;
                  });
                }}
              >
                {showMediaPipeLabInDrawer ? "Hide MediaPipe" : "MediaPipe Lab"}
              </button>
              <button
                type="button"
                className={`mira-drawer-btn ${showYoloLabInDrawer ? "active" : ""}`}
                onClick={() => {
                  setShowYoloLabInDrawer((prev) => {
                    const next = !prev;
                    if (next) setShowMediaPipeLabInDrawer(false);
                    return next;
                  });
                }}
              >
                {showYoloLabInDrawer ? "Hide YOLO26 Lab" : "YOLO26 Lab"}
              </button>
              <button
                type="button"
                className="mira-drawer-btn"
                onClick={() => setShowTelemetryInDrawer((prev) => !prev)}
              >
                {showTelemetryInDrawer ? "Hide Telemetry" : "Telemetry"}
              </button>
              <button
                type="button"
                className="mira-drawer-btn"
                onClick={() => setIsSettingsOpen(true)}
              >
                Settings
              </button>
              <button
                type="button"
                className="mira-drawer-btn"
                onClick={() => setVisionDrawerOpen(false)}
              >
                Close
              </button>
            </div>
          </div>

          {showMysticLabInDrawer && (
            <MysticControlPanel
              snapshot={mysticSnapshot}
              onToggleEnabled={() => handleSetMysticMode(!mysticSnapshot.enabled)}
              onToggleLock={() =>
                mysticEngineRef.current?.setGestureLocked(!mysticSnapshot.gestureLocked)
              }
              onToggleDuel={() =>
                mysticSnapshot.duelActive
                  ? mysticEngineRef.current?.stopDuel()
                  : mysticEngineRef.current?.startDuel()
              }
              onToggleAudio={() =>
                mysticEngineRef.current?.setAudioEnabled(!(mysticSnapshot.audioEnabled ?? true))
              }
              onClearPlaced={() => mysticEngineRef.current?.clearPlaced()}
              onSelectSpell={(spell) => handleCastMysticSpell(spell)}
              onSelectElement={(el) => handleSetMysticElement(el)}
              onSelectQuality={(q) => mysticEngineRef.current?.setQuality(q)}
              onChangeIntensity={(v) => mysticEngineRef.current?.setIntensity(v)}
              onClearAll={handleClearMysticSpells}
            />
          )}

          {activeExperience !== "none" && (
            <CreativeStudioPanel
              activeExperience={activeExperience}
              isStreaming={isStreaming}
              airStrings={airStringsSnap}
              airScribbles={airScribblesSnap}
              catsCradle={catsCradleSnap}
              xrayMirror={xrayMirrorSnap}
              onCloseExperience={() => handleSelectStudioExperience("none")}
              onClearAirStrings={() => airStringsRef.current?.clearStrings()}
              onLoadSong={(f) => void airStringsRef.current?.loadSong(f)}
              onClearSong={() => airStringsRef.current?.clearSong()}
              onToggleScribblePlay={() => airScribblesRef.current?.togglePlay()}
              onUndoScribble={() => airScribblesRef.current?.undo()}
              onClearScribble={() => airScribblesRef.current?.clear()}
              onChangeLoopSeconds={(s) => airScribblesRef.current?.setLoopSeconds(s)}
              onChangeScribbleSound={(snd) => airScribblesRef.current?.setSound(snd)}
              onXRayPreset={(p) => xrayMirrorRef.current?.applyPreset(p)}
              onXRayLayer={(l, v) => xrayMirrorRef.current?.setLayer(l, v)}
              onXRayFit={(fit) => xrayMirrorRef.current?.setFit(fit)}
              onXRayResetFit={() => xrayMirrorRef.current?.resetFit()}
              onXRayRenderMode={(rm) => xrayMirrorRef.current?.setRenderMode(rm)}
              onXRayBrightness={(b) => xrayMirrorRef.current?.setBrightness(b)}
              onXRayRealThrough={(rt) => xrayMirrorRef.current?.setRealThrough(rt)}
              onXRayEdgeFeather={(ef) => xrayMirrorRef.current?.setEdgeFeather(ef)}
              onXRayRevealMode={(rv) => xrayMirrorRef.current?.setRevealMode(rv)}
              onXRayToggleLens={() => xrayMirrorRef.current?.toggleLens()}
              onXRayDebugDots={(d) => xrayMirrorRef.current?.setDebugDots(d)}
            />
          )}

          {showArjsLabInDrawer && (
            <ARjsLab
              locationArEnabled={locationArEnabled}
              onToggleLocationAr={() => handleSetLocationAR(!locationArEnabled)}
              onDropAnchor={handleDropARAnchor}
              locationStatus={locationArStatus}
            />
          )}

          {showMediaPipeLabInDrawer && (
            <MediaPipeLab
              bgMode={mpBgMode}
              onSetBgMode={handleSetBgMode}
              bgStatus={mpBgStatus}
              faceResult={mpFaceResult}
              detectingFaces={mpDetectingFaces}
              error={mpError}
              onDetectFaces={async () => {
                await handleDetectFaces();
              }}
              onClear={clearMediaPipeOverlay}
            />
          )}

          {showYoloLabInDrawer && (
            <UltralyticsLab
              liveMode={yoloLiveMode}
              onSetLiveMode={(m) => {
                if (m === "off") clearYoloOverlay();
                else setYoloLiveMode(m);
              }}
              runningTask={yoloRunningTask}
              error={yoloError}
              segResult={yoloSegResult}
              poseResult={yoloPoseResult}
              clsResult={yoloClsResult}
              activeResultTask={yoloActiveResultTask}
              onRunTask={async (task) => {
                await runUltralyticsTask(task, false, false);
              }}
              onClearOverlay={clearYoloOverlay}
            />
          )}

          {jarvis.visualInsight.status !== "idle" && (
            <div className="mira-drawer-insight" role="region" aria-label="Visual Intelligence Result">
              <div>
                <strong>{jarvis.visualInsight.title || "Visual Insight"}</strong>
                <div>{jarvis.visualInsight.summary}</div>
                {jarvis.visualInsight.extractedText && (
                  <div style={{ marginTop: 4, color: "#cbd5e1" }}>
                    Text: {jarvis.visualInsight.extractedText}
                  </div>
                )}
              </div>
              <button
                type="button"
                className="mira-drawer-btn"
                aria-label="Dismiss visual insight"
                onClick={jarvis.clearVisualInsight}
              >
                Dismiss
              </button>
            </div>
          )}

          <ModeTabs
            currentMode={currentMode}
            onSelectMode={setCurrentMode}
            activeFilter={arFilters.activeFilter}
            onSelectFilter={arFilters.setActiveFilter}
            glassesStyle={arFilters.glassesStyle}
            onSelectGlassesStyle={arFilters.setGlassesStyle}
            glassesScale={arFilters.glassesScale}
            onSelectGlassesScale={arFilters.setGlassesScale}
            heightOffset={arFilters.heightOffset}
            onSelectHeightOffset={arFilters.setHeightOffset}
            depthOffset={arFilters.depthOffset}
            onSelectDepthOffset={arFilters.setDepthOffset}
            onResetCalibration={arFilters.handleResetCalibration}
            isModelLoading={vision.poseTelemetry?.modelLoading ?? false}
            arTrackingStatus={vision.arTrackingStatus}
            onIdentifyObjectClick={() => void jarvis.handleIdentifyObject()}
            onReadTextClick={() => void jarvis.handleReadText()}
            onAnalyzeSceneClick={() => void jarvis.handleAnalyzeScene()}
            trackingEnabled={vision.trackingEnabled}
            onToggleTracking={() => vision.setTrackingEnabled((prev) => !prev)}
            trackedCount={vision.trackedObjects.length}
            objectInventory={vision.objectInventory}
            recentEvents={vision.recentEvents}
            cameraMotionDetected={vision.cameraMotionDetected}
            onClearVisualMemory={() => void vision.clearVisualMemory()}
            ocrReady={health?.ocr_ready ?? false}
            ocrStatus={health?.ocr_status ?? "unavailable"}
            ocrEngine={health?.ocr_engine ?? null}
            continuousOcrEnabled={vision.continuousOcrEnabled}
            onToggleContinuousOcr={() => vision.setContinuousOcrEnabled((prev) => !prev)}
            continuousOcrProcessing={vision.continuousOcrProcessing}
            continuousOcrResult={vision.continuousOcrResult}
            bodyAccessory={arFilters.activeFilter}
            onSelectBodyAccessory={arFilters.selectBodyAccessory}
            gestureControlEnabled={gestureControlEnabled}
            onToggleGestureControl={() => setGestureControlEnabled((prev) => !prev)}
            detectedGesture={vision.detectedGesture}
            gestureConfidence={vision.gestureConfidence}
            detectedHandedness={vision.detectedHandedness}
            stableGesture={vision.stableGesture}
            lastTriggeredAction={vision.lastTriggeredAction}
            gestureIgnoredReason={vision.gestureIgnoredReason}
            gestureIgnoredMessage={vision.gestureIgnoredMessage}
            gestureAwaitingNeutral={vision.gestureAwaitingNeutral}
            gestureCooldownProgress={vision.cooldownProgress}
            gestureMinConfidence={gestureMinConfidence}
            onChangeGestureMinConfidence={setGestureMinConfidence}
            gestureMappings={gestureMappings}
            onChangeGestureMapping={handleChangeGestureMapping}
            onResetGestureMappings={handleResetGestureMappings}
            isPreviewPaused={isPaused}
            onTogglePreviewPause={togglePausePreview}
          />

          {showTelemetryInDrawer && (
            <div className="mira-drawer-telemetry">
              <TelemetryPanel
                currentMode={currentMode}
                fps={fps}
                resolution={resolution}
                landmarksCount={vision.landmarksCount}
                activeFilter={arFilters.activeFilter}
                active3DModel={active3DModel}
                poseTelemetry={vision.poseTelemetry}
                expressionScores={vision.expressionScores}
                expressionStates={vision.expressionStates}
                bodyTelemetry={vision.bodyTelemetry}
                detectedGesture={vision.detectedGesture}
                gestureConfidence={vision.gestureConfidence}
                stableGesture={vision.stableGesture}
                cooldownProgress={vision.cooldownProgress}
                detectedObjects={vision.detectedObjects}
                health={health}
                chatMessages={jarvis.chatMessages}
                backendError={backendError}
                checking={checking}
                onRecheckBackend={() => void checkBackend()}
              />
            </div>
          )}
        </section>
      )}

      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        devMode={devMode}
        onToggleDevMode={() => setDevMode(!devMode)}
        health={health}
        resolution={resolution}
        onChangeResolution={(w, h) => void startCamera(w, h)}
        mirrorCamera={mirrorCamera}
        onToggleMirror={() => setMirrorCamera(!mirrorCamera)}
        voiceResponses={jarvis.voiceResponses}
        onToggleVoiceResponses={() => jarvis.setVoiceResponses(!jarvis.voiceResponses)}
      />
    </div>
  );
}

export default App;
