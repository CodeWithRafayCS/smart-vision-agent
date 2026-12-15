import { useEffect, useRef, useState } from "react";
import {
  fetchBackendHealth,
  HealthResponse,
  sendJarvisCommand,
  detectObjectsInFrame,
  describeVisualFrame,
  DetectedObjectItem,
} from "./api/client";
import { useCamera } from "./hooks/useCamera";
import { CameraView } from "./components/CameraView";
import { DashboardMode, FilterType, GlassesStyle, ModeTabs } from "./components/ModeTabs";
import { JarvisPanel, ChatMessageItem } from "./components/JarvisPanel";
import { SettingsModal } from "./components/SettingsModal";
import {
  classifyGesture,
  ClientGestureActionTrigger,
  ClientGestureStabilityTracker,
  GESTURE_NONE,
  GESTURE_OK,
} from "./vision/gestureRules";
import {
  ClientOverlaySmoother,
  computeGlassesPlacement,
  computeHatPlacement,
  computeMustachePlacement,
} from "./vision/arGeometry";
import { CanvasDrawer } from "./vision/canvasDrawer";
import { visionManager } from "./vision/mediaPipeLoader";
import {
  AVAILABLE_3D_MODELS,
  Glasses3DManager,
  HeadPoseTelemetry,
} from "./vision/glasses3DManager";
import { Body3DManager, BodyTelemetry } from "./vision/body3DManager";
import {
  FacialExpressionEngine,
  ExpressionScores,
  ExpressionStates,
} from "./vision/expressionEngine";
import { speechService } from "./vision/speechService";
import "./styles/app.css";

// Gesture cycling order for quick filter switching via hands
const FILTER_CYCLE: FilterType[] = [
  "cowboy_hat",
  "kings_crown",
  "glasses3d",
  "free_sunglasses",
  "animatronic_eyes",
  "churs_mask",
  "face_mask",
  "shemagh_helmet",
  "grotesque_helmet",
  "skynd_mask",
  "cap",
  "hat",
  "military_hat",
  "bunny_ears",
  "werewolf_ears",
  "unicorn_horn",
  "headphone",
  "mustache_3d",
  "bubble_mustache",
  "full_beard",
  "pubg_beard",
  "military_armor",
  "wings",
  "glasses",
  "hat_2d",
  "mustache_2d",
];

const INITIAL_MESSAGES: ChatMessageItem[] = [
  {
    id: "init-1",
    sender: "jarvis",
    text: "Greetings. I am JARVIS, your real-time Vision AI Assistant. You can command 3D filters, ask me to identify objects, analyze your gestures, or track full-body accessories. How may I assist you?",
    timestamp: "Online",
  },
];

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [checking, setChecking] = useState<boolean>(false);

  // Vision Assistant Modes & Filters
  const [currentMode, setCurrentMode] = useState<DashboardMode>("filters");
  const [activeFilter, setActiveFilter] = useState<FilterType>("cowboy_hat");
  const [glassesStyle, setGlassesStyle] = useState<GlassesStyle>("classic_black");
  const [glassesScale, setGlassesScale] = useState<number>(1.0);
  const [heightOffset, setHeightOffset] = useState<number>(0.0);
  const [depthOffset, setDepthOffset] = useState<number>(0.0);

  // Settings & UX configuration
  const [devMode, setDevMode] = useState<boolean>(false);
  const devModeRef = useRef<boolean>(false);
  const lastTelemetryUiUpdateRef = useRef<number>(0);
  const [mirrorCamera, setMirrorCamera] = useState<boolean>(true);
  const [voiceResponses, setVoiceResponses] = useState<boolean>(true);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [rightPanelTab, setRightPanelTab] = useState<"jarvis" | "telemetry">("jarvis");

  // Jarvis Chat State
  const [chatMessages, setChatMessages] = useState<ChatMessageItem[]>(INITIAL_MESSAGES);
  const [isAssistantProcessing, setIsAssistantProcessing] = useState<boolean>(false);
  const [executingStatus, setExecutingStatus] = useState<string | null>(null);

  // Object Detection State
  const [detectedObjects, setDetectedObjects] = useState<DetectedObjectItem[]>([]);
  const detectedObjectsRef = useRef<DetectedObjectItem[]>([]);
  const isScanningObjectsRef = useRef<boolean>(false);
  const lastScanTimestampRef = useRef<number>(0);

  // Telemetry & Vision Trackers State
  const [detectedGesture, setDetectedGesture] = useState<string>(GESTURE_NONE);
  const [gestureConfidence, setGestureConfidence] = useState<number>(0);
  const [stableGesture, setStableGesture] = useState<string>(GESTURE_NONE);
  const [actionToast, setActionToast] = useState<string | null>(null);
  const [cooldownProgress, setCooldownProgress] = useState<number>(1.0);
  const [landmarksCount, setLandmarksCount] = useState<number>(0);
  const [poseTelemetry, setPoseTelemetry] = useState<HeadPoseTelemetry | null>(null);
  const [bodyTelemetry, setBodyTelemetry] = useState<BodyTelemetry | null>(null);

  // Expression Engine State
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

  // DOM Canvas and Manager References
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const threeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bodyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const toastTimeoutRef = useRef<number | null>(null);

  // Client-side AI Managers & Trackers
  const stabilityTrackerRef = useRef(new ClientGestureStabilityTracker(7, 5));
  const actionTriggerRef = useRef(new ClientGestureActionTrigger(0.65));
  const overlaySmootherRef = useRef(new ClientOverlaySmoother());
  const glasses3DManagerRef = useRef<Glasses3DManager | null>(null);
  const body3DManagerRef = useRef<Body3DManager | null>(null);
  const expressionEngineRef = useRef(new FacialExpressionEngine());

  // Cached AR Image Assets
  const filterImagesRef = useRef<Record<string, HTMLImageElement>>({});

  const {
    videoRef,
    isStreaming,
    error: cameraError,
    resolution,
    fps,
    startCamera,
    stopCamera,
  } = useCamera(30);

  // Initialize Three.js 3D Face Filter Manager
  useEffect(() => {
    if (threeCanvasRef.current && !glasses3DManagerRef.current) {
      glasses3DManagerRef.current = new Glasses3DManager(threeCanvasRef.current);
    }
    return () => {
      glasses3DManagerRef.current?.destroy();
      glasses3DManagerRef.current = null;
    };
  }, []);

  // Initialize Three.js 3D Body Filter Manager
  useEffect(() => {
    if (bodyCanvasRef.current && !body3DManagerRef.current) {
      body3DManagerRef.current = new Body3DManager(bodyCanvasRef.current);
    }
    return () => {
      body3DManagerRef.current?.destroy();
      body3DManagerRef.current = null;
    };
  }, []);

  useEffect(() => {
    devModeRef.current = devMode;
  }, [devMode]);

  // Update Active 3D Face Model (single-owner loader so Jarvis never blocks on GLB download)
  useEffect(() => {
    const is3D = AVAILABLE_3D_MODELS.some((m) => m.id === activeFilter);
    if (is3D && activeFilter !== "wings" && activeFilter !== "military_armor" && glasses3DManagerRef.current) {
      void glasses3DManagerRef.current.setModel(activeFilter).then(() => {
        glasses3DManagerRef.current?.setVisible(true);
      }).catch(() => {});
    }
  }, [activeFilter]);

  // Update 3D Glasses Material Style
  useEffect(() => {
    if (glasses3DManagerRef.current) {
      glasses3DManagerRef.current.setStyle(glassesStyle);
    }
  }, [glassesStyle]);

  // Update 3D Scale
  useEffect(() => {
    if (glasses3DManagerRef.current) {
      glasses3DManagerRef.current.setSizeMultiplier(glassesScale);
    }
  }, [glassesScale]);

  // Update Height Offset
  useEffect(() => {
    if (glasses3DManagerRef.current) {
      glasses3DManagerRef.current.setHeightOffset(heightOffset);
    }
  }, [heightOffset]);

  // Update Depth Offset
  useEffect(() => {
    if (glasses3DManagerRef.current) {
      glasses3DManagerRef.current.setDepthOffset(depthOffset);
    }
  }, [depthOffset]);

  // Reset Calibration Callback
  const handleResetCalibration = () => {
    setGlassesScale(1.0);
    setHeightOffset(0.0);
    setDepthOffset(0.0);
    glasses3DManagerRef.current?.resetCalibration();
  };

  // Preload AR filter PNGs
  useEffect(() => {
    const assets: Record<string, string> = {
      glasses: "/filters/glasses.png",
      hat_2d: "/filters/hat.png",
      mustache_2d: "/filters/mustache.png",
      mustache: "/filters/mustache.png",
    };

    for (const [key, path] of Object.entries(assets)) {
      const img = new Image();
      img.src = path;
      filterImagesRef.current[key] = img;
    }
  }, []);

  // Backend Health Ping
  async function checkBackend() {
    setChecking(true);
    setBackendError(null);
    try {
      const data = await fetchBackendHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setBackendError(err instanceof Error ? err.message : "Backend unreachable");
    } finally {
      setChecking(false);
    }
  }

  useEffect(() => {
    void checkBackend();
  }, []);

  // Helper to add Jarvis message and reliably speak aloud
  const speakAndDisplay = (speechText: string, actionPayload?: any) => {
    const jarvisMsg: ChatMessageItem = {
      id: `jarvis-${Date.now()}`,
      sender: "jarvis",
      text: speechText,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      action: actionPayload ?? null,
    };
    setChatMessages((prev) => [...prev, jarvisMsg]);

    if (voiceResponses && speechText) {
      speechService.speak(speechText);
    }
    setExecutingStatus(null);
  };

  // Helper to capture an aspect-ratio-preserving JPEG frame (base64) without storing to disk
  const captureVideoFrameBase64 = (
    video: HTMLVideoElement,
    maxWidth: number = 640,
    quality: number = 0.85
  ): string | null => {
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const targetW = Math.min(vw, maxWidth);
    const targetH = Math.max(1, Math.round((vh / vw) * targetW));
    const offscreen = document.createElement("canvas");
    offscreen.width = targetW;
    offscreen.height = targetH;
    const octx = offscreen.getContext("2d");
    if (!octx) return null;
    octx.drawImage(video, 0, 0, targetW, targetH);
    return offscreen.toDataURL("image/jpeg", quality).split(",")[1];
  };

  // Real-time Visual Object Identification (shared by Jarvis chat and Identify button)
  const runVisualIdentification = async (
    promptText: string,
    addUserMessage: boolean
  ): Promise<string> => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) {
      const msg = "Please start the camera feed first so I can inspect what you are holding.";
      speakAndDisplay(msg, null);
      return msg;
    }

    setExecutingStatus("Inspecting camera feed...");
    setIsAssistantProcessing(true);

    if (addUserMessage) {
      const userMsg: ChatMessageItem = {
        id: `user-${Date.now()}`,
        sender: "user",
        text: "What am I holding / what do you see?",
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };
      setChatMessages((prev) => [...prev, userMsg]);
    }

    try {
      const base64 = captureVideoFrameBase64(video, 640, 0.88);
      if (!base64) {
        const msg = "Unable to capture a frame from the camera.";
        speakAndDisplay(msg, null);
        return msg;
      }

      const desc = await describeVisualFrame(base64, promptText);
      const dets = desc.detections ?? [];
      detectedObjectsRef.current = dets;
      setDetectedObjects(dets);

      speakAndDisplay(desc.answer, {
        tool: "identify_object",
        parameters: {
          prompt: promptText,
          primary_object: desc.primary_object ?? null,
          count: dets.length,
          answer: desc.answer,
        },
        confirmed_speech: desc.answer,
      });
      return desc.answer;
    } catch {
      const msg = "Visual inference failed. Please ensure the backend is running and the item is well lit.";
      speakAndDisplay(msg, null);
      return msg;
    } finally {
      setIsAssistantProcessing(false);
      setExecutingStatus(null);
    }
  };

  const handleIdentifyObject = async (): Promise<void> => {
    await runVisualIdentification(
      "Identify what object is in front of the camera and describe what it is used for.",
      true
    );
  };

  // Jarvis Command Executor with Real Result Verification
  const handleSendCommand = async (text: string): Promise<string | void> => {
    if (!text.trim()) return;
    setIsAssistantProcessing(true);

    // 1. Add user message
    const userMsg: ChatMessageItem = {
      id: `user-${Date.now()}`,
      sender: "user",
      text,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };
    setChatMessages((prev) => [...prev, userMsg]);

    try {
      // 2. Call backend Jarvis agent with full current UI context
      const res = await sendJarvisCommand(
        text,
        activeFilter,
        glassesScale,
        currentMode,
        glassesStyle
      );

      // 3. Execute tool if returned
      if (res.action && res.action.tool) {
        const { tool, parameters } = res.action;

        if (tool === "stop_speech") {
          speechService.stopSpeaking();
          setIsAssistantProcessing(false);
          setExecutingStatus(null);
          return;
        }

        if (tool === "set_glasses_style" && parameters?.style) {
          const nextStyle = parameters.style as GlassesStyle;
          setGlassesStyle(nextStyle);
          glasses3DManagerRef.current?.setStyle(nextStyle);
          if (activeFilter !== "glasses3d") {
            setActiveFilter("glasses3d");
          }
          setCurrentMode("filters");
          speakAndDisplay(res.speech, res.action);
        } else if (tool === "set_filter" && parameters?.filter_id) {
          const fid = parameters.filter_id as FilterType;

          if (parameters?.style) {
            const nextStyle = parameters.style as GlassesStyle;
            setGlassesStyle(nextStyle);
            glasses3DManagerRef.current?.setStyle(nextStyle);
          }

          if (fid === "wings" || fid === "military_armor") {
            setActiveFilter(fid);
            setCurrentMode("body");
            speakAndDisplay(res.speech, res.action);
            if (body3DManagerRef.current) {
              void body3DManagerRef.current.setAccessory(fid).then(() => {
                body3DManagerRef.current?.setVisible(true);
              }).catch(() => {});
            }
          } else if (AVAILABLE_3D_MODELS.some((m) => m.id === fid)) {
            setActiveFilter(fid);
            setCurrentMode("filters");
            speakAndDisplay(res.speech, res.action);
          } else if (["glasses", "hat_2d", "mustache_2d", "mustache"].includes(fid)) {
            setActiveFilter(fid);
            setCurrentMode("filters");
            speakAndDisplay(res.speech, res.action);
          } else if (fid === "none") {
            setActiveFilter("none");
            glasses3DManagerRef.current?.setVisible(false);
            body3DManagerRef.current?.setVisible(false);
            speakAndDisplay(res.speech, res.action);
          } else {
            speakAndDisplay("I couldn't find that filter in your collection.", null);
          }
        } else if (tool === "remove_filter") {
          setActiveFilter("none");
          glasses3DManagerRef.current?.setVisible(false);
          body3DManagerRef.current?.setVisible(false);
          speakAndDisplay(res.speech, res.action);
        } else if (tool === "change_filter_scale" && typeof parameters?.scale === "number") {
          const newScale = parameters.scale;
          setGlassesScale(newScale);
          glasses3DManagerRef.current?.setSizeMultiplier(newScale);
          speakAndDisplay(res.speech, res.action);
        } else if (tool === "change_filter_position" && typeof parameters?.heightOffset === "number") {
          const dy = parameters.heightOffset;
          const nextOffset = +(heightOffset + dy).toFixed(3);
          setHeightOffset(nextOffset);
          glasses3DManagerRef.current?.setHeightOffset(nextOffset);
          speakAndDisplay(res.speech, res.action);
        } else if (tool === "set_mode" && parameters?.mode) {
          setCurrentMode(parameters.mode as DashboardMode);
          speakAndDisplay(res.speech, res.action);
        } else if (tool === "identify_object") {
          const prompt = typeof parameters?.prompt === "string" && parameters.prompt ? parameters.prompt : text;
          return await runVisualIdentification(prompt, false);
        } else {
          speakAndDisplay(res.speech, res.action);
        }
      } else {
        // General conversational response or explanation
        speakAndDisplay(res.speech, null);
      }

      return res.speech;
    } catch {
      speakAndDisplay(
        "I am having trouble connecting to the neural backend. Please ensure FastAPI is running on port 8000.",
        null
      );
    } finally {
      setIsAssistantProcessing(false);
      setExecutingStatus(null);
    }
  };

  // Main real-time vision inference and canvas rendering loop
  useEffect(() => {
    if (!isStreaming) return;

    let animId: number;
    let isProcessing = false;

    const renderLoop = async () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video && canvas && video.readyState >= 2) {
        const vw = video.videoWidth;
        const vh = video.videoHeight;

        if (canvas.width !== vw || canvas.height !== vh) {
          canvas.width = vw;
          canvas.height = vh;
        }

        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);

          if (!isProcessing) {
            isProcessing = true;
            try {
              const nowMs = performance.now();

              // ==========================================
              // MODE 1: HAND GESTURES (MediaPipe GestureRecognizer)
              // ==========================================
              if (currentMode === "gestures") {
                glasses3DManagerRef.current?.setVisible(false);
                body3DManagerRef.current?.setVisible(false);

                const recognizer = await visionManager.getGestureRecognizer();
                if (recognizer) {
                  const result = recognizer.recognizeForVideo(video, nowMs);

                  if (result.landmarks && result.landmarks.length > 0) {
                    const lms = result.landmarks[0];

                    // Classify with custom OK rule & geometry
                    const classified = classifyGesture(lms, 0.12);

                    // Draw hand skeleton & OK indicator
                    CanvasDrawer.drawHandSkeleton(ctx, lms, canvas.width, canvas.height, classified.isOK);

                    // Stability filter
                    const stable = stabilityTrackerRef.current.update(classified.gesture);

                    // Action router
                    const { action, cooldownProgress: cp } = actionTriggerRef.current.process(stable);

                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      lastTelemetryUiUpdateRef.current = nowMs;
                      setLandmarksCount(lms.length);
                      setDetectedGesture(classified.gesture);
                      setGestureConfidence(classified.confidence);
                      setStableGesture(stable);
                      setCooldownProgress(cp);
                    }

                    if (action) {
                      setActionToast(`ACTION: ${action}`);
                      if (toastTimeoutRef.current) clearTimeout(toastTimeoutRef.current);
                      toastTimeoutRef.current = window.setTimeout(() => setActionToast(null), 1400);

                      // Visible actions triggered by gestures
                      if (action === "Switch Next Filter") {
                        setActiveFilter((prev) => {
                          const idx = FILTER_CYCLE.indexOf(prev);
                          const nextIdx = (idx + 1) % FILTER_CYCLE.length;
                          return FILTER_CYCLE[nextIdx];
                        });
                      } else if (action === "Clear Overlays") {
                        setActiveFilter("none");
                        glasses3DManagerRef.current?.setVisible(false);
                        body3DManagerRef.current?.setVisible(false);
                      }
                    }
                  } else {
                    stabilityTrackerRef.current.update(GESTURE_NONE);
                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      lastTelemetryUiUpdateRef.current = nowMs;
                      setLandmarksCount(0);
                      setDetectedGesture(GESTURE_NONE);
                      setStableGesture(GESTURE_NONE);
                    }
                  }
                }
              }

              // ==========================================
              // MODE 2: FULL BODY 3D AR & POSE TRACKING
              // ==========================================
              else if (currentMode === "body" || activeFilter === "wings" || activeFilter === "military_armor") {
                glasses3DManagerRef.current?.setVisible(false);

                const poseLandmarker = await visionManager.getPoseLandmarker();
                if (poseLandmarker) {
                  const result = poseLandmarker.detectForVideo(video, nowMs);

                  if (result.landmarks && result.landmarks.length > 0) {
                    const poseLms = result.landmarks[0];

                    // Draw full body skeleton
                    CanvasDrawer.drawPoseSkeleton(ctx, poseLms, canvas.width, canvas.height);

                    // Update 3D body accessory
                    if (body3DManagerRef.current) {
                      const accessory = activeFilter === "military_armor" ? "military_armor" : "wings";
                      body3DManagerRef.current.setVisible(true);
                      void body3DManagerRef.current.setAccessory(accessory);
                      body3DManagerRef.current.updateTracking(poseLms, canvas.width, canvas.height);
                      body3DManagerRef.current.render();
                      if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                        lastTelemetryUiUpdateRef.current = nowMs;
                        setLandmarksCount(poseLms.length);
                        setBodyTelemetry(body3DManagerRef.current.getTelemetry());
                      }
                    }
                  } else {
                    if (body3DManagerRef.current) {
                      body3DManagerRef.current.setVisible(false);
                    }
                    if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                      lastTelemetryUiUpdateRef.current = nowMs;
                      setLandmarksCount(0);
                      setBodyTelemetry(null);
                    }
                  }
                }
              }

              // ==========================================
              // MODE 3: DYNAMIC 2D / 3D AR FACE FILTERS & EXPRESSIONS
              // ==========================================
              else if (currentMode === "filters") {
                body3DManagerRef.current?.setVisible(false);

                const landmarker = await visionManager.getFaceLandmarker();
                if (landmarker) {
                  const result = landmarker.detectForVideo(video, nowMs);

                  if (result.faceLandmarks && result.faceLandmarks.length > 0) {
                    const faceLms = result.faceLandmarks[0];

                    // Process Facial Blendshapes and Expression Engine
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

                    // Extract MediaPipe 4x4 rigid transformation matrix if provided
                    const matrixRaw = result.facialTransformationMatrixes?.[0]?.data ?? null;

                    const is3D = AVAILABLE_3D_MODELS.some((m) => m.id === activeFilter);

                    // 1. Real-life 3D Face Filter (WebGL with 6-DoF pose and dynamic jaw tracking)
                    if (is3D) {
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
                    } else if (activeFilter !== "none") {
                      // Hide 3D model when 2D accessory is active
                      if (glasses3DManagerRef.current) {
                        glasses3DManagerRef.current.setVisible(false);
                      }

                      // 2. 2D Filter overlays
                      const img = filterImagesRef.current[activeFilter];
                      if (img) {
                        let transform = { cx: 0, cy: 0, width: 0, angleDeg: 0 };

                        if (activeFilter === "glasses") {
                          transform = computeGlassesPlacement(faceLms, canvas.width, canvas.height);
                        } else if (activeFilter === "hat_2d") {
                          transform = computeHatPlacement(faceLms, canvas.width, canvas.height);
                        } else if (activeFilter === "mustache_2d" || activeFilter === "mustache") {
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
                            smoothed.angle
                          );
                        }
                      }
                      if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                        lastTelemetryUiUpdateRef.current = nowMs;
                        setLandmarksCount(faceLms.length);
                        setPoseTelemetry(null);
                      }
                    } else {
                      if (glasses3DManagerRef.current) {
                        glasses3DManagerRef.current.setVisible(false);
                      }
                      if (devModeRef.current && nowMs - lastTelemetryUiUpdateRef.current > 120) {
                        lastTelemetryUiUpdateRef.current = nowMs;
                        setLandmarksCount(faceLms.length);
                        setPoseTelemetry(null);
                      }
                    }
                  } else {
                    overlaySmootherRef.current.reset();
                    if (glasses3DManagerRef.current) {
                      // Run tracking with null to trigger smooth fade-out grace frames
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
              }

              // ==========================================
              // MODE 4: REAL-TIME OBJECT DETECTION (YOLOv8)
              // ==========================================
              else if (currentMode === "objects") {
                glasses3DManagerRef.current?.setVisible(false);
                body3DManagerRef.current?.setVisible(false);

                // Periodic inference every 350ms
                if (nowMs - lastScanTimestampRef.current > 350 && !isScanningObjectsRef.current) {
                  lastScanTimestampRef.current = nowMs;
                  isScanningObjectsRef.current = true;

                  const base64 = captureVideoFrameBase64(video, 512, 0.78);
                  if (base64) {
                    detectObjectsInFrame(base64, 0.28)
                      .then((res) => {
                        const dets = res.detections ?? [];
                        detectedObjectsRef.current = dets;
                        setDetectedObjects(dets);
                      })
                      .catch(() => {})
                      .finally(() => {
                        isScanningObjectsRef.current = false;
                      });
                  } else {
                    isScanningObjectsRef.current = false;
                  }
                }

                // Render current bounding boxes using ref so RAF loop never restarts on state update
                CanvasDrawer.drawObjectDetections(
                  ctx,
                  detectedObjectsRef.current,
                  canvas.width,
                  canvas.height,
                  mirrorCamera
                );
              }

              // ==========================================
              // PREVIEW MODE (Clean camera feed with no overlays)
              // ==========================================
              else {
                glasses3DManagerRef.current?.setVisible(false);
                body3DManagerRef.current?.setVisible(false);
                setLandmarksCount(0);
                setPoseTelemetry(null);
                setBodyTelemetry(null);
              }
            } catch (err) {
              // Frame dropped safely
            } finally {
              isProcessing = false;
            }
          }
        }
      }

      animId = requestAnimationFrame(renderLoop);
    };

    animId = requestAnimationFrame(renderLoop);

    return () => {
      cancelAnimationFrame(animId);
    };
  }, [isStreaming, currentMode, activeFilter, mirrorCamera]);

  const active3DModel = AVAILABLE_3D_MODELS.find((m) => m.id === activeFilter);

  return (
    <div className="dashboard-shell">
      {/* Top Bar: Brand, dynamic privacy indicators, backend health, and settings trigger */}
      <header className="top-bar">
        <div className="brand-title">
          <span className="brand-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z" />
              <circle cx="12" cy="12" r="3" />
            </svg>
          </span>
          <div className="brand-text">
            <strong>Smart Vision AI</strong>
            <span className="brand-subtitle">Jarvis Spatial AR Studio</span>
          </div>
        </div>

        <div className="status-pills">
          <span
            className={`pill ${isStreaming ? "ok" : ""}`}
            aria-label="Camera status"
          >
            {isStreaming
              ? `● Camera: LIVE (${resolution ? `${resolution.width}×${resolution.height}` : "1080p"})`
              : "Camera: STANDBY"} (RAM Only)
          </span>
          <span
            className={`pill ${voiceResponses ? "ok" : ""}`}
            aria-label="Voice Assistant status"
          >
            {voiceResponses ? "● JARVIS: READY" : "JARVIS: MUTED"}
          </span>
          <span
            className={`pill ${health?.status === "ok" ? "ok" : "error"}`}
            aria-live="polite"
          >
            {health?.status === "ok"
              ? `Backend: ONLINE (v${health.version})`
              : "Backend: OFFLINE"}
          </span>
          {devMode && (
            <span className="pill dev-badge">
              DEV DIAGNOSTICS ACTIVE
            </span>
          )}
        </div>

        <div className="top-bar-actions">
          <button
            type="button"
            className={`btn-settings-pill ${devMode ? "active" : ""}`}
            onClick={() => setDevMode(!devMode)}
            title="Toggle Developer Diagnostics"
          >
            🛠️ {devMode ? "Dev Mode" : "Normal Mode"}
          </button>
          <button
            type="button"
            className="btn-settings-pill"
            onClick={() => setIsSettingsOpen(true)}
            title="Open Application Settings"
          >
            ⚙️ Settings
          </button>
        </div>
      </header>

      {/* Mode Navigation Rail */}
      <ModeTabs
        currentMode={currentMode}
        onSelectMode={setCurrentMode}
        activeFilter={activeFilter}
        onSelectFilter={setActiveFilter}
        glassesStyle={glassesStyle}
        onSelectGlassesStyle={setGlassesStyle}
        glassesScale={glassesScale}
        onSelectGlassesScale={setGlassesScale}
        heightOffset={heightOffset}
        onSelectHeightOffset={setHeightOffset}
        depthOffset={depthOffset}
        onSelectDepthOffset={setDepthOffset}
        onResetCalibration={handleResetCalibration}
        isModelLoading={poseTelemetry?.modelLoading ?? false}
        onIdentifyObjectClick={() => void handleIdentifyObject()}
        bodyAccessory={activeFilter}
        onSelectBodyAccessory={(acc) => {
          setActiveFilter(acc);
          if (body3DManagerRef.current) {
            if (acc === "wings" || acc === "military_armor") {
              void body3DManagerRef.current.setAccessory(acc);
              body3DManagerRef.current.setVisible(true);
            } else {
              body3DManagerRef.current.setVisible(false);
            }
          }
        }}
      />

      {/* Main Stage & Right Panel */}
      <main className="main-layout">
        {/* Live Camera View with Canvas Overlays & HUD */}
        <CameraView
          videoRef={videoRef}
          canvasRef={canvasRef}
          threeCanvasRef={threeCanvasRef}
          bodyCanvasRef={bodyCanvasRef}
          isStreaming={isStreaming}
          fps={fps}
          error={cameraError}
          actionToast={actionToast}
          mirrorCamera={mirrorCamera}
          onStart={() => void startCamera(1920, 1080)}
          onStop={stopCamera}
        />

        {/* Right Assistant & Telemetry Panel */}
        <aside className="assistant-sidebar" aria-label="Assistant and Inspector">
          {/* Header switch visible only in Dev Mode */}
          {devMode && (
            <div className="sidebar-tab-switcher">
              <button
                type="button"
                className={`sidebar-tab ${rightPanelTab === "jarvis" ? "active" : ""}`}
                onClick={() => setRightPanelTab("jarvis")}
              >
                🤖 Jarvis Assistant
              </button>
              <button
                type="button"
                className={`sidebar-tab ${rightPanelTab === "telemetry" ? "active" : ""}`}
                onClick={() => setRightPanelTab("telemetry")}
              >
                📊 Diagnostics
              </button>
            </div>
          )}

          {/* Tab 1: Jarvis Conversational AI Assistant */}
          {(!devMode || rightPanelTab === "jarvis") && (
            <JarvisPanel
              onSendCommand={handleSendCommand}
              onIdentifyObject={handleIdentifyObject}
              isProcessing={isAssistantProcessing}
              voiceEnabled={voiceResponses}
              onToggleVoice={() => setVoiceResponses(!voiceResponses)}
              messages={chatMessages}
              executingStatus={executingStatus}
              onOpenSettings={() => setIsSettingsOpen(true)}
            />
          )}

          {/* Tab 2: Detailed Technical Diagnostics (Developer Mode) */}
          {devMode && rightPanelTab === "telemetry" && (
            <div className="telemetry-panel-content">
              <h3>Developer Diagnostics</h3>

              {/* Engine Status */}
              <div className="inspector-section">
                <h4>System Telemetry</h4>
                <div className="data-row">
                  <span className="label">Current Mode:</span>
                  <span className="val" style={{ color: "#06b6d4", textTransform: "capitalize" }}>
                    {currentMode}
                  </span>
                </div>
                <div className="data-row">
                  <span className="label">Display FPS:</span>
                  <span className="val">{fps > 0 ? fps.toFixed(1) : "0.0"}</span>
                </div>
                <div className="data-row">
                  <span className="label">Resolution:</span>
                  <span className="val">
                    {resolution ? `${resolution.width}x${resolution.height}` : "None"}
                  </span>
                </div>
                <div className="data-row">
                  <span className="label">Landmarks Tracked:</span>
                  <span className="val" style={{ color: landmarksCount > 0 ? "#10b981" : "#64748b" }}>
                    {landmarksCount > 0 ? `${landmarksCount} Points` : "Searching..."}
                  </span>
                </div>
              </div>

              {/* 3D Face Pose & Occlusion Telemetry */}
              {currentMode === "filters" && (
                <div className="inspector-section">
                  <h4>3D Face & 6-DoF Pose</h4>
                  <div className="data-row">
                    <span className="label">Active Model:</span>
                    <span className="val" style={{ color: "#38bdf8", fontWeight: "bold" }}>
                      {active3DModel ? `${active3DModel.icon} ${active3DModel.name}` : activeFilter}
                    </span>
                  </div>
                  {active3DModel && (
                    <>
                      <div className="data-row">
                        <span className="label">Tracking State:</span>
                        <span
                          className="val"
                          style={{ color: poseTelemetry?.isTracking ? "#10b981" : "#eab308" }}
                        >
                          {poseTelemetry?.isTracking ? "LOCKED (6-DoF)" : "Acquiring..."}
                        </span>
                      </div>
                      <div className="data-row">
                        <span className="label">Anatomical Anchor:</span>
                        <span className="val" style={{ textTransform: "capitalize" }}>
                          {poseTelemetry?.activeAnchor ?? active3DModel.anchor}
                        </span>
                      </div>
                      <div className="data-row">
                        <span className="label">Pitch / Yaw / Roll:</span>
                        <span className="val font-mono">
                          {poseTelemetry
                            ? `${poseTelemetry.pitchDeg}° / ${poseTelemetry.yawDeg}° / ${poseTelemetry.rollDeg}°`
                            : "--"}
                        </span>
                      </div>
                      <div className="data-row">
                        <span className="label">Dynamic Scale:</span>
                        <span className="val font-mono">
                          {poseTelemetry?.scale ? `${poseTelemetry.scale} px` : "--"}
                        </span>
                      </div>
                      <div className="data-row">
                        <span className="label">Skull Occlusion:</span>
                        <span className="val" style={{ color: "#10b981" }}>
                          ACTIVE (ColorWrite: False)
                        </span>
                      </div>
                    </>
                  )}
                </div>
              )}

              {/* Facial Expressions & Blendshapes */}
              {currentMode === "filters" && (
                <div className="inspector-section">
                  <h4>Facial Expression Engine</h4>
                  <div className="data-row">
                    <span className="label">Dominant Expression:</span>
                    <span className="val" style={{ color: "#38bdf8", textTransform: "capitalize" }}>
                      {expressionStates.primaryExpression}
                    </span>
                  </div>
                  <div className="data-row">
                    <span className="label">Smile Score:</span>
                    <span className="val">{Math.round(expressionScores.smile * 100)}%</span>
                  </div>
                  <div className="data-row">
                    <span className="label">Mouth / Jaw Open:</span>
                    <span className="val">{Math.round(expressionScores.mouthOpen * 100)}%</span>
                  </div>
                  <div className="data-row">
                    <span className="label">Eyebrow Raise:</span>
                    <span className="val">{Math.round(expressionScores.browRaise * 100)}%</span>
                  </div>
                  <div className="data-row">
                    <span className="label">Blink State:</span>
                    <span className="val">
                      {expressionStates.isBlinking
                        ? "Blinking"
                        : expressionStates.isWinkingLeft
                        ? "Wink (L)"
                        : expressionStates.isWinkingRight
                        ? "Wink (R)"
                        : "Open"}
                    </span>
                  </div>
                </div>
              )}

              {/* Body Tracking Telemetry */}
              {(currentMode === "body" || activeFilter === "wings" || activeFilter === "military_armor") && (
                <div className="inspector-section">
                  <h4>Body Pose Telemetry (33 Joints)</h4>
                  <div className="data-row">
                    <span className="label">Body Tracking:</span>
                    <span
                      className="val"
                      style={{ color: bodyTelemetry?.isTracking ? "#10b981" : "#64748b" }}
                    >
                      {bodyTelemetry?.isTracking ? "LOCKED" : "Searching..."}
                    </span>
                  </div>
                  <div className="data-row">
                    <span className="label">Shoulder Width:</span>
                    <span className="val font-mono">
                      {bodyTelemetry?.shoulderWidthPx ? `${bodyTelemetry.shoulderWidthPx} px` : "--"}
                    </span>
                  </div>
                  <div className="data-row">
                    <span className="label">Torso Height:</span>
                    <span className="val font-mono">
                      {bodyTelemetry?.torsoHeightPx ? `${bodyTelemetry.torsoHeightPx} px` : "--"}
                    </span>
                  </div>
                  <div className="data-row">
                    <span className="label">Active Accessory:</span>
                    <span className="val" style={{ textTransform: "capitalize", color: "#a855f7" }}>
                      {bodyTelemetry?.activeAccessory ?? activeFilter}
                    </span>
                  </div>
                </div>
              )}

              {/* Hand Gesture Telemetry */}
              {currentMode === "gestures" && (
                <div className="inspector-section">
                  <h4>Hand Gesture Telemetry</h4>
                  <div className="data-row">
                    <span className="label">Detected:</span>
                    <span className="val">{detectedGesture}</span>
                  </div>
                  <div className="data-row">
                    <span className="label">Confidence:</span>
                    <span className="val">{Math.round(gestureConfidence * 100)}%</span>
                  </div>
                  <div className="data-row">
                    <span className="label">Locked (5/7 Frames):</span>
                    <span
                      className="val"
                      style={{ color: stableGesture !== GESTURE_NONE ? "#10b981" : "#64748b" }}
                    >
                      {stableGesture === GESTURE_OK ? "OK (Custom Pinch)" : stableGesture}
                    </span>
                  </div>
                  <div className="data-row">
                    <span className="label">Action Cooldown:</span>
                    <span className="val">
                      {cooldownProgress >= 1.0 ? "Ready" : `${Math.round(cooldownProgress * 100)}%`}
                    </span>
                  </div>
                </div>
              )}

              {/* Live Object Detection Telemetry */}
              {currentMode === "objects" && (
                <div className="inspector-section">
                  <h4>Object Recognition Telemetry</h4>
                  <div className="data-row">
                    <span className="label">Visible Items:</span>
                    <span className="val" style={{ color: detectedObjects.length > 0 ? "#10b981" : "#64748b" }}>
                      {detectedObjects.length}
                    </span>
                  </div>
                  <div className="data-row">
                    <span className="label">Labels:</span>
                    <span className="val">
                      {detectedObjects.length > 0
                        ? detectedObjects.map((d) => `${d.label} (${Math.round(d.confidence * 100)}%)`).join(", ")
                        : "Scanning..."}
                    </span>
                  </div>
                </div>
              )}

              {/* Backend Connectivity */}
              <div className="inspector-section">
                <h4>Backend & Vision AI</h4>
                <div className="data-row">
                  <span className="label">FastAPI Service:</span>
                  <span className="val">{health?.service || "Connecting..."}</span>
                </div>
                <div className="data-row">
                  <span className="label">YOLOv8 Objects:</span>
                  <span
                    className="val"
                    style={{ color: health?.object_model_ready ? "#10b981" : "#eab308" }}
                  >
                    {health?.object_model_ready ? "READY (yolov8n.pt)" : "Initializing..."}
                  </span>
                </div>
                <div className="data-row">
                  <span className="label">Cloud Multimodal:</span>
                  <span className="val">
                    {health?.allow_cloud_vision ? "Enabled (Gemini API)" : "Offline Heuristics"}
                  </span>
                </div>
              </div>

              {/* Action Tools Log (Developer Mode Only) */}
              <div className="inspector-section">
                <h4>Agent Tool Traces (Developer Diagnostics)</h4>
                {chatMessages.filter((m) => m.action).length === 0 ? (
                  <p style={{ fontSize: "0.8rem", color: "#64748b" }}>No tool calls dispatched yet.</p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                    {chatMessages
                      .filter((m) => m.action)
                      .slice(-3)
                      .map((m) => (
                        <div
                          key={m.id}
                          style={{
                            background: "rgba(15, 23, 42, 0.72)",
                            border: "1px solid rgba(56, 189, 248, 0.22)",
                            padding: "0.45rem 0.65rem",
                            borderRadius: "0.45rem",
                            fontSize: "0.76rem",
                          }}
                        >
                          <div style={{ fontWeight: 700, color: "#38bdf8" }}>⚡ {m.action?.tool}</div>
                          <div style={{ fontFamily: "monospace", color: "#cbd5e1", marginTop: "2px" }}>
                            {JSON.stringify(m.action?.parameters)}
                          </div>
                        </div>
                      ))}
                  </div>
                )}
              </div>

              {backendError && (
                <div className="camera-error-toast" role="alert">
                  <strong>Backend Warning:</strong> {backendError}
                </div>
              )}

              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void checkBackend()}
                disabled={checking}
                style={{ width: "100%", marginTop: "8px" }}
              >
                {checking ? "Checking..." : "↻ Recheck Backend"}
              </button>
            </div>
          )}
        </aside>
      </main>

      {/* Application Settings Modal */}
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
        voiceResponses={voiceResponses}
        onToggleVoiceResponses={() => setVoiceResponses(!voiceResponses)}
      />
    </div>
  );
}

export default App;
