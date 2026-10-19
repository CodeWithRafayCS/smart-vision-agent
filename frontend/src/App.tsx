import { useEffect, useRef, useState } from "react";
import { fetchBackendHealth, HealthResponse } from "./api/client";
import { useCamera } from "./hooks/useCamera";
import { CameraView } from "./components/CameraView";
import { DashboardMode, FilterType, ModeTabs } from "./components/ModeTabs";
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
import "./styles/app.css";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [checking, setChecking] = useState<boolean>(false);

  // Vision Assistant Modes & Filters
  const [currentMode, setCurrentMode] = useState<DashboardMode>("gestures");
  const [activeFilter, setActiveFilter] = useState<FilterType>("glasses");

  // Telemetry state
  const [detectedGesture, setDetectedGesture] = useState<string>(GESTURE_NONE);
  const [gestureConfidence, setGestureConfidence] = useState<number>(0);
  const [stableGesture, setStableGesture] = useState<string>(GESTURE_NONE);
  const [actionToast, setActionToast] = useState<string | null>(null);
  const [cooldownProgress, setCooldownProgress] = useState<number>(1.0);
  const [landmarksCount, setLandmarksCount] = useState<number>(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const toastTimeoutRef = useRef<number | null>(null);

  // Client-side trackers
  const stabilityTrackerRef = useRef(new ClientGestureStabilityTracker(7, 5));
  const actionTriggerRef = useRef(new ClientGestureActionTrigger(0.65));
  const overlaySmootherRef = useRef(new ClientOverlaySmoother());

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

  // Preload AR filter PNGs
  useEffect(() => {
    const assets: Record<string, string> = {
      glasses: "/filters/glasses.png",
      hat: "/filters/hat.png",
      mustache: "/filters/mustache.png",
    };

    for (const [key, path] of Object.entries(assets)) {
      const img = new Image();
      img.src = path;
      filterImagesRef.current[key] = img;
    }
  }, []);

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

              // Mode 1: Hand Gestures (Phase 3)
              if (currentMode === "gestures") {
                const recognizer = await visionManager.getGestureRecognizer();
                if (recognizer) {
                  const result = recognizer.recognizeForVideo(video, nowMs);

                  if (result.landmarks && result.landmarks.length > 0) {
                    const lms = result.landmarks[0];
                    setLandmarksCount(lms.length);

                    // Classify with custom OK rule & geometry
                    const classified = classifyGesture(lms, 0.12);
                    setDetectedGesture(classified.gesture);
                    setGestureConfidence(classified.confidence);

                    // Draw hand skeleton & OK indicator
                    CanvasDrawer.drawHandSkeleton(ctx, lms, canvas.width, canvas.height, classified.isOK);

                    // Stability filter
                    const stable = stabilityTrackerRef.current.update(classified.gesture);
                    setStableGesture(stable);

                    // Action router
                    const { action, cooldownProgress: cp } = actionTriggerRef.current.process(stable);
                    setCooldownProgress(cp);

                    if (action) {
                      setActionToast(`ACTION: ${action}`);
                      if (toastTimeoutRef.current) clearTimeout(toastTimeoutRef.current);
                      toastTimeoutRef.current = window.setTimeout(() => setActionToast(null), 1400);

                      // Visible actions triggered by gestures
                      if (action === "Switch Next Filter") {
                        setActiveFilter((prev) =>
                          prev === "glasses" ? "hat" : prev === "hat" ? "mustache" : "glasses"
                        );
                      } else if (action === "Clear Overlays") {
                        setActiveFilter("none");
                      }
                    }
                  } else {
                    setLandmarksCount(0);
                    setDetectedGesture(GESTURE_NONE);
                    stabilityTrackerRef.current.update(GESTURE_NONE);
                    setStableGesture(GESTURE_NONE);
                  }
                }
              }

              // Mode 2: AR Face Filters (Phase 4)
              else if (currentMode === "filters") {
                const landmarker = await visionManager.getFaceLandmarker();
                if (landmarker) {
                  const result = landmarker.detectForVideo(video, nowMs);

                  if (result.faceLandmarks && result.faceLandmarks.length > 0) {
                    const faceLms = result.faceLandmarks[0];
                    setLandmarksCount(faceLms.length);

                    if (activeFilter !== "none") {
                      const img = filterImagesRef.current[activeFilter];
                      if (img) {
                        let transform = { cx: 0, cy: 0, width: 0, angleDeg: 0 };

                        if (activeFilter === "glasses") {
                          transform = computeGlassesPlacement(faceLms, canvas.width, canvas.height);
                        } else if (activeFilter === "hat") {
                          transform = computeHatPlacement(faceLms, canvas.width, canvas.height);
                        } else if (activeFilter === "mustache") {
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
                    }
                  } else {
                    setLandmarksCount(0);
                    overlaySmootherRef.current.reset();
                  }
                }
              } else {
                setLandmarksCount(0);
              }
            } catch (err) {
              // Ignore occasional frame drop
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
  }, [isStreaming, currentMode, activeFilter]);

  return (
    <div className="dashboard-shell">
      {/* Top Bar: project name, dynamic privacy indicators, and backend connection */}
      <header className="top-bar">
        <div className="brand-title">
          <span>👁</span> Smart Vision Agent
        </div>
        <div className="status-pills">
          <span
            className={`pill ${isStreaming ? "ok" : ""}`}
            aria-label="Camera status"
          >
            {isStreaming ? "● Camera: ACTIVE" : "Camera: OFF"} (RAM Only)
          </span>
          <span className="pill" aria-label="Microphone status">
            Mic: OFF (Push-to-talk)
          </span>
          <span
            className={`pill ${health?.status === "ok" ? "ok" : "error"}`}
            aria-live="polite"
          >
            {health?.status === "ok"
              ? `Backend: ONLINE (v${health.version})`
              : "Backend: OFFLINE"}
          </span>
        </div>
      </header>

      {/* Mode Navigation Rail */}
      <ModeTabs
        currentMode={currentMode}
        onSelectMode={setCurrentMode}
        activeFilter={activeFilter}
        onSelectFilter={setActiveFilter}
      />


      {/* Main Stage & Right Inspector */}
      <main className="main-layout">
        {/* Live Camera View with Canvas Overlay & HUD */}
        <CameraView
          videoRef={videoRef}
          canvasRef={canvasRef}
          isStreaming={isStreaming}
          fps={fps}
          resolution={resolution}
          error={cameraError}
          currentMode={currentMode}
          actionToast={actionToast}
          onStart={() => void startCamera(1280, 720)}
          onStop={stopCamera}
        />

        {/* Inspector Panel */}
        <aside className="inspector-panel" aria-label="Inspector panel">
          <h3>Telemetry Inspector</h3>

          <div className="inspector-section">
            <h4>Active Vision Mode</h4>
            <div className="data-row">
              <span className="label">Current Mode:</span>
              <span className="val" style={{ color: "#2563eb", textTransform: "capitalize" }}>
                {currentMode}
              </span>
            </div>
            <div className="data-row">
              <span className="label">Camera State:</span>
              <span className="val" style={{ color: isStreaming ? "#16a34a" : "#6b7280" }}>
                {isStreaming ? "STREAMING" : "IDLE"}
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
          </div>

          {currentMode === "gestures" && (
            <div className="inspector-section">
              <h4>Hand Gestures (Phase 3)</h4>
              <div className="data-row">
                <span className="label">Detected:</span>
                <span className="val">{detectedGesture}</span>
              </div>
              <div className="data-row">
                <span className="label">Confidence:</span>
                <span className="val">{Math.round(gestureConfidence * 100)}%</span>
              </div>
              <div className="data-row">
                <span className="label">Locked (5/7):</span>
                <span
                  className="val"
                  style={{ color: stableGesture !== GESTURE_NONE ? "#16a34a" : "#6b7280" }}
                >
                  {stableGesture === GESTURE_OK ? "OK (Custom Rule)" : stableGesture}
                </span>
              </div>
              <div className="data-row">
                <span className="label">Cooldown:</span>
                <span className="val">
                  {cooldownProgress >= 1.0 ? "Ready" : `${Math.round(cooldownProgress * 100)}%`}
                </span>
              </div>
              <div className="cooldown-bar-bg">
                <div
                  className="cooldown-bar-fill"
                  style={{ width: `${Math.round(cooldownProgress * 100)}%` }}
                />
              </div>
            </div>
          )}

          {currentMode === "filters" && (
            <div className="inspector-section">
              <h4>AR Face Filter (Phase 4)</h4>
              <div className="data-row">
                <span className="label">Active Filter:</span>
                <span className="val" style={{ textTransform: "capitalize" }}>
                  {activeFilter}
                </span>
              </div>
              <div className="data-row">
                <span className="label">Face Mesh:</span>
                <span className="val" style={{ color: landmarksCount > 0 ? "#16a34a" : "#6b7280" }}>
                  {landmarksCount > 0 ? `${landmarksCount} Points (Locked)` : "Searching..."}
                </span>
              </div>
              <div className="data-row">
                <span className="label">Jitter Filter:</span>
                <span className="val">Adaptive EMA (Active)</span>
              </div>
            </div>
          )}

          <div className="inspector-section">
            <h4>Backend Readiness</h4>
            <div className="data-row">
              <span className="label">Service:</span>
              <span className="val">{health?.service || "Connecting..."}</span>
            </div>
            <div className="data-row">
              <span className="label">Status:</span>
              <span
                className="val"
                style={{ color: health?.status === "ok" ? "#16a34a" : "#dc2626" }}
              >
                {health?.status === "ok" ? "OK (200)" : "Unreachable"}
              </span>
            </div>
            <div className="data-row">
              <span className="label">Snapshot API:</span>
              <span className="val" style={{ color: "#16a34a" }}>/detect/gesture</span>
            </div>
          </div>

          {backendError && (
            <div className="camera-error-toast" role="alert">
              <strong>Backend Error:</strong> {backendError}
            </div>
          )}

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void checkBackend()}
            disabled={checking}
          >
            {checking ? "Checking..." : "↻ Recheck Backend"}
          </button>
        </aside>
      </main>
    </div>
  );
}

export default App;
