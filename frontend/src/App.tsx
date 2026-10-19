import { useEffect, useState } from "react";
import { fetchBackendHealth, HealthResponse } from "./api/client";
import { useCamera } from "./hooks/useCamera";
import { CameraView } from "./components/CameraView";
import "./styles/app.css";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState<boolean>(false);

  const {
    videoRef,
    isStreaming,
    error: cameraError,
    resolution,
    fps,
    startCamera,
    stopCamera,
  } = useCamera(30);

  async function checkBackend() {
    setChecking(true);
    setError(null);
    try {
      const data = await fetchBackendHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setError(err instanceof Error ? err.message : "Backend unreachable");
    } finally {
      setChecking(false);
    }
  }

  useEffect(() => {
    void checkBackend();
  }, []);

  return (
    <div className="dashboard-shell">
      {/* Top Bar: project name, dynamic privacy indicators, and backend connection */}
      <header className="top-bar">
        <div className="brand-title">Smart Vision Agent</div>
        <div className="status-pills">
          <span
            className={`pill ${isStreaming ? "ok" : ""}`}
            aria-label="Camera status"
          >
            {isStreaming ? "● Camera: ACTIVE" : "Camera: OFF"} (Never stored)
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

      {/* Main Stage & Right Inspector */}
      <main className="main-layout">
        {/* Live Camera View with horizontal mirroring & HUD */}
        <CameraView
          videoRef={videoRef}
          isStreaming={isStreaming}
          fps={fps}
          resolution={resolution}
          error={cameraError}
          onStart={() => void startCamera(1280, 720)}
          onStop={stopCamera}
        />

        {/* Inspector Panel */}
        <aside className="inspector-panel" aria-label="Inspector panel">
          <h3>System Inspector</h3>

          <div className="inspector-section">
            <h4>Camera Pipeline</h4>
            <div className="data-row">
              <span className="label">State:</span>
              <span className="val" style={{ color: isStreaming ? "#16a34a" : "#6b7280" }}>
                {isStreaming ? "ACTIVE" : "IDLE"}
              </span>
            </div>
            <div className="data-row">
              <span className="label">Mirroring:</span>
              <span className="val">Horizontal (Selfie)</span>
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
              <span className="label">Frame Storage:</span>
              <span className="val" style={{ color: "#16a34a" }}>0 bytes (RAM only)</span>
            </div>
          </div>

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
              <span className="label">YOLO Model:</span>
              <span className="val">
                {health?.object_model_ready ? "Ready" : "Standby (Phase 6)"}
              </span>
            </div>
            <div className="data-row">
              <span className="label">Cloud Vision:</span>
              <span className="val">
                {health?.allow_cloud_vision ? "Enabled" : "Disabled (Offline MVP)"}
              </span>
            </div>
          </div>

          {error && (
            <div className="camera-error-toast" role="alert">
              <strong>Backend Error:</strong> {error}
            </div>
          )}

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void checkBackend()}
            disabled={checking}
          >
            {checking ? "Checking..." : "↻ Recheck Backend /health"}
          </button>
        </aside>
      </main>
    </div>
  );
}

export default App;
