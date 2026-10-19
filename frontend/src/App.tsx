import { useEffect, useState } from "react";
import { fetchBackendHealth, HealthResponse } from "./api/client";
import "./styles/app.css";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState<boolean>(false);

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
      {/* Top Bar: project name, privacy indicators, and backend connection status */}
      <header className="top-bar">
        <div className="brand-title">Smart Vision Agent</div>
        <div className="status-pills">
          <span className="pill" aria-label="Camera status">
            Camera: OFF (Frames never stored)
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
        <section className="camera-stage" aria-label="Camera stage">
          <h2>Phase 1 — Environment Setup Ready</h2>
          <p style={{ marginTop: "0.5rem", color: "#9ca3af", maxWidth: "520px" }}>
            Camera stream stays off until explicitly started. Phases 2–9 will
            first be built as standalone Python/OpenCV prototypes in{" "}
            <code>/prototypes</code>.
          </p>
        </section>

        <aside className="inspector-panel" aria-label="Inspector panel">
          <h3>System Readiness</h3>
          <p style={{ fontSize: "0.9rem", color: "#4b5563" }}>
            Checks <code>GET http://localhost:8000/health</code> via strict CORS.
          </p>

          {health && (
            <div style={{ fontSize: "0.9rem", lineHeight: 1.6 }}>
              <div>
                <strong>Status:</strong> {health.status}
              </div>
              <div>
                <strong>Service:</strong> {health.service}
              </div>
              <div>
                <strong>YOLO Ready:</strong>{" "}
                {health.object_model_ready ? "Yes" : "No (Phase 6)"}
              </div>
              <div>
                <strong>Cloud Vision:</strong>{" "}
                {health.allow_cloud_vision ? "Enabled" : "Disabled (Offline MVP)"}
              </div>
            </div>
          )}

          {error && (
            <div style={{ color: "#dc2626", fontSize: "0.9rem" }}>
              <strong>Connection Error:</strong> {error}
            </div>
          )}

          <button
            type="button"
            className="btn"
            onClick={() => void checkBackend()}
            disabled={checking}
          >
            {checking ? "Checking..." : "Recheck Backend /health"}
          </button>
        </aside>
      </main>
    </div>
  );
}

export default App;
