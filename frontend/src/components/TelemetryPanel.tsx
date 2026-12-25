import { DetectedObjectItem, HealthResponse } from "../api/client";
import { BodyTelemetry } from "../vision/body3DManager";
import { ExpressionScores, ExpressionStates } from "../vision/expressionEngine";
import { Model3DConfig } from "../vision/filterCatalog";
import { GESTURE_NONE, GESTURE_OK } from "../vision/gestureRules";
import { HeadPoseTelemetry } from "../vision/glasses3DManager";
import { ChatMessageItem } from "./JarvisPanel";
import { DashboardMode } from "./ModeTabs";

interface TelemetryPanelProps {
  currentMode: DashboardMode;
  fps: number;
  resolution: { width: number; height: number } | null;
  landmarksCount: number;
  activeFilter: string;
  active3DModel?: Model3DConfig;
  poseTelemetry: HeadPoseTelemetry | null;
  expressionScores: ExpressionScores;
  expressionStates: ExpressionStates;
  bodyTelemetry: BodyTelemetry | null;
  detectedGesture: string;
  gestureConfidence: number;
  stableGesture: string;
  cooldownProgress: number;
  detectedObjects: DetectedObjectItem[];
  health: HealthResponse | null;
  chatMessages: ChatMessageItem[];
  backendError: string | null;
  checking: boolean;
  onRecheckBackend: () => void;
}

export function TelemetryPanel({
  currentMode,
  fps,
  resolution,
  landmarksCount,
  activeFilter,
  active3DModel,
  poseTelemetry,
  expressionScores,
  expressionStates,
  bodyTelemetry,
  detectedGesture,
  gestureConfidence,
  stableGesture,
  cooldownProgress,
  detectedObjects,
  health,
  chatMessages,
  backendError,
  checking,
  onRecheckBackend,
}: TelemetryPanelProps) {
  return (
    <div className="telemetry-panel-content">
      <h3>Developer Diagnostics</h3>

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

      {currentMode === "filters" && (
        <div className="inspector-section">
          <h4>3D Face & Head Pose</h4>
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
                  {poseTelemetry?.isTracking ? "LOCKED (Landmarks)" : "Acquiring..."}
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

      <div className="inspector-section">
        <h4>Backend & Vision AI</h4>
        <div className="data-row">
          <span className="label">FastAPI Service:</span>
          <span className="val">{health?.service || "Connecting..."}</span>
        </div>
        <div className="data-row">
          <span className="label">YOLO Objects:</span>
          <span
            className="val"
            style={{ color: health?.object_model_ready ? "#10b981" : "#eab308" }}
          >
            {health?.object_model_ready
              ? `READY (${(health.object_model_name || "yolov8n.pt").split(/[/\\]/).pop()})`
              : "Initializing..."}
          </span>
        </div>
        <div className="data-row">
          <span className="label">Local OCR:</span>
          <span
            className="val"
            style={{ color: health?.ocr_ready ? "#10b981" : "#eab308" }}
          >
            {health?.ocr_ready ? `READY (${health.ocr_engine || "local"})` : "Unavailable"}
          </span>
        </div>
        <div className="data-row">
          <span className="label">Cloud Multimodal:</span>
          <span className="val">
            {health?.allow_cloud_vision ? "Enabled (Gemini API)" : "Offline Heuristics"}
          </span>
        </div>
      </div>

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
        onClick={onRecheckBackend}
        disabled={checking}
        style={{ width: "100%", marginTop: "8px" }}
      >
        {checking ? "Checking..." : "↻ Recheck Backend"}
      </button>
    </div>
  );
}
