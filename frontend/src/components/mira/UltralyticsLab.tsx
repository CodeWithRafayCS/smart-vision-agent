// Integrated YOLO26 Multi-Task Lab synced with JARVIS voice commands & live camera overlay.
import { useCallback, useEffect, useState } from "react";
import {
  fetchUltralyticsStatus,
  isBackendAvailable,
  UltralyticsClassifyResponse,
  UltralyticsPoseResponse,
  UltralyticsSegmentResponse,
  UltralyticsStatusResponse,
} from "../../api/client";
import { getBrowserUltralyticsStatus } from "../../vision/browserVisionEngine";

export type YoloTask = "segment" | "pose" | "classify";
export type YoloLiveMode = "off" | "segment" | "pose";

interface UltralyticsLabProps {
  liveMode: YoloLiveMode;
  onSetLiveMode: (mode: YoloLiveMode) => void;
  runningTask: YoloTask | null;
  error: string | null;
  segResult: UltralyticsSegmentResponse | null;
  poseResult: UltralyticsPoseResponse | null;
  clsResult: UltralyticsClassifyResponse | null;
  activeResultTask: YoloTask | null;
  onRunTask: (task: YoloTask) => Promise<void>;
  onClearOverlay: () => void;
}

export function UltralyticsLab({
  liveMode,
  onSetLiveMode,
  runningTask,
  error,
  segResult,
  poseResult,
  clsResult,
  activeResultTask,
  onRunTask,
  onClearOverlay,
}: UltralyticsLabProps) {
  const [status, setStatus] = useState<UltralyticsStatusResponse | null>(null);
  const [showModels, setShowModels] = useState(false);

  const loadStatus = useCallback(async () => {
    if (!isBackendAvailable()) {
      setStatus(getBrowserUltralyticsStatus());
      return;
    }
    try {
      const res = await fetchUltralyticsStatus();
      setStatus(res);
    } catch {
      setStatus(getBrowserUltralyticsStatus());
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus, activeResultTask]);

  const taskKeys = status ? Object.keys(status.tasks) : [];
  const readyCount = status ? taskKeys.filter((k) => status.tasks[k]?.weight_present).length : 0;

  return (
    <section className="yolo-lab" aria-label="YOLO26 Multi-Task Lab">
      <div className="yolo-lab-head">
        <div>
          <strong>YOLO26</strong>
          <span className="yolo-lab-meta">
            {status?.ultralytics_version
              ? `v${status.ultralytics_version} · ${readyCount}/${taskKeys.length} local`
              : "local"}
          </span>
        </div>
        <div style={{ display: "inline-flex", gap: 5 }}>
          <button
            type="button"
            className="mira-drawer-btn"
            onClick={() => setShowModels((p) => !p)}
          >
            {showModels ? "Hide Models" : "Models"}
          </button>
          {(liveMode !== "off" || activeResultTask) && (
            <button type="button" className="mira-drawer-btn" onClick={onClearOverlay}>
              Clear
            </button>
          )}
        </div>
      </div>

      {showModels && status && (
        <div className="yolo-task-grid">
          {taskKeys.map((t) => {
            const info = status.tasks[t];
            return (
              <div key={t} className={`yolo-task-chip ${info?.weight_present ? "ready" : "miss"}`}>
                <span>{t.toUpperCase()}</span>
                <small>
                  {info?.weight_present
                    ? `${info.filename} (${info.size_mb ?? "?"} MB)`
                    : "missing"}
                </small>
              </div>
            );
          })}
        </div>
      )}

      <div className="yolo-lab-actions">
        <button
          type="button"
          className="mira-drawer-btn yolo-run-btn"
          disabled={runningTask !== null}
          onClick={() => void onRunTask("segment")}
        >
          {runningTask === "segment" ? "Running…" : "Segment Now"}
        </button>
        <button
          type="button"
          className={`mira-drawer-btn ${liveMode === "segment" ? "active" : ""}`}
          aria-pressed={liveMode === "segment"}
          onClick={() => onSetLiveMode(liveMode === "segment" ? "off" : "segment")}
        >
          {liveMode === "segment" ? "● Live Masks ON" : "Live Masks"}
        </button>
        <button
          type="button"
          className="mira-drawer-btn yolo-run-btn"
          disabled={runningTask !== null}
          onClick={() => void onRunTask("pose")}
        >
          {runningTask === "pose" ? "Running…" : "Pose Now"}
        </button>
        <button
          type="button"
          className={`mira-drawer-btn ${liveMode === "pose" ? "active" : ""}`}
          aria-pressed={liveMode === "pose"}
          onClick={() => onSetLiveMode(liveMode === "pose" ? "off" : "pose")}
        >
          {liveMode === "pose" ? "● Live Pose ON" : "Live Pose"}
        </button>
        <button
          type="button"
          className="mira-drawer-btn yolo-run-btn"
          disabled={runningTask !== null}
          onClick={() => void onRunTask("classify")}
        >
          {runningTask === "classify" ? "Running…" : "Classify Now"}
        </button>
      </div>

      {error && (
        <div className="yolo-lab-error" role="alert">
          {error}
        </div>
      )}

      {activeResultTask && (
        <div className="yolo-result-panel">
          {activeResultTask === "segment" && segResult && (
            <>
              <strong>
                Segmentation: {segResult.count} mask{segResult.count === 1 ? "" : "s"} ({segResult.latency_ms} ms)
              </strong>
              <ul>
                {segResult.instances.length === 0 ? (
                  <li>No objects segmented in this frame.</li>
                ) : (
                  segResult.instances.slice(0, 8).map((item, i) => (
                    <li key={`${item.label}-${i}`}>
                      {item.label} — {(item.confidence * 100).toFixed(0)}% ({item.polygon.length} pts)
                    </li>
                  ))
                )}
              </ul>
            </>
          )}
          {activeResultTask === "pose" && poseResult && (
            <>
              <strong>
                Pose: {poseResult.count} person{poseResult.count === 1 ? "" : "s"} ({poseResult.latency_ms} ms)
              </strong>
              <ul>
                {poseResult.poses.length === 0 ? (
                  <li>No body pose detected in this frame.</li>
                ) : (
                  poseResult.poses.map((p, i) => (
                    <li key={i}>
                      Person #{i + 1} — {(p.confidence * 100).toFixed(0)}% (
                      {p.keypoints.filter((k) => (k.confidence ?? 0) >= 0.35).length}/17 keypoints visible)
                    </li>
                  ))
                )}
              </ul>
            </>
          )}
          {activeResultTask === "classify" && clsResult && (
            <>
              <strong>Classification ({clsResult.latency_ms} ms)</strong>
              <ul>
                {clsResult.predictions.map((pred) => (
                  <li key={pred.class_id} className="yolo-cls-row">
                    <span>{pred.label}</span>
                    <span>{(pred.confidence * 100).toFixed(1)}%</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </section>
  );
}
