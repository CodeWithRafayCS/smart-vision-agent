// Ultra-compact MediaPipe Tasks bar (model chips collapsed behind Details so camera stays clear).
import { useCallback, useEffect, useState } from "react";
import {
  fetchMediaPipeStatus,
  isBackendAvailable,
  MediaPipeFaceDetectResponse,
  MediaPipeStatusResponse,
} from "../../api/client";
import { getBrowserMediaPipeStatus } from "../../vision/browserVisionEngine";

export type SelfieBgMode = "off" | "blur" | "violet";

interface MediaPipeLabProps {
  bgMode: SelfieBgMode;
  onSetBgMode: (mode: SelfieBgMode) => void;
  bgStatus: string | null;
  faceResult: MediaPipeFaceDetectResponse | null;
  detectingFaces: boolean;
  error: string | null;
  onDetectFaces: () => Promise<void>;
  onClear: () => void;
}

export function MediaPipeLab({
  bgMode,
  onSetBgMode,
  bgStatus,
  faceResult,
  detectingFaces,
  error,
  onDetectFaces,
  onClear,
}: MediaPipeLabProps) {
  const [status, setStatus] = useState<MediaPipeStatusResponse | null>(null);
  const [showModels, setShowModels] = useState(false);

  const loadStatus = useCallback(async () => {
    if (!isBackendAvailable()) {
      setStatus(getBrowserMediaPipeStatus());
      return;
    }
    try {
      setStatus(await fetchMediaPipeStatus());
    } catch {
      setStatus(getBrowserMediaPipeStatus());
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const modelEntries = status ? Object.entries(status.models) : [];
  const readyCount = modelEntries.filter(([, i]) => i.available).length;

  return (
    <section className="yolo-lab" aria-label="MediaPipe Tasks Lab">
      <div className="yolo-lab-head">
        <div>
          <strong>MEDIAPIPE</strong>
          <span className="yolo-lab-meta">
            {status?.mediapipe_version
              ? `v${status.mediapipe_version} · ${readyCount}/${modelEntries.length} local`
              : "local"}
            {bgStatus ? ` · ${bgStatus}` : ""}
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
          {(bgMode !== "off" || faceResult) && (
            <button type="button" className="mira-drawer-btn" onClick={onClear}>
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="yolo-lab-actions" style={{ marginBottom: showModels || error || faceResult ? 6 : 0 }}>
        <button
          type="button"
          className={`mira-drawer-btn ${bgMode === "blur" ? "active" : ""}`}
          aria-pressed={bgMode === "blur"}
          onClick={() => onSetBgMode(bgMode === "blur" ? "off" : "blur")}
        >
          {bgMode === "blur" ? "● Blur ON" : "Studio Blur"}
        </button>
        <button
          type="button"
          className={`mira-drawer-btn ${bgMode === "violet" ? "active" : ""}`}
          aria-pressed={bgMode === "violet"}
          onClick={() => onSetBgMode(bgMode === "violet" ? "off" : "violet")}
        >
          {bgMode === "violet" ? "● Violet ON" : "Violet Backdrop"}
        </button>
        <button
          type="button"
          className="mira-drawer-btn yolo-run-btn"
          disabled={detectingFaces}
          onClick={() => void onDetectFaces()}
        >
          {detectingFaces ? "Scanning…" : "Detect Faces"}
        </button>
      </div>

      {showModels && status && (
        <div className="yolo-task-grid">
          {modelEntries.map(([key, info]) => (
            <div key={key} className={`yolo-task-chip ${info.available ? "ready" : "miss"}`}>
              <span>{key.replace(/_/g, " ").toUpperCase()}</span>
              <small>{info.available ? `${info.size_kb ?? "?"} KB local` : "missing"}</small>
            </div>
          ))}
        </div>
      )}

      {error && (
        <div className="yolo-lab-error" role="alert">
          {error}
        </div>
      )}

      {faceResult && (
        <div className="yolo-result-panel">
          <strong>
            BlazeFace: {faceResult.count} face{faceResult.count === 1 ? "" : "s"} ({faceResult.latency_ms} ms)
          </strong>
        </div>
      )}
    </section>
  );
}
