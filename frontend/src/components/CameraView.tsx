import React from "react";
import { CameraResolution } from "../hooks/useCamera";
import { DashboardMode } from "./ModeTabs";

interface CameraViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  isStreaming: boolean;
  fps: number;
  resolution: CameraResolution | null;
  error: string | null;
  currentMode: DashboardMode;
  actionToast: string | null;
  onStart: () => void;
  onStop: () => void;
}

export function CameraView({
  videoRef,
  canvasRef,
  isStreaming,
  fps,
  resolution,
  error,
  currentMode,
  actionToast,
  onStart,
  onStop,
}: CameraViewProps) {
  return (
    <section className="camera-stage-container" aria-label="Camera stage">
      <div className="camera-stage">
        {/* Live Video Feed (Mirrored horizontally once for natural selfie view) */}
        <video
          ref={videoRef}
          className={`camera-video ${isStreaming ? "visible" : "hidden"}`}
          playsInline
          autoPlay
          muted
        />

        {/* Live Canvas Overlay (mirrored identical to video) */}
        <canvas
          ref={canvasRef}
          className={`camera-canvas-overlay ${isStreaming ? "visible" : "hidden"}`}
        />

        {/* Active HUD Banner */}
        {isStreaming && (
          <>
            <div className="hud-banner">
              <div className="hud-left">
                <span className="live-dot" aria-hidden="true" />
                <span className="hud-text">
                  CAMERA: ACTIVE (No frames stored) | Mode: {currentMode.toUpperCase()}
                </span>
              </div>
              <div className="hud-right">
                <span className="hud-fps">FPS: {fps > 0 ? fps.toFixed(1) : "--"}</span>
              </div>
            </div>

            {/* Dynamic Action Trigger Banner */}
            {actionToast && (
              <div className="action-toast-banner" role="status">
                ⚡ {actionToast}
              </div>
            )}

            {resolution && (
              <div className="resolution-badge">
                {resolution.width}x{resolution.height}
              </div>
            )}
          </>
        )}

        {/* Idle / Error State when camera is not running */}
        {!isStreaming && (
          <div className="camera-idle-placeholder">
            <div className="idle-icon" aria-hidden="true">📷</div>
            <h3>Smart Vision Agent</h3>
            <p>
              Camera stream is offline. Click <strong>Start Camera</strong> to begin real-time computer vision.
            </p>
            <p className="idle-privacy-note">
              🔒 <strong>Hard Rule Privacy:</strong> Video frames are processed in-memory and never stored to disk.
            </p>
            {error && (
              <div className="camera-error-toast" role="alert">
                <strong>Error:</strong> {error}
              </div>
            )}
            <button
              type="button"
              className="btn btn-primary"
              style={{ marginTop: "1rem" }}
              onClick={onStart}
            >
              ▶ Start Camera
            </button>
          </div>
        )}
      </div>

      {/* Action Controls Toolbar */}
      <div className="camera-controls-bar">
        {isStreaming ? (
          <button
            type="button"
            className="btn btn-danger"
            onClick={onStop}
          >
            ⏹ Stop Camera
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-primary"
            onClick={onStart}
          >
            ▶ Start Camera
          </button>
        )}

        <span className="stream-info">
          {isStreaming
            ? `Status: Live Mirrored Feed | ${fps > 0 ? fps.toFixed(1) : "0.0"} FPS ${
                resolution ? `(${resolution.width}x${resolution.height})` : ""
              }`
            : "Status: Idle (Hardware released)"}
        </span>
      </div>
    </section>
  );
}
