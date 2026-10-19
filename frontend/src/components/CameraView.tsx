import React from "react";
import { CameraResolution } from "../hooks/useCamera";

interface CameraViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  fps: number;
  resolution: CameraResolution | null;
  error: string | null;
  onStart: () => void;
  onStop: () => void;
}

export function CameraView({
  videoRef,
  isStreaming,
  fps,
  resolution,
  error,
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

        {/* When active: Privacy HUD Banner matching Phase 2 specifications */}
        {isStreaming && (
          <>
            <div className="hud-banner">
              <div className="hud-left">
                <span className="live-dot" aria-hidden="true" />
                <span className="hud-text">
                  CAMERA: ACTIVE (No frames stored)
                </span>
              </div>
              <div className="hud-right">
                <span className="hud-fps">FPS: {fps > 0 ? fps.toFixed(1) : "--"}</span>
              </div>
            </div>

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
            <h3>Live Camera Stream</h3>
            <p>
              Camera is currently off. Click <strong>Start Camera</strong> below to begin live preview.
            </p>
            <p className="idle-privacy-note">
              🔒 <strong>Privacy Guarantee:</strong> Frames are processed in memory and never stored to disk.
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
              Start Camera
            </button>
          </div>
        )}
      </div>

      {/* Camera Action Toolbar */}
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
