import React from "react";

interface CameraViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  threeCanvasRef?: React.RefObject<HTMLCanvasElement | null>;
  bodyCanvasRef?: React.RefObject<HTMLCanvasElement | null>;
  isStreaming: boolean;
  fps: number;
  error: string | null;
  actionToast: string | null;
  mirrorCamera?: boolean;
  onStart: () => void;
  onStop: () => void;
}

export function CameraView({
  videoRef,
  canvasRef,
  threeCanvasRef,
  bodyCanvasRef,
  isStreaming,
  fps,
  error,
  actionToast,
  mirrorCamera = true,
  onStart,
  onStop,
}: CameraViewProps) {
  const mirrorStyle = mirrorCamera ? { transform: "scaleX(-1)" } : { transform: "none" };

  return (
    <section className="camera-stage-container" aria-label="Camera stage">
      <div className="camera-stage">
        {/* Live Video Feed */}
        <video
          ref={videoRef}
          className={`camera-video ${isStreaming ? "visible" : "hidden"}`}
          style={mirrorStyle}
          playsInline
          autoPlay
          muted
        />

        {/* Live 2D Canvas Overlay (hand skeleton, 2D overlays, object detection boxes) */}
        <canvas
          ref={canvasRef}
          className={`camera-canvas-overlay ${isStreaming ? "visible" : "hidden"}`}
          style={{ ...mirrorStyle, zIndex: 5 }}
        />

        {/* Live 3D Body Accessories Canvas Overlay (wings, armor) */}
        {bodyCanvasRef && (
          <canvas
            ref={bodyCanvasRef}
            className={`camera-canvas-overlay ${isStreaming ? "visible" : "hidden"}`}
            style={{ ...mirrorStyle, zIndex: 6 }}
          />
        )}

        {/* Live 3D WebGL Canvas Overlay for Face Accessories (glasses, hats, masks, beards) */}
        {threeCanvasRef && (
          <canvas
            ref={threeCanvasRef}
            className={`camera-canvas-overlay ${isStreaming ? "visible" : "hidden"}`}
            style={{ ...mirrorStyle, zIndex: 7 }}
          />
        )}

        {/* Compact Corner FPS Indicator (Unobtrusive) */}
        {isStreaming && (
          <>
            <div className="hud-fps-floating" aria-label="Frames per second">
              {fps > 0 ? fps.toFixed(1) : "--"} FPS
            </div>

            {/* Dynamic Action Trigger Banner */}
            {actionToast && (
              <div className="action-toast-banner" role="status">
                ⚡ {actionToast}
              </div>
            )}

            {/* Floating Stream Stop Action */}
            <div className="camera-floating-actions">
              <button
                type="button"
                className="btn-stop-floating"
                onClick={onStop}
                title="Stop camera video feed"
              >
                <span className="stop-square" aria-hidden="true" />
                Stop Camera
              </button>
            </div>
          </>
        )}

        {/* Idle / Error State when camera is not running */}
        {!isStreaming && (
          <div className="camera-idle-placeholder">
            <div className="idle-badge-row">
              <span className="idle-spec-badge">1080p FULL HD</span>
              <span className="idle-spec-badge">6-DoF AR</span>
              <span className="idle-spec-badge">ZERO STORAGE</span>
            </div>
            <div className="idle-lens-ring" aria-hidden="true">
              <div className="idle-lens-core">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                  <circle cx="12" cy="13" r="4" />
                </svg>
              </div>
            </div>
            <h3>Smart Vision AI Studio</h3>
            <p>
              Launch your <strong>1920×1080 Full HD</strong> feed for real-time 3D AR wearables, full-body tracking, hand gestures, and live object AI.
            </p>
            {error && (
              <div className="camera-error-banner" role="alert">
                <strong>Camera Notice:</strong> {error}
              </div>
            )}
            <button
              type="button"
              className="btn btn-primary btn-start-camera"
              onClick={onStart}
            >
              ▶ Start 1080p Camera
            </button>
            <p className="idle-privacy-note">
              🔒 Processed locally in-memory · Frames are never saved to disk
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
