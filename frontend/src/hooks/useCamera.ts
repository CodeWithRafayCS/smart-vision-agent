import { useCallback, useEffect, useRef, useState } from "react";
import { useFPS } from "./useFPS";

export interface CameraResolution {
  width: number;
  height: number;
}

export type CameraFacingMode = "user" | "environment";

export interface UseCameraReturn {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  isPaused: boolean;
  error: string | null;
  resolution: CameraResolution | null;
  facingMode: CameraFacingMode;
  fps: number;
  tickFps: () => void;
  startCamera: (
    idealWidth?: number,
    idealHeight?: number,
    overrideFacing?: CameraFacingMode
  ) => Promise<boolean>;
  switchCamera: () => Promise<boolean>;
  stopCamera: () => void;
  togglePausePreview: () => void;
}

/**
 * Custom hook managing camera acquisition and natural selfie mirroring lifecycle.
 * FPS is fed via `tickFps()` from the single active render/inference RAF loop so
 * displayed FPS reflects true pipeline throughput with zero duplicate RAF loops.
 */
export function useCamera(fpsWindowSize: number = 30): UseCameraReturn {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const trackEndedHandlersRef = useRef<Array<{ track: MediaStreamTrack; handler: () => void }>>([]);
  const resolutionRef = useRef<CameraResolution | null>(null);
  const videoResizeHandlerRef = useRef<(() => void) | null>(null);

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [isPaused, setIsPaused] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [resolution, setResolution] = useState<CameraResolution | null>(null);
  const [facingMode, setFacingMode] = useState<CameraFacingMode>("user");
  const facingModeRef = useRef<CameraFacingMode>("user");

  const { fps, tick: tickFps, reset: resetFPS } = useFPS(fpsWindowSize);

  const syncVideoResolution = useCallback((video: HTMLVideoElement | null) => {
    if (!video) return;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (
      vw > 0 &&
      vh > 0 &&
      (!resolutionRef.current ||
        resolutionRef.current.width !== vw ||
        resolutionRef.current.height !== vh)
    ) {
      const nextRes = { width: vw, height: vh };
      resolutionRef.current = nextRes;
      setResolution(nextRes);
    }
  }, []);

  const stopCamera = useCallback(() => {
    // 1. Detach video resize listener if present
    if (videoRef.current && videoResizeHandlerRef.current) {
      videoRef.current.removeEventListener("resize", videoResizeHandlerRef.current);
      videoResizeHandlerRef.current = null;
    }

    // 2. Detach onended listeners & explicitly stop every track so the hardware webcam light turns off
    if (trackEndedHandlersRef.current.length > 0) {
      for (const { track, handler } of trackEndedHandlersRef.current) {
        track.removeEventListener("ended", handler);
      }
      trackEndedHandlersRef.current = [];
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        track.stop();
      });
      streamRef.current = null;
    }

    // 3. Clear video source
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    resetFPS();
    setIsStreaming(false);
    setIsPaused(false);
    resolutionRef.current = null;
    setResolution(null);
  }, [resetFPS]);

  const togglePausePreview = useCallback(() => {
    const video = videoRef.current;
    if (!video || !streamRef.current) return;
    setIsPaused((prev) => {
      const next = !prev;
      if (next) {
        video.pause();
      } else {
        void video.play().catch(() => {
          // Keep UI resilient if autoplay policy blocks programmatic resume
        });
      }
      return next;
    });
  }, []);

  const startCamera = useCallback(
    async (
      idealWidth: number = 1920,
      idealHeight: number = 1080,
      overrideFacing?: CameraFacingMode
    ): Promise<boolean> => {
      setError(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError("Camera API not supported or browser context is not secure.");
        return false;
      }

      const targetFacing = overrideFacing ?? facingModeRef.current;

      // Stop any existing stream before opening a new one
      stopCamera();

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: idealWidth, min: 640 },
            height: { ideal: idealHeight, min: 480 },
            frameRate: { ideal: 30, min: 15 },
            facingMode: { ideal: targetFacing },
          },
          audio: false,
        });
        facingModeRef.current = targetFacing;
        setFacingMode(targetFacing);

        streamRef.current = stream;

        // Handle unexpected track termination (webcam unplugged / permission revoked) (M-6)
        trackEndedHandlersRef.current = stream.getVideoTracks().map((track) => {
          const handler = () => {
            stopCamera();
            setError("Camera disconnected or stopped unexpectedly.");
          };
          track.addEventListener("ended", handler);
          return { track, handler };
        });

        const video = videoRef.current;
        if (!video) {
          throw new Error("Video element is not mounted.");
        }

        video.srcObject = stream;
        await video.play();

        // Event-driven readiness wait with safe timeout (avoids polling loops) (M-13)
        if (video.readyState < 1) {
          await new Promise<void>((resolve) => {
            const done = () => {
              window.clearTimeout(timer);
              video.removeEventListener("loadedmetadata", done);
              video.removeEventListener("error", done);
              resolve();
            };
            const timer = window.setTimeout(done, 2500);
            video.addEventListener("loadedmetadata", done, { once: true });
            video.addEventListener("error", done, { once: true });
          });
        }

        const initialRes = {
          width: video.videoWidth || idealWidth,
          height: video.videoHeight || idealHeight,
        };
        resolutionRef.current = initialRes;
        setResolution(initialRes);
        setIsPaused(false);
        setIsStreaming(true);

        const handleResize = () => syncVideoResolution(videoRef.current);
        videoResizeHandlerRef.current = handleResize;
        video.addEventListener("resize", handleResize);

        return true;
      } catch (err) {
        stopCamera();
        const msg =
          err instanceof Error
            ? err.name === "NotAllowedError"
              ? "Camera permission was denied. Please allow camera access in browser settings."
              : err.name === "NotFoundError"
              ? "No camera device found on this system."
              : err.name === "NotReadableError"
              ? "Camera is busy or being used by another application."
              : err.message
            : "Failed to open camera";
        setError(msg);
        return false;
      }
    },
    [stopCamera, syncVideoResolution]
  );

  const switchCamera = useCallback(async (): Promise<boolean> => {
    const next: CameraFacingMode = facingModeRef.current === "user" ? "environment" : "user";
    const res = resolutionRef.current;
    return startCamera(res?.width || 1920, res?.height || 1080, next);
  }, [startCamera]);

  // Clean up on component unmount
  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  return {
    videoRef,
    isStreaming,
    isPaused,
    error,
    resolution,
    facingMode,
    fps,
    tickFps,
    startCamera,
    switchCamera,
    stopCamera,
    togglePausePreview,
  };
}
