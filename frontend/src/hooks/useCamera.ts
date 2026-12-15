import { useCallback, useEffect, useRef, useState } from "react";
import { useFPS } from "./useFPS";

export interface CameraResolution {
  width: number;
  height: number;
}

export interface UseCameraReturn {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isStreaming: boolean;
  error: string | null;
  resolution: CameraResolution | null;
  fps: number;
  startCamera: (idealWidth?: number, idealHeight?: number) => Promise<boolean>;
  stopCamera: () => void;
}

/**
 * Custom hook managing camera acquisition, natural selfie mirroring lifecycle,
 * and sliding-window FPS tracking per Appendix A.2.
 */
export function useCamera(fpsWindowSize: number = 30): UseCameraReturn {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animFrameIdRef = useRef<number | null>(null);
  const resolutionRef = useRef<CameraResolution | null>(null);

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [resolution, setResolution] = useState<CameraResolution | null>(null);

  const { fps, tick, reset: resetFPS } = useFPS(fpsWindowSize);

  const stopCamera = useCallback(() => {
    // 1. Cancel animation/render frame callback
    if (animFrameIdRef.current !== null) {
      cancelAnimationFrame(animFrameIdRef.current);
      animFrameIdRef.current = null;
    }

    // 2. Explicitly stop every track so the hardware webcam light turns off (Appendix A.2)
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
    resolutionRef.current = null;
    setResolution(null);
  }, [resetFPS]);

  const startCamera = useCallback(
    async (idealWidth: number = 1920, idealHeight: number = 1080): Promise<boolean> => {
      setError(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError("Camera API not supported or browser context is not secure.");
        return false;
      }

      // Stop any existing stream before opening a new one
      stopCamera();

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: idealWidth, min: 640 },
            height: { ideal: idealHeight, min: 480 },
            frameRate: { ideal: 30, min: 15 },
            facingMode: "user",
          },
          audio: false,
        });

        streamRef.current = stream;

        const video = videoRef.current;
        if (!video) {
          throw new Error("Video element is not mounted.");
        }

        video.srcObject = stream;
        await video.play();

        const initialRes = {
          width: video.videoWidth || idealWidth,
          height: video.videoHeight || idealHeight,
        };
        resolutionRef.current = initialRes;
        setIsStreaming(true);
        setResolution(initialRes);

        // Frame update loop for measuring FPS and resolution updates
        const updateLoop = () => {
          if (!streamRef.current || !videoRef.current) return;
          tick();
          const vw = videoRef.current.videoWidth;
          const vh = videoRef.current.videoHeight;
          if (
            vw &&
            vh &&
            (!resolutionRef.current ||
              resolutionRef.current.width !== vw ||
              resolutionRef.current.height !== vh)
          ) {
            const nextRes = { width: vw, height: vh };
            resolutionRef.current = nextRes;
            setResolution(nextRes);
          }
          animFrameIdRef.current = requestAnimationFrame(updateLoop);
        };

        animFrameIdRef.current = requestAnimationFrame(updateLoop);
        return true;
      } catch (err) {
        stopCamera();
        const msg =
          err instanceof Error
            ? err.name === "NotAllowedError"
              ? "Camera permission was denied. Please allow camera access in browser settings."
              : err.message
            : "Failed to open camera";
        setError(msg);
        return false;
      }
    },
    [stopCamera, tick]
  );

  // Clean up on component unmount
  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  return {
    videoRef,
    isStreaming,
    error,
    resolution,
    fps,
    startCamera,
    stopCamera,
  };
}
