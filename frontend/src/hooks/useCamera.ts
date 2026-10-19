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
    setResolution(null);
  }, [resetFPS]);

  const startCamera = useCallback(
    async (idealWidth: number = 1280, idealHeight: number = 720): Promise<boolean> => {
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
            width: { ideal: idealWidth },
            height: { ideal: idealHeight },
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

        setIsStreaming(true);
        setResolution({
          width: video.videoWidth || idealWidth,
          height: video.videoHeight || idealHeight,
        });

        // Frame update loop for measuring FPS and resolution updates
        const updateLoop = () => {
          if (!streamRef.current || !videoRef.current) return;
          tick();
          if (
            videoRef.current.videoWidth &&
            videoRef.current.videoHeight &&
            (!resolution ||
              resolution.width !== videoRef.current.videoWidth ||
              resolution.height !== videoRef.current.videoHeight)
          ) {
            setResolution({
              width: videoRef.current.videoWidth,
              height: videoRef.current.videoHeight,
            });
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
    [stopCamera, tick, resolution]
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
