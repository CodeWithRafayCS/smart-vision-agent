import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import { useARFilters } from "../hooks/useARFilters";
import { useVisionPipeline } from "../hooks/useVisionPipeline";
import { CanvasDrawer } from "../vision/canvasDrawer";
import { visionManager } from "../vision/mediaPipeLoader";

const mockFaceDestroy = vi.fn();
const mockSetModel = vi.fn().mockResolvedValue(undefined);
const mockFaceSetVisible = vi.fn();
const mockFaceSetStyle = vi.fn();
const mockFaceSetSize = vi.fn();
const mockFaceSetHeight = vi.fn();
const mockFaceSetDepth = vi.fn();
const mockFaceResetCal = vi.fn();
const mockFaceUpdateTracking = vi.fn();
const mockFaceRender = vi.fn();

const mockBodyDestroy = vi.fn();
const mockSetAccessory = vi.fn().mockResolvedValue(undefined);
const mockBodySetVisible = vi.fn();

vi.mock("../vision/glasses3DManager", () => {
  return {
    Glasses3DManager: class {
      setModel = mockSetModel;
      setVisible = mockFaceSetVisible;
      setStyle = mockFaceSetStyle;
      setSizeMultiplier = mockFaceSetSize;
      setHeightOffset = mockFaceSetHeight;
      setDepthOffset = mockFaceSetDepth;
      resetCalibration = mockFaceResetCal;
      updateTracking = mockFaceUpdateTracking;
      render = mockFaceRender;
      getTelemetry = vi.fn().mockReturnValue(null);
      destroy = mockFaceDestroy;
    },
  };
});

vi.mock("../vision/body3DManager", () => {
  return {
    Body3DManager: class {
      setAccessory = mockSetAccessory;
      setVisible = mockBodySetVisible;
      updateTracking = vi.fn();
      render = vi.fn();
      getTelemetry = vi.fn().mockReturnValue(null);
      destroy = mockBodyDestroy;
    },
    POSE_CONNECTIONS: [],
  };
});

vi.mock("../vision/mediaPipeLoader", () => ({
  visionManager: {
    getGestureRecognizer: vi.fn(),
    getFaceLandmarker: vi.fn(),
    getPoseLandmarker: vi.fn(),
    close: vi.fn(),
  },
}));

describe("useARFilters and useVisionPipeline", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockSetModel.mockResolvedValue(undefined);
    mockSetAccessory.mockResolvedValue(undefined);
  });

  it("useARFilters clamps calibration bounds, surfaces 3D load errors, and destroys Three.js managers", async () => {
    const onVisionError = vi.fn();
    const { result, unmount } = renderHook(() => useARFilters(onVisionError));

    act(() => {
      result.current.threeCanvasRef.current = document.createElement("canvas");
      result.current.bodyCanvasRef.current = document.createElement("canvas");
    });

    // Trigger manager effect by mounting via fresh hook with populated refs? Verify calibration clamping directly
    act(() => {
      result.current.setGlassesScale(0.1);
    });
    expect(result.current.glassesScale).toBe(0.5);

    act(() => {
      result.current.setGlassesScale(4.0);
    });
    expect(result.current.glassesScale).toBe(2.5);

    act(() => {
      result.current.applyPositionDelta(1.0, -1.0);
    });
    expect(result.current.heightOffset).toBe(0.5);
    expect(result.current.depthOffset).toBe(-0.5);

    act(() => {
      result.current.handleResetCalibration();
    });
    expect(result.current.glassesScale).toBe(1.0);
    expect(result.current.heightOffset).toBe(0.0);
    expect(result.current.depthOffset).toBe(0.0);

    // 3D model failure surfaces error safely without throwing
    mockSetModel.mockRejectedValueOnce(new Error("GLB missing"));
    const hookWithCanvas = renderHook(
      () => {
        const ar = useARFilters(onVisionError);
        if (!ar.threeCanvasRef.current) {
          ar.threeCanvasRef.current = document.createElement("canvas");
        }
        if (!ar.bodyCanvasRef.current) {
          ar.bodyCanvasRef.current = document.createElement("canvas");
        }
        return ar;
      }
    );

    await waitFor(() => {
      expect(mockSetModel).toHaveBeenCalled();
    });

    act(() => {
      hookWithCanvas.result.current.setActiveFilter("cap");
    });
    await waitFor(() => {
      expect(onVisionError).toHaveBeenCalledWith(expect.stringContaining("Unable to load 3D filter"));
    });

    // Clearing active filter hides 3D managers immediately
    mockFaceSetVisible.mockClear();
    mockBodySetVisible.mockClear();
    act(() => {
      hookWithCanvas.result.current.setActiveFilter("none");
    });
    expect(mockFaceSetVisible).toHaveBeenCalledWith(false);
    expect(mockBodySetVisible).toHaveBeenCalledWith(false);

    hookWithCanvas.unmount();
    unmount();
    expect(mockFaceDestroy).toHaveBeenCalled();
    expect(mockBodyDestroy).toHaveBeenCalled();
  });

  it("useVisionPipeline handles two-hand gesture drawing, 503 backoff, and RAF cleanup", async () => {
    const rafCallbacks: FrameRequestCallback[] = [];
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafCallbacks.push(cb);
      return rafCallbacks.length;
    });
    const cancelSpy = vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    const mockCtx = {
      clearRect: vi.fn(),
      drawImage: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      strokeRect: vi.fn(),
      fillRect: vi.fn(),
      fillText: vi.fn(),
      measureText: vi.fn().mockReturnValue({ width: 40 }),
      save: vi.fn(),
      restore: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      scale: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue(mockCtx);
    vi.spyOn(document, "createElement").mockImplementation(((tag: string) => {
      const el = Document.prototype.createElement.call(document, tag);
      if (tag === "canvas") {
        vi.spyOn(el as HTMLCanvasElement, "getContext").mockReturnValue(mockCtx);
        vi.spyOn(el as HTMLCanvasElement, "toDataURL").mockReturnValue("data:image/jpeg;base64,ZmFrZQ==");
      }
      return el;
    }) as typeof document.createElement);

    const makeOkHand = () => {
      const pts = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.8 }));
      pts[5] = { x: 0.4, y: 0.6 };
      pts[17] = { x: 0.6, y: 0.6 };
      pts[4] = { x: 0.45, y: 0.42 };
      pts[8] = { x: 0.46, y: 0.42 };
      pts[10] = { x: 0.5, y: 0.5 };
      pts[12] = { x: 0.5, y: 0.25 };
      pts[14] = { x: 0.55, y: 0.5 };
      pts[16] = { x: 0.55, y: 0.26 };
      pts[18] = { x: 0.6, y: 0.52 };
      pts[20] = { x: 0.6, y: 0.28 };
      return pts;
    };

    const drawHandSpy = vi.spyOn(CanvasDrawer, "drawHandSkeleton");
    const recognizeForVideo = vi.fn().mockReturnValue({
      landmarks: [makeOkHand(), Array.from({ length: 21 }, () => ({ x: 0.2, y: 0.5 }))],
      gestures: [[{ categoryName: "None", score: 0.2 }], [{ categoryName: "Open_Palm", score: 0.9 }]],
    });
    vi.mocked(visionManager.getGestureRecognizer).mockResolvedValue({
      recognizeForVideo,
    } as never);

    let fakeVideoTime = 0.1;
    const video = {
      readyState: 4,
      videoWidth: 1920,
      videoHeight: 1080,
      get currentTime() {
        return fakeVideoTime;
      },
    } as unknown as HTMLVideoElement;

    const tickFps = vi.fn();
    const onVisionError = vi.fn();
    const detectSpy = vi
      .spyOn(apiClient, "detectObjectsInFrame")
      .mockRejectedValueOnce(new apiClient.ApiHttpError("YOLO missing", 503, "model_unavailable"))
      .mockResolvedValue({
        status: "ok",
        detections: [],
        count: 0,
        latency_ms: 5,
      });

    const stableVideoRef = { current: video };
    const stableDevModeRef = { current: true };
    const stableActiveFilterRef = { current: "cowboy_hat" };
    const stableSetActiveFilter = vi.fn();
    const stableClearOverlays = vi.fn();
    const stableGlassesMgrRef = { current: null };
    const stableBodyMgrRef = { current: null };
    const stableFilterImagesRef = { current: {} };

    const { result, rerender, unmount } = renderHook(
      ({ mode }: { mode: "gestures" | "objects" }) => {
        const pipe = useVisionPipeline({
          videoRef: stableVideoRef,
          isStreaming: true,
          tickFps,
          currentMode: mode,
          mirrorCamera: true,
          devModeRef: stableDevModeRef,
          activeFilterRef: stableActiveFilterRef,
          setActiveFilter: stableSetActiveFilter,
          clearOverlays: stableClearOverlays,
          glasses3DManagerRef: stableGlassesMgrRef,
          body3DManagerRef: stableBodyMgrRef,
          filterImagesRef: stableFilterImagesRef,
          onVisionError,
        });
        if (!pipe.canvasRef.current) {
          pipe.canvasRef.current = canvas;
        }
        return pipe;
      },
      { initialProps: { mode: "gestures" as "gestures" | "objects" } }
    );

    // Tick 1 queues gesture recognizer async promise
    await act(async () => {
      rafCallbacks.shift()?.(100);
      await Promise.resolve();
    });

    // Tick 2 executes recognizeForVideo using downscaled 640x360 canvas and draws both hands
    await act(async () => {
      rafCallbacks.shift()?.(133);
    });
    expect(recognizeForVideo).toHaveBeenCalledTimes(1);
    const inputArg = recognizeForVideo.mock.calls[0][0] as HTMLCanvasElement;
    expect(inputArg.width).toBe(640);
    expect(inputArg.height).toBe(360);
    expect(drawHandSpy).toHaveBeenCalledTimes(2);
    // Two hands with conflicting gestures (OK vs Open Palm) are safely suppressed
    expect(result.current.detectedGesture).toBe("None");
    expect(result.current.gestureIgnoredReason).toBe("multi_hand_conflict");

    // Switch to objects mode -> triggers HTTP 503 and backs off (does not re-poll on next immediate RAF)
    rerender({ mode: "objects" });
    fakeVideoTime = 0.2;
    await act(async () => {
      rafCallbacks.shift()?.(200);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(detectSpy).toHaveBeenCalledTimes(1);
    expect(onVisionError).toHaveBeenCalledWith(expect.stringContaining("retrying in 15s"));

    // Immediate next frame inside 15s backoff window must NOT fire another request
    fakeVideoTime = 0.3;
    await act(async () => {
      rafCallbacks.shift()?.(300);
      await Promise.resolve();
    });
    expect(detectSpy).toHaveBeenCalledTimes(1);

    unmount();
    expect(cancelSpy).toHaveBeenCalled();
  });

  it("renders track IDs and updates recent events and clears memory cleanly", async () => {
    const fillTextSpy = vi.fn();
    const fakeCtx = {
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      fillText: fillTextSpy,
      measureText: vi.fn().mockReturnValue({ width: 90 }),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      translate: vi.fn(),
      scale: vi.fn(),
    } as unknown as CanvasRenderingContext2D;

    CanvasDrawer.drawObjectDetections(
      fakeCtx,
      [
        {
          label: "bottle",
          confidence: 0.92,
          track_id: 7,
          movement_direction: "right",
          box: {
            x1: 0.2,
            y1: 0.2,
            x2: 0.4,
            y2: 0.7,
            pixel_x1: 128,
            pixel_y1: 72,
            pixel_x2: 256,
            pixel_y2: 252,
          },
        },
      ],
      640,
      360,
      false,
      true
    );
    expect(fillTextSpy).toHaveBeenCalledWith("#7 BOTTLE 92% [right]", expect.any(Number), expect.any(Number));

    vi.spyOn(apiClient, "clearVisualMemoryRequest").mockResolvedValue({
      status: "ok",
      session_id: "test-sess",
      cleared: true,
    });
    const { result } = renderHook(() =>
      useVisionPipeline({
        videoRef: { current: null },
        isStreaming: false,
        tickFps: vi.fn(),
        currentMode: "objects",
        mirrorCamera: true,
        devModeRef: { current: false },
        activeFilterRef: { current: "none" },
        setActiveFilter: vi.fn(),
        clearOverlays: vi.fn(),
        glasses3DManagerRef: { current: null },
        body3DManagerRef: { current: null },
        filterImagesRef: { current: {} },
        onVisionError: vi.fn(),
      })
    );

    act(() => {
      result.current.applyMemorySnapshot({
        session_id: "test-sess",
        active_tracks: [
          {
            track_id: 7,
            label: "bottle",
            confidence: 0.92,
            box: {
              x1: 0.2,
              y1: 0.2,
              x2: 0.4,
              y2: 0.7,
              pixel_x1: 128,
              pixel_y1: 72,
              pixel_x2: 256,
              pixel_y2: 252,
            },
            region: "middle-left",
            movement_direction: "right",
            state: "active",
            missed_frames: 0,
            first_seen_at: 100,
            last_seen_at: 101,
          },
        ],
        occluded_tracks: [],
        recent_objects: [],
        events: [
          {
            event: "moved",
            label: "bottle",
            track_id: 7,
            direction: "right",
            certainty: "observed",
            timestamp: 101,
            description: "Bottle (#7) moved right (middle-left)",
          },
        ],
        camera_motion_detected: false,
      });
    });
    expect(result.current.trackedObjects).toHaveLength(1);
    expect(result.current.recentEvents).toHaveLength(1);

    await act(async () => {
      await result.current.clearVisualMemory();
    });
    expect(result.current.trackedObjects).toEqual([]);
    expect(result.current.recentEvents).toEqual([]);
  });

  it("throttles continuous OCR, prevents overlapping requests, skips unchanged frames, and stops cleanly", async () => {
    vi.useFakeTimers();
    try {
      vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
      vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

      let currentTime = 1.0;
      const video = {
        readyState: 4,
        videoWidth: 640,
        videoHeight: 360,
        get currentTime() {
          return currentTime;
        },
      } as unknown as HTMLVideoElement;

      // Return unique frame strings only when frameIdx increments
      let frameSeed = 1;
      vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockImplementation(
        () => `data:image/jpeg;base64,${"A".repeat(40)}FRAME_${frameSeed}_${"B".repeat(40)}`
      );
      vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
        drawImage: vi.fn(),
        clearRect: vi.fn(),
      } as unknown as CanvasRenderingContext2D);

      let resolveFirst!: (val: apiClient.OCRResponse) => void;
      const extractSpy = vi.spyOn(apiClient, "extractTextFromFrame").mockImplementationOnce(
        () =>
          new Promise<apiClient.OCRResponse>((resolve) => {
            resolveFirst = resolve;
          })
      );

      const videoRef = { current: video };
      const devModeRef = { current: false };
      const activeFilterRef = { current: "none" };
      const glassesMgrRef = { current: null };
      const bodyMgrRef = { current: null };
      const filterImagesRef = { current: {} };

      const { result, rerender, unmount } = renderHook(
        ({ streaming }: { streaming: boolean }) =>
          useVisionPipeline({
            videoRef,
            isStreaming: streaming,
            tickFps: vi.fn(),
            currentMode: "objects",
            mirrorCamera: true,
            devModeRef,
            activeFilterRef,
            setActiveFilter: vi.fn(),
            clearOverlays: vi.fn(),
            glasses3DManagerRef: glassesMgrRef,
            body3DManagerRef: bodyMgrRef,
            filterImagesRef,
            onVisionError: vi.fn(),
            ocrIntervalMs: 1200,
          }),
        { initialProps: { streaming: true } }
      );

      // Opt-in disabled by default -> no OCR request fired
      await act(async () => {
        vi.advanceTimersByTime(1500);
      });
      expect(extractSpy).toHaveBeenCalledTimes(0);

      // Opt in -> fires 1st request after 50ms startup delay, staying inFlight
      act(() => {
        result.current.setContinuousOcrEnabled(true);
      });
      await act(async () => {
        vi.advanceTimersByTime(100);
      });
      expect(extractSpy).toHaveBeenCalledTimes(1);
      expect(result.current.continuousOcrProcessing).toBe(true);

      // Even advancing past interval while 1st request is pending must NOT stack a 2nd request
      await act(async () => {
        vi.advanceTimersByTime(2000);
      });
      expect(extractSpy).toHaveBeenCalledTimes(1);

      // Resolve 1st request
      await act(async () => {
        resolveFirst({
          status: "ok",
          available: true,
          engine: "windows_winrt_ocr",
          language: "en-US",
          text: "BOOK TITLE",
          lines: ["BOOK TITLE"],
          blocks: [],
          confidence_supported: false,
          average_confidence: null,
          latency_ms: 14,
        });
        await Promise.resolve();
      });
      expect(result.current.continuousOcrProcessing).toBe(false);
      expect(result.current.continuousOcrResult?.text).toBe("BOOK TITLE");

      // Advance interval with unchanged video.currentTime (still 1.0) -> skipped cleanly!
      await act(async () => {
        vi.advanceTimersByTime(1300);
      });
      expect(extractSpy).toHaveBeenCalledTimes(1);

      // Even if video time advances with identical pixels -> base64 dedup skips call too!
      currentTime = 2.0;
      await act(async () => {
        vi.advanceTimersByTime(1300);
      });
      expect(extractSpy).toHaveBeenCalledTimes(1);

      // Stop camera -> clears continuous OCR state and stops scheduler
      rerender({ streaming: false });
      expect(result.current.continuousOcrEnabled).toBe(false);
      expect(result.current.continuousOcrResult).toBeNull();

      unmount();
    } finally {
      vi.useRealTimers();
    }
  });

  it("resets stale mode telemetry on mode change/camera stop and aborts obsolete detection requests", async () => {
    const rafCallbacks: FrameRequestCallback[] = [];
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafCallbacks.push(cb);
      return rafCallbacks.length;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue({
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      fillText: vi.fn(),
      measureText: vi.fn().mockReturnValue({ width: 40 }),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      strokeRect: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
    } as unknown as CanvasRenderingContext2D);

    vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue("data:image/jpeg;base64,FAKEIMG");
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      drawImage: vi.fn(),
      clearRect: vi.fn(),
    } as unknown as CanvasRenderingContext2D);

    // Prepare FaceLandmarker returning 478 landmarks in "filters" mode
    const fake478 = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    (visionManager.getFaceLandmarker as ReturnType<typeof vi.fn>).mockResolvedValue({
      detectForVideo: vi.fn().mockReturnValue({
        faceLandmarks: [fake478],
        faceBlendshapes: [],
        facialTransformationMatrixes: [],
      }),
    });

    let capturedSignal: AbortSignal | undefined;
    let rejectPendingDetect!: (reason?: unknown) => void;
    let resolveLateDetect!: (val: apiClient.ObjectDetectionResponse) => void;
    const detectSpy = vi
      .spyOn(apiClient, "detectObjectsInFrame")
      .mockImplementationOnce((_b64, _conf, _track, signal) => {
        capturedSignal = signal;
        return new Promise<apiClient.ObjectDetectionResponse>((resolve, reject) => {
          resolveLateDetect = resolve;
          rejectPendingDetect = reject;
        });
      });

    let fakeVideoTime = 1.0;
    const video = {
      readyState: 4,
      videoWidth: 640,
      videoHeight: 360,
      get currentTime() {
        return fakeVideoTime;
      },
    } as unknown as HTMLVideoElement;

    const stableVideoRef = { current: video };
    const stableDevModeRef = { current: true };
    const stableActiveFilterRef = { current: "glasses3d" };
    const stableSetActiveFilter = vi.fn();
    const stableClearOverlays = vi.fn();
    const stableGlassesMgrRef = {
      current: {
        setVisible: vi.fn(),
        updateTracking: vi.fn(),
        render: vi.fn(),
        getTelemetry: vi.fn().mockReturnValue({ yaw: 1, pitch: 2, roll: 3, dynamicScale: 200 }),
      } as unknown as any,
    };
    const stableBodyMgrRef = { current: null };
    const stableFilterImagesRef = { current: {} };
    const stableTickFps = vi.fn();
    const onVisionError = vi.fn();

    const { result, rerender, unmount } = renderHook(
      ({ mode, streaming }: { mode: "filters" | "objects" | "preview"; streaming: boolean }) => {
        const pipe = useVisionPipeline({
          videoRef: stableVideoRef,
          isStreaming: streaming,
          tickFps: stableTickFps,
          currentMode: mode,
          mirrorCamera: true,
          devModeRef: stableDevModeRef,
          activeFilterRef: stableActiveFilterRef,
          setActiveFilter: stableSetActiveFilter,
          clearOverlays: stableClearOverlays,
          glasses3DManagerRef: stableGlassesMgrRef,
          body3DManagerRef: stableBodyMgrRef,
          filterImagesRef: stableFilterImagesRef,
          onVisionError,
        });
        if (!pipe.canvasRef.current) {
          pipe.canvasRef.current = canvas;
        }
        return pipe;
      },
      { initialProps: { mode: "filters" as "filters" | "objects" | "preview", streaming: true } }
    );

    // 1. Face filters populate landmarksCount = 478, poseTelemetry, and arTrackingStatus = "tracking"
    await act(async () => {
      rafCallbacks.shift()?.(150);
      await Promise.resolve();
    });
    await act(async () => {
      rafCallbacks.shift()?.(320);
    });
    expect(result.current.landmarksCount).toBe(478);
    expect(result.current.poseTelemetry).not.toBeNull();
    expect(result.current.arTrackingStatus).toBe("tracking");

    // 2. Switch to objects -> stale face landmarksCount/poseTelemetry and arTrackingStatus reset cleanly immediately
    rerender({ mode: "objects", streaming: true });
    fakeVideoTime = 2.0;
    await act(async () => {
      rafCallbacks.shift()?.(450);
      await Promise.resolve();
    });
    expect(result.current.landmarksCount).toBe(0);
    expect(result.current.poseTelemetry).toBeNull();
    expect(result.current.arTrackingStatus).toBe("idle");
    expect(detectSpy).toHaveBeenCalledTimes(1);
    expect(capturedSignal).toBeDefined();
    expect(capturedSignal?.aborted).toBe(false);

    // Seed an existing tracked detection to confirm leaving objects mode cancels in-flight poll cleanly
    act(() => {
      result.current.setDetections([
        {
          label: "bottle",
          confidence: 0.9,
          track_id: 1,
          box: { x1: 0.1, y1: 0.1, x2: 0.3, y2: 0.5, pixel_x1: 64, pixel_y1: 36, pixel_x2: 192, pixel_y2: 180 },
        },
      ]);
    });

    // 3. Switch to preview while /detect/objects is still pending -> aborts signal & suppresses AbortError + stale updates
    onVisionError.mockClear();
    rerender({ mode: "preview", streaming: true });
    fakeVideoTime = 3.0;
    await act(async () => {
      rafCallbacks.shift()?.(500);
      rejectPendingDetect(new DOMException("Aborted", "AbortError"));
      await Promise.resolve();
    });
    expect(capturedSignal?.aborted).toBe(true);
    expect(onVisionError).not.toHaveBeenCalled();
    // Compatible tracking state stays preserved until stopCamera or explicit clear
    expect(result.current.detectedObjects).toHaveLength(1);

    // 4. Late resolution if promise resolved after mode switch must NOT mutate detections
    await act(async () => {
      resolveLateDetect({
        status: "ok",
        detections: [{ label: "cup", confidence: 0.99, box: { x1: 0, y1: 0, x2: 1, y2: 1, pixel_x1: 0, pixel_y1: 0, pixel_x2: 10, pixel_y2: 10 } }],
        count: 1,
        latency_ms: 4,
      });
      await Promise.resolve();
    });
    expect(result.current.detectedObjects[0].label).toBe("bottle");

    // 5. Stop camera -> resets all tracking & mode telemetry cleanly
    rerender({ mode: "preview", streaming: false });
    expect(result.current.detectedObjects).toEqual([]);
    expect(result.current.landmarksCount).toBe(0);
    expect(result.current.poseTelemetry).toBeNull();
    expect(result.current.bodyTelemetry).toBeNull();

    unmount();
  });

  it("gates gesture actions behind enable toggle, stability, multi-hand conflict, and neutral reset", async () => {
    const rafCallbacks: FrameRequestCallback[] = [];
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafCallbacks.push(cb);
      return rafCallbacks.length;
    });
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    const canvas = document.createElement("canvas");
    vi.spyOn(canvas, "getContext").mockReturnValue({
      clearRect: vi.fn(),
      drawImage: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      fillText: vi.fn(),
    } as unknown as CanvasRenderingContext2D);

    const okHand = (() => {
      const pts = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.8 }));
      pts[5] = { x: 0.4, y: 0.6 };
      pts[17] = { x: 0.6, y: 0.6 };
      pts[4] = { x: 0.45, y: 0.42 };
      pts[8] = { x: 0.46, y: 0.42 };
      pts[10] = { x: 0.5, y: 0.5 };
      pts[12] = { x: 0.5, y: 0.25 };
      pts[14] = { x: 0.55, y: 0.5 };
      pts[16] = { x: 0.55, y: 0.26 };
      pts[18] = { x: 0.6, y: 0.52 };
      pts[20] = { x: 0.6, y: 0.28 };
      return pts;
    })();

    const recognizeForVideo = vi.fn().mockReturnValue({
      landmarks: [okHand],
      gestures: [[{ categoryName: "None", score: 0.2 }]],
      handednesses: [[{ categoryName: "Right" }]],
    });
    vi.mocked(visionManager.getGestureRecognizer).mockResolvedValue({
      recognizeForVideo,
    } as never);

    let fakeVideoTime = 1.0;
    const video = {
      readyState: 4,
      videoWidth: 640,
      videoHeight: 360,
      get currentTime() {
        return fakeVideoTime;
      },
    } as unknown as HTMLVideoElement;

    const stableVideoRef = { current: video };
    const stableDevModeRef = { current: false };
    const stableActiveFilterRef = { current: "none" };
    const stableSetActiveFilter = vi.fn();
    const stableClearOverlays = vi.fn();
    const stableGlassesMgrRef = { current: null };
    const stableBodyMgrRef = { current: null };
    const stableFilterImagesRef = { current: {} };
    const tickFps = vi.fn();
    const onVisionError = vi.fn();
    const onGestureAction = vi.fn().mockReturnValue(true);

    const { result, rerender, unmount } = renderHook(
      ({ enabled, streaming }: { enabled: boolean; streaming: boolean }) => {
        const pipe = useVisionPipeline({
          videoRef: stableVideoRef,
          isStreaming: streaming,
          tickFps,
          currentMode: "gestures",
          mirrorCamera: true,
          devModeRef: stableDevModeRef,
          activeFilterRef: stableActiveFilterRef,
          setActiveFilter: stableSetActiveFilter,
          clearOverlays: stableClearOverlays,
          glasses3DManagerRef: stableGlassesMgrRef,
          body3DManagerRef: stableBodyMgrRef,
          filterImagesRef: stableFilterImagesRef,
          onVisionError,
          gestureControlEnabled: enabled,
          onGestureAction,
        });
        if (!pipe.canvasRef.current) {
          pipe.canvasRef.current = canvas;
        }
        return pipe;
      },
      { initialProps: { enabled: false, streaming: true } }
    );

    let fakeNow = 1000;
    const nowSpy = vi.spyOn(performance, "now").mockImplementation(() => fakeNow);

    // Load GestureRecognizer
    await act(async () => {
      rafCallbacks.shift()?.(fakeNow);
      await Promise.resolve();
    });

    // 6 frames while DISABLED -> never triggers onGestureAction
    for (let i = 0; i < 6; i++) {
      fakeVideoTime += 0.05;
      fakeNow += 150;
      await act(async () => {
        rafCallbacks.shift()?.(fakeNow);
      });
    }
    expect(onGestureAction).not.toHaveBeenCalled();
    expect(result.current.gestureIgnoredReason).toBe("disabled");
    expect(result.current.detectedHandedness).toBe("Right");

    // Enable gesture control -> 5 stable frames trigger the allowlisted OK action once
    rerender({ enabled: true, streaming: true });
    for (let i = 0; i < 6; i++) {
      fakeVideoTime += 0.05;
      fakeNow += 150;
      await act(async () => {
        rafCallbacks.shift()?.(fakeNow);
      });
    }
    expect(onGestureAction).toHaveBeenCalledTimes(1);
    expect(onGestureAction).toHaveBeenCalledWith("pause_resume_preview");
    expect(result.current.gestureAwaitingNeutral).toBe(true);

    // Holding same gesture does NOT repeat
    fakeVideoTime += 0.05;
    fakeNow += 1000;
    await act(async () => {
      rafCallbacks.shift()?.(fakeNow);
    });
    expect(onGestureAction).toHaveBeenCalledTimes(1);

    // Camera stop clears state and prevents further triggers
    rerender({ enabled: true, streaming: false });
    expect(result.current.detectedGesture).toBe("None");
    expect(result.current.gestureAwaitingNeutral).toBe(false);

    nowSpy.mockRestore();
    unmount();
  });
});
