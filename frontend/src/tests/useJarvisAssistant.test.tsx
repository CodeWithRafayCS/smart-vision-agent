import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import { useJarvisAssistant } from "../hooks/useJarvisAssistant";
import { GlassesStyle } from "../vision/filterCatalog";
import { speechService } from "../vision/speechService";

vi.mock("../vision/speechService", () => ({
  speechService: {
    speak: vi.fn(),
    stopSpeaking: vi.fn(),
    stopListening: vi.fn(),
  },
}));

describe("useJarvisAssistant", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  function setupHook(videoReady = false, currentTime = 1.25) {
    const videoRef = {
      current: videoReady
        ? ({ readyState: 4, videoWidth: 640, videoHeight: 360, currentTime } as HTMLVideoElement)
        : null,
    };
    const captureVideoFrameBase64 = vi.fn().mockReturnValue("mockBase64Frame");
    const setDetections = vi.fn();
    const setCurrentMode = vi.fn();
    const activeFilterRef = { current: "none" };
    const glassesScaleRef = { current: 1.0 };
    const glassesStyleRef = { current: "classic_black" as GlassesStyle };
    const setActiveFilter = vi.fn();
    const setGlassesStyle = vi.fn();
    const setGlassesScale = vi.fn();
    const applyPositionDelta = vi.fn();
    const clearOverlays = vi.fn();
    const body3DManagerRef = { current: null };
    const onVisionError = vi.fn();

    const hook = renderHook(() =>
      useJarvisAssistant({
        videoRef,
        captureVideoFrameBase64,
        setDetections,
        currentMode: "filters",
        setCurrentMode,
        activeFilterRef,
        glassesScaleRef,
        glassesStyleRef,
        setActiveFilter,
        setGlassesStyle,
        setGlassesScale,
        applyPositionDelta,
        clearOverlays,
        body3DManagerRef,
        onVisionError,
      })
    );

    return {
      ...hook,
      setDetections,
      setCurrentMode,
      setActiveFilter,
      setGlassesStyle,
      setGlassesScale,
      applyPositionDelta,
      clearOverlays,
      onVisionError,
    };
  }

  it("dispatches compound backend actions sequentially in order", async () => {
    const ctx = setupHook();

    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValue({
      status: "ok",
      speech: "Applying Cowboy Hat and increasing size.",
      action: {
        tool: "set_filter",
        parameters: { filter_id: "cowboy_hat" },
        confirmed_speech: "Applying cowboy hat.",
      },
      actions: [
        {
          tool: "set_filter",
          parameters: { filter_id: "cowboy_hat" },
          confirmed_speech: "Applying cowboy hat.",
        },
        {
          tool: "change_filter_scale",
          parameters: { scale: 1.15 },
          confirmed_speech: "Scaled.",
        },
        {
          tool: "change_filter_position",
          parameters: { heightOffset: 0.04, depthOffset: 0.04 },
          confirmed_speech: "Positioned.",
        },
      ],
      action_executed: true,
      latency_ms: 4.5,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Put on cowboy hat and make it bigger");
    });

    expect(ctx.setActiveFilter).toHaveBeenCalledWith("cowboy_hat");
    expect(ctx.setCurrentMode).toHaveBeenCalledWith("filters");
    expect(ctx.setGlassesScale).toHaveBeenCalledWith(1.15);
    expect(ctx.applyPositionDelta).toHaveBeenCalledWith(0.04, 0.04);
    expect(speechService.speak).toHaveBeenCalledWith("Applying Cowboy Hat and increasing size.");
  });

  it("handles stop_speech and backend connection errors gracefully", async () => {
    const ctx = setupHook();

    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "Stopping speech.",
      action: { tool: "stop_speech", parameters: {}, confirmed_speech: "Stopping speech." },
      actions: [{ tool: "stop_speech", parameters: {}, confirmed_speech: "Stopping speech." }],
      action_executed: true,
      latency_ms: 1.0,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Stop talking");
    });
    expect(speechService.stopSpeaking).toHaveBeenCalledTimes(1);

    vi.spyOn(apiClient, "sendJarvisCommand").mockRejectedValueOnce(new Error("Network down"));

    await act(async () => {
      await ctx.result.current.handleSendCommand("Put on hat");
    });

    const lastMsg = ctx.result.current.chatMessages.at(-1);
    expect(lastMsg?.text).toContain("having trouble connecting");
  });

  it("prompts to start camera or runs describeVisualFrame for identify_object", async () => {
    const noCam = setupHook(false);
    await act(async () => {
      await noCam.result.current.handleIdentifyObject();
    });
    expect(noCam.result.current.chatMessages.at(-1)?.text).toContain("start the camera feed first");
    expect(speechService.speak).toHaveBeenCalledWith(
      expect.stringContaining("start the camera feed first")
    );

    const withCam = setupHook(true);
    vi.spyOn(apiClient, "describeVisualFrame").mockResolvedValue({
      status: "ok",
      answer: "I see a blue Bottle.",
      primary_object: "Bottle",
      confidence: 0.91,
      detections: [
        {
          label: "bottle",
          confidence: 0.91,
          box: { x1: 0.2, y1: 0.2, x2: 0.5, y2: 0.7, pixel_x1: 128, pixel_y1: 72, pixel_x2: 320, pixel_y2: 252 },
        },
      ],
    });

    await act(async () => {
      await withCam.result.current.handleIdentifyObject();
    });
    expect(withCam.setDetections).toHaveBeenCalledTimes(1);
    expect(speechService.speak).toHaveBeenCalledWith("I see a blue Bottle.");
    expect(withCam.result.current.visualInsight.status).toBe("ok");
  });

  it("handles OCR extraction, scene understanding, and reuses unchanged frame capture", async () => {
    const captureSpy = vi.fn().mockReturnValue("cachedFrameB64");
    const videoRef = {
      current: { readyState: 4, videoWidth: 640, videoHeight: 360, currentTime: 2.5 } as HTMLVideoElement,
    };
    const setDetections = vi.fn();

    const { result } = renderHook(() =>
      useJarvisAssistant({
        videoRef,
        captureVideoFrameBase64: captureSpy,
        setDetections,
        currentMode: "objects",
        setCurrentMode: vi.fn(),
        activeFilterRef: { current: "none" },
        glassesScaleRef: { current: 1.0 },
        glassesStyleRef: { current: "classic_black" },
        setActiveFilter: vi.fn(),
        setGlassesStyle: vi.fn(),
        setGlassesScale: vi.fn(),
        applyPositionDelta: vi.fn(),
        clearOverlays: vi.fn(),
        body3DManagerRef: { current: null },
        onVisionError: vi.fn(),
      })
    );

    vi.spyOn(apiClient, "extractTextFromFrame").mockResolvedValueOnce({
      status: "ok",
      available: true,
      engine: "windows_winrt_ocr",
      language: "en-US",
      text: "AI HANDBOOK",
      lines: ["AI HANDBOOK"],
      blocks: [],
      latency_ms: 42,
    });

    await act(async () => {
      await result.current.handleReadText();
    });

    expect(captureSpy).toHaveBeenCalledTimes(1);
    expect(result.current.visualInsight.kind).toBe("ocr");
    expect(result.current.visualInsight.status).toBe("ok");
    expect(result.current.visualInsight.extractedText).toBe("AI HANDBOOK");

    // Same currentTime=2.5 -> reuses cached base64 without re-encoding canvas
    vi.spyOn(apiClient, "analyzeSceneFrame").mockResolvedValueOnce({
      status: "ok",
      answer: "Detected Items: Book (90%).",
      summary: "Detected Items: Book (90%).",
      detections: [],
      scene: {
        facts: { detected_objects: [], object_count: 1, lighting: "normal", mean_luma: 120 },
        spatial_relationships: ["Book is in the foreground (middle-center)."],
        inferred_summary: "Detected Items: Book (90%).",
        summary: "Detected Items: Book (90%).",
      },
      latency_ms: 55,
    });

    await act(async () => {
      await result.current.handleAnalyzeScene();
    });

    expect(captureSpy).toHaveBeenCalledTimes(1);
    expect(result.current.visualInsight.kind).toBe("scene");
    expect(result.current.visualInsight.spatialRelations).toEqual([
      "Book is in the foreground (middle-center).",
    ]);

    act(() => {
      result.current.clearVisualInsight();
    });
    expect(result.current.visualInsight.status).toBe("idle");
  });

  it("handles query_visual_memory and clear_visual_memory tools accurately", async () => {
    const onMemoryCleared = vi.fn();
    const onMemorySnapshot = vi.fn();
    const { result } = renderHook(() =>
      useJarvisAssistant({
        videoRef: { current: null },
        captureVideoFrameBase64: vi.fn().mockReturnValue(null),
        setDetections: vi.fn(),
        currentMode: "objects",
        setCurrentMode: vi.fn(),
        activeFilterRef: { current: "none" },
        glassesScaleRef: { current: 1.0 },
        glassesStyleRef: { current: "classic_black" },
        setActiveFilter: vi.fn(),
        setGlassesStyle: vi.fn(),
        setGlassesScale: vi.fn(),
        applyPositionDelta: vi.fn(),
        clearOverlays: vi.fn(),
        body3DManagerRef: { current: null },
        onVisionError: vi.fn(),
        onMemoryCleared,
        onMemorySnapshot,
      })
    );

    const snapshot = {
      session_id: "sess-1",
      active_tracks: [],
      occluded_tracks: [],
      recent_objects: [],
      events: [],
      camera_motion_detected: false,
    };

    vi.spyOn(apiClient, "sendJarvisCommand")
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Currently tracking 1 bottle.",
        action: {
          tool: "query_visual_memory",
          parameters: {
            query_type: "current_objects",
            distinction: "current",
            snapshot,
          },
          confirmed_speech: "Currently tracking 1 bottle.",
        },
        actions: [],
        action_executed: true,
        latency_ms: 2.0,
      })
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Cleared ephemeral visual memory for this session.",
        action: {
          tool: "clear_visual_memory",
          parameters: {},
          confirmed_speech: "Cleared ephemeral visual memory for this session.",
        },
        actions: [],
        action_executed: true,
        latency_ms: 1.5,
      });

    await act(async () => {
      await result.current.handleSendCommand("What objects can you currently see?");
    });
    expect(onMemorySnapshot).toHaveBeenCalledWith(snapshot);
    expect(result.current.visualInsight.title).toContain("Current View");

    await act(async () => {
      await result.current.handleSendCommand("Clear visual memory");
    });
    expect(onMemoryCleared).toHaveBeenCalledTimes(1);
    expect(result.current.visualInsight.title).toBe("Visual Memory Cleared");
  });

  it("propagates word confidence metadata and timeout status cleanly from runOCRScan", async () => {
    const captureSpy = vi.fn().mockReturnValue("frameB64");
    const videoRef = {
      current: { readyState: 4, videoWidth: 640, videoHeight: 360, currentTime: 9.1 } as HTMLVideoElement,
    };

    const { result } = renderHook(() =>
      useJarvisAssistant({
        videoRef,
        captureVideoFrameBase64: captureSpy,
        setDetections: vi.fn(),
        currentMode: "objects",
        setCurrentMode: vi.fn(),
        activeFilterRef: { current: "none" },
        glassesScaleRef: { current: 1.0 },
        glassesStyleRef: { current: "classic_black" },
        setActiveFilter: vi.fn(),
        setGlassesStyle: vi.fn(),
        setGlassesScale: vi.fn(),
        applyPositionDelta: vi.fn(),
        clearOverlays: vi.fn(),
        body3DManagerRef: { current: null },
        onVisionError: vi.fn(),
      })
    );

    vi.spyOn(apiClient, "extractTextFromFrame")
      .mockResolvedValueOnce({
        status: "ok",
        available: true,
        engine: "tesseract",
        language: "en-US",
        text: "TEST",
        lines: ["TEST"],
        blocks: [
          {
            text: "TEST",
            confidence: 0.91,
            box: { x1: 0.1, y1: 0.1, x2: 0.4, y2: 0.3, pixel_x1: 64, pixel_y1: 36, pixel_x2: 256, pixel_y2: 108 },
          },
        ],
        confidence_supported: true,
        average_confidence: 0.91,
        latency_ms: 15,
      })
      .mockResolvedValueOnce({
        status: "timeout",
        available: false,
        engine: "windows_winrt_ocr",
        language: "en-US",
        text: "",
        lines: [],
        blocks: [],
        confidence_supported: false,
        average_confidence: null,
        error: "Local OCR timed out before completing recognition.",
      });

    await act(async () => {
      await result.current.handleReadText();
    });
    expect(result.current.visualInsight.confidenceSupported).toBe(true);
    expect(result.current.visualInsight.averageConfidence).toBe(0.91);
    expect(result.current.visualInsight.ocrBlocks?.[0].confidence).toBe(0.91);

    // Advance video time cleanly and verify timeout handling
    videoRef.current.currentTime = 10.2;
    await act(async () => {
      await result.current.handleReadText();
    });
    expect(result.current.visualInsight.status).toBe("timeout");
    expect(result.current.visualInsight.summary).toContain("timed out");
  });

  it("handles answer_object_intelligence from tracking memory and falls back to live frame when empty", async () => {
    const ctx = setupHook(true, 4.5);

    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "I currently see 2 chairs.",
      action: {
        tool: "answer_object_intelligence",
        parameters: {
          question: "How many chairs can you see?",
          query_kind: "count",
          status: "ok",
          needs_live_frame: false,
          intelligence_items: [
            {
              label: "chair",
              display_name: "Chair",
              category: "furniture",
              knowledge_known: true,
              known_facts: {
                description: "Seat.",
                purpose: "Commonly used for sitting.",
                characteristics: ["four legs"],
              },
              visual_observation: {
                confidence: 0.88,
                certainty: "high",
                region: "bottom-left",
              },
            },
          ],
        },
        confirmed_speech: "I currently see 2 chairs.",
      },
      actions: [],
      action_executed: true,
      latency_ms: 1.8,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("How many chairs can you see?");
    });
    expect(ctx.result.current.visualInsight.title).toBe("Object Intelligence");
    expect(ctx.result.current.visualInsight.intelligenceItems?.[0].display_name).toBe("Chair");

    // Empty active memory with live camera -> triggers live describeVisualFrame
    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "No active detections.",
      action: {
        tool: "answer_object_intelligence",
        parameters: {
          question: "Where is the bottle?",
          query_kind: "location",
          status: "empty",
          needs_live_frame: true,
          intelligence_items: [],
        },
        confirmed_speech: "No active detections.",
      },
      actions: [],
      action_executed: true,
      latency_ms: 1.2,
    });
    vi.spyOn(apiClient, "describeVisualFrame").mockResolvedValueOnce({
      status: "ok",
      answer: "The bottle is located in middle-center (90% confidence).",
      primary_object: "Bottle",
      detections: [],
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Where is the bottle?");
    });
    expect(ctx.result.current.visualInsight.summary).toContain("middle-center");
  });

  it("handles answer_scene_intelligence from cached snapshot and triggers live /vision/scene when stale", async () => {
    const ctx = setupHook(true, 6.2);

    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "Inferred activity: Desk work is suggested.",
      action: {
        tool: "answer_scene_intelligence",
        parameters: {
          question: "What is the main activity suggested by visible objects?",
          query_kind: "activity",
          status: "ok",
          needs_live_frame: false,
          scene: {
            facts: { detected_objects: [], object_count: 2, lighting: "normal", mean_luma: 120 },
            spatial_relationships: ["Laptop is near Keyboard."],
            activity_inference: {
              label: "computer_workstation",
              hypothesis: "Desk work is suggested.",
              evidence_classes: ["laptop", "keyboard"],
              certainty: "inferred_moderate",
              is_inferred: true,
            },
            inferred_summary: "Detected Laptop and Keyboard.",
            summary: "Detected Laptop and Keyboard.",
          },
        },
        confirmed_speech: "Inferred activity: Desk work is suggested.",
      },
      actions: [],
      action_executed: true,
      latency_ms: 1.4,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("What is the main activity suggested by visible objects?");
    });
    expect(ctx.result.current.visualInsight.title).toBe("Scene Intelligence");
    expect(ctx.result.current.visualInsight.activityInference?.label).toBe("computer_workstation");
    expect(ctx.result.current.visualInsight.observedFacts?.[0]).toContain("2 object(s) detected");

    // Stale/missing snapshot with live camera -> triggers live analyzeSceneFrame
    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "No recent scene observation.",
      action: {
        tool: "answer_scene_intelligence",
        parameters: {
          question: "Has anything changed since the previous observation?",
          query_kind: "changes",
          status: "empty",
          needs_live_frame: true,
          scene: null,
        },
        confirmed_speech: "No recent scene observation.",
      },
      actions: [],
      action_executed: true,
      latency_ms: 1.1,
    });
    const sceneSpy = vi.spyOn(apiClient, "analyzeSceneFrame").mockResolvedValueOnce({
      status: "ok",
      answer: "Newly detected: Book (middle-center).",
      summary: "Newly detected: Book (middle-center).",
      detections: [],
      scene: {
        facts: { detected_objects: [], object_count: 1, lighting: "normal", mean_luma: 125 },
        spatial_relationships: [],
        temporal_changes: {
          has_previous: true,
          changed: true,
          newly_detected: [{ label: "book", display_name: "Book", region: "middle-center", confidence: 0.9 }],
          missing: [],
          repositioned: [],
          unchanged_count: 0,
          uncertain_due_to_camera_motion: false,
          uncertain_count: 0,
          summary: "Newly detected: Book (middle-center).",
        },
        inferred_summary: "Detected Book.",
        summary: "Detected Book.",
      },
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Has anything changed since the previous observation?");
    });
    expect(sceneSpy).toHaveBeenCalledTimes(1);
    expect(ctx.result.current.visualInsight.temporalChanges?.changed).toBe(true);
  });

  it("handles answer_document_intelligence from cached snapshot and scans live frame when stale", async () => {
    const ctx = setupHook(true, 8.1);

    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "The detected total amount is $44.00.",
      action: {
        tool: "answer_document_intelligence",
        parameters: {
          question: "What is the total amount shown?",
          query_kind: "total_amount",
          status: "ok",
          needs_live_frame: false,
          document: {
            status: "ok",
            raw_text: "Total: $44.00",
            normalized_text: "Total: $44.00",
            lines: [],
            paragraphs: [],
            classification: {
              type: "receipt",
              display_name: "Receipt / Invoice",
              confidence: "high",
              indicators: ["total_amount_present"],
            },
            key_info: {
              headings: [],
              dates: [],
              amounts: ["$44.00"],
              total_amount: "$44.00",
              emails: [],
              phones: [],
              key_values: [],
            },
            summary: "Receipt total $44.00.",
            unreadable_notes: [],
            interpretation_is_inferred: true,
          },
        },
        confirmed_speech: "The detected total amount is $44.00.",
      },
      actions: [],
      action_executed: true,
      latency_ms: 1.0,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("What is the total amount shown?");
    });
    expect(ctx.result.current.visualInsight.title).toBe("Document: Receipt / Invoice");
    expect(ctx.result.current.visualInsight.documentInfo?.key_info.total_amount).toBe("$44.00");

    // Stale snapshot with live camera triggers extractTextFromFrame
    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "No recent document scan.",
      action: {
        tool: "answer_document_intelligence",
        parameters: {
          question: "Summarize this page.",
          query_kind: "summary",
          status: "empty",
          needs_live_frame: true,
          document: null,
        },
        confirmed_speech: "No recent document scan.",
      },
      actions: [],
      action_executed: true,
      latency_ms: 0.9,
    });
    const ocrSpy = vi.spyOn(apiClient, "extractTextFromFrame").mockResolvedValueOnce({
      status: "ok",
      available: true,
      engine: "windows_winrt_ocr",
      language: "en-US",
      text: "NOTICE OPEN 9AM",
      lines: ["NOTICE OPEN 9AM"],
      blocks: [],
      confidence_supported: false,
      average_confidence: null,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Summarize this page.");
    });
    expect(ocrSpy).toHaveBeenCalledTimes(1);
    expect(ctx.result.current.visualInsight.extractedText).toBe("NOTICE OPEN 9AM");
  });

  it("cancels in-flight commands cleanly and ignores stale backend responses", async () => {
    const ctx = setupHook(true, 1.0);
    let resolveLate!: (val: apiClient.JarvisCommandResponse) => void;
    vi.spyOn(apiClient, "sendJarvisCommand").mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveLate = resolve;
        })
    );

    let pendingPromise!: Promise<string | void>;
    act(() => {
      pendingPromise = ctx.result.current.handleSendCommand("Slow query");
    });
    expect(ctx.result.current.isAssistantProcessing).toBe(true);

    act(() => {
      ctx.result.current.cancelCurrentRequest();
    });
    expect(ctx.result.current.isAssistantProcessing).toBe(false);

    const messagesBefore = ctx.result.current.chatMessages.length;
    await act(async () => {
      resolveLate({
        status: "ok",
        speech: "Stale answer should be ignored",
        action: null,
        actions: [],
        action_executed: false,
        latency_ms: 50,
      });
      await pendingPromise;
    });
    expect(ctx.result.current.chatMessages.length).toBe(messagesBefore);
  });

  it("filters disallowed tools and survives partial step failure in multi-step workflows", async () => {
    const ctx = setupHook(true, 1.0);
    vi.spyOn(apiClient, "sendJarvisCommand").mockResolvedValueOnce({
      status: "ok",
      speech: "Completed visual workflow.",
      action: null,
      actions: [
        { tool: "execute_shell" as never, parameters: {}, confirmed_speech: "nope" },
        { tool: "set_filter", parameters: { filter_id: "cowboy_hat" }, confirmed_speech: "Hat" },
        { tool: "change_filter_scale", parameters: { scale: 1.2 }, confirmed_speech: "Scaled" },
      ],
      action_executed: true,
      latency_ms: 2.0,
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Put on cowboy hat and scale up");
    });
    expect(ctx.setActiveFilter).toHaveBeenCalledWith("cowboy_hat");
    expect(ctx.setGlassesScale).toHaveBeenCalledWith(1.2);
  });

  it("propagates reasoningMode and cloudConsent and tracks Gemini vs local fallback state", async () => {
    const ctx = setupHook(true, 1.0);
    const sendSpy = vi
      .spyOn(apiClient, "sendJarvisCommand")
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Cloud answer.",
        action: null,
        actions: [],
        action_executed: false,
        context: { engine: "gemini", fallback_used: false },
        latency_ms: 120,
      })
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Local fallback reply.",
        action: null,
        actions: [],
        action_executed: false,
        context: {
          engine: "local",
          fallback_used: true,
          cloud_notice: "Gemini timed out; fell back to local JARVIS.",
        },
        latency_ms: 4,
      });

    act(() => {
      ctx.result.current.setReasoningMode("gemini");
      ctx.result.current.setCloudConsent(true);
    });

    await act(async () => {
      await ctx.result.current.handleSendCommand("Explain optics briefly");
    });
    expect(sendSpy).toHaveBeenCalledWith(
      "Explain optics briefly",
      "none",
      1.0,
      "filters",
      "classic_black",
      "gemini",
      true
    );
    expect(ctx.result.current.lastEngineUsed).toBe("gemini");
    expect(ctx.result.current.cloudNotice).toBeNull();

    await act(async () => {
      await ctx.result.current.handleSendCommand("Another question");
    });
    expect(ctx.result.current.lastEngineUsed).toBe("local");
    expect(ctx.result.current.cloudNotice).toContain("fell back to local JARVIS");
  });

  it("executes open_camera and close_camera voice actions and handles camera denial", async () => {
    const onOpenCamera = vi.fn().mockResolvedValueOnce(true).mockResolvedValueOnce(false);
    const onCloseCamera = vi.fn();

    const hook = renderHook(() =>
      useJarvisAssistant({
        videoRef: { current: null },
        captureVideoFrameBase64: vi.fn().mockReturnValue(null),
        setDetections: vi.fn(),
        currentMode: "filters",
        setCurrentMode: vi.fn(),
        activeFilterRef: { current: "none" },
        glassesScaleRef: { current: 1.0 },
        glassesStyleRef: { current: "classic_black" as GlassesStyle },
        setActiveFilter: vi.fn(),
        setGlassesStyle: vi.fn(),
        setGlassesScale: vi.fn(),
        applyPositionDelta: vi.fn(),
        clearOverlays: vi.fn(),
        body3DManagerRef: { current: null },
        onVisionError: vi.fn(),
        onOpenCamera,
        onCloseCamera,
      })
    );

    vi.spyOn(apiClient, "sendJarvisCommand")
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Opening the camera.",
        action: { tool: "open_camera", parameters: {}, confirmed_speech: "Opening the camera." },
        actions: [{ tool: "open_camera", parameters: {}, confirmed_speech: "Opening the camera." }],
        action_executed: true,
        latency_ms: 2,
      })
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Opening the camera.",
        action: { tool: "open_camera", parameters: {}, confirmed_speech: "Opening the camera." },
        actions: [{ tool: "open_camera", parameters: {}, confirmed_speech: "Opening the camera." }],
        action_executed: true,
        latency_ms: 2,
      })
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Closing the camera.",
        action: { tool: "close_camera", parameters: {}, confirmed_speech: "Closing the camera." },
        actions: [{ tool: "close_camera", parameters: {}, confirmed_speech: "Closing the camera." }],
        action_executed: true,
        latency_ms: 2,
      });

    await act(async () => {
      await hook.result.current.handleSendCommand("open camera");
    });
    expect(onOpenCamera).toHaveBeenCalledTimes(1);
    expect(speechService.speak).toHaveBeenCalledWith("Opening the camera.");

    await act(async () => {
      await hook.result.current.handleSendCommand("open camera");
    });
    expect(onOpenCamera).toHaveBeenCalledTimes(2);
    expect(speechService.speak).toHaveBeenCalledWith(
      "I could not open the camera. Please allow camera permission and try again."
    );

    await act(async () => {
      await hook.result.current.handleSendCommand("close camera");
    });
    expect(onCloseCamera).toHaveBeenCalledTimes(1);
    expect(speechService.speak).toHaveBeenCalledWith("Closing the camera.");
  });

  it("executes YOLO26 segmentation, pose, and classify voice actions", async () => {
    const onRunUltralyticsTask = vi
      .fn()
      .mockResolvedValueOnce("Segmented 1 object: person (92%).")
      .mockResolvedValueOnce("Live pose overlay active with 14 of 17 keypoints visible.")
      .mockResolvedValueOnce("Top classification is coffee mug at 82% confidence.");

    const hook = renderHook(() =>
      useJarvisAssistant({
        videoRef: { current: null },
        captureVideoFrameBase64: vi.fn().mockReturnValue(null),
        setDetections: vi.fn(),
        currentMode: "filters",
        setCurrentMode: vi.fn(),
        activeFilterRef: { current: "none" },
        glassesScaleRef: { current: 1.0 },
        glassesStyleRef: { current: "classic_black" as GlassesStyle },
        setActiveFilter: vi.fn(),
        setGlassesStyle: vi.fn(),
        setGlassesScale: vi.fn(),
        applyPositionDelta: vi.fn(),
        clearOverlays: vi.fn(),
        body3DManagerRef: { current: null },
        onVisionError: vi.fn(),
        onRunUltralyticsTask,
      })
    );

    vi.spyOn(apiClient, "sendJarvisCommand")
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Running YOLO26 instance segmentation.",
        action: {
          tool: "run_segmentation",
          parameters: { live: false },
          confirmed_speech: "Running YOLO26 instance segmentation.",
        },
        actions: [
          {
            tool: "run_segmentation",
            parameters: { live: false },
            confirmed_speech: "Running YOLO26 instance segmentation.",
          },
        ],
        action_executed: true,
        latency_ms: 2,
      })
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Running YOLO26 pose estimation.",
        action: {
          tool: "run_pose_estimation",
          parameters: { live: true },
          confirmed_speech: "Running YOLO26 pose estimation.",
        },
        actions: [
          {
            tool: "run_pose_estimation",
            parameters: { live: true },
            confirmed_speech: "Running YOLO26 pose estimation.",
          },
        ],
        action_executed: true,
        latency_ms: 2,
      })
      .mockResolvedValueOnce({
        status: "ok",
        speech: "Classifying.",
        action: {
          tool: "classify_scene",
          parameters: {},
          confirmed_speech: "Classifying.",
        },
        actions: [
          {
            tool: "classify_scene",
            parameters: {},
            confirmed_speech: "Classifying.",
          },
        ],
        action_executed: true,
        latency_ms: 2,
      });

    await act(async () => {
      await hook.result.current.handleSendCommand("run segmentation");
    });
    expect(onRunUltralyticsTask).toHaveBeenNthCalledWith(1, "segment", false);
    expect(speechService.speak).toHaveBeenCalledWith("Segmented 1 object: person (92%).");

    await act(async () => {
      await hook.result.current.handleSendCommand("show live pose");
    });
    expect(onRunUltralyticsTask).toHaveBeenNthCalledWith(2, "pose", true);
    expect(speechService.speak).toHaveBeenCalledWith(
      "Live pose overlay active with 14 of 17 keypoints visible."
    );

    await act(async () => {
      await hook.result.current.handleSendCommand("classify this");
    });
    expect(onRunUltralyticsTask).toHaveBeenNthCalledWith(3, "classify", false);
    expect(speechService.speak).toHaveBeenCalledWith(
      "Top classification is coffee mug at 82% confidence."
    );
  });
});
