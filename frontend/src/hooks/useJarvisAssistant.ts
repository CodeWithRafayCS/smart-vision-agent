import { MutableRefObject, useCallback, useEffect, useRef, useState } from "react";
import {
  analyzeSceneFrame,
  ApplicationActionPayload,
  describeVisualFrame,
  DetectedObjectItem,
  DocumentIntelligenceResult,
  extractTextFromFrame,
  isBackendAvailable,
  ObjectIntelligenceItem,
  ObjectInventorySummary,
  OCRWordBlock,
  ReasoningMode,
  SceneActivityInference,
  SceneStructure,
  SceneTemporalChanges,
  sendJarvisCommand,
  VisualMemorySnapshotResponse,
} from "../api/client";
import {
  browserAnalyzeScene,
  browserDescribeVisual,
  browserExtractText,
} from "../vision/browserVisionEngine";
import { resolveLocalJarvisCommand } from "../vision/localJarvisBrain";
import { ChatMessageItem } from "../components/JarvisPanel";
import { DashboardMode } from "../components/ModeTabs";
import { Body3DManager } from "../vision/body3DManager";
import {
  AVAILABLE_3D_MODELS,
  GlassesStyle,
  OVERLAY_2D_IDS,
} from "../vision/filterCatalog";
import { speechService } from "../vision/speechService";

export interface VisualInsightState {
  kind: "object" | "ocr" | "scene";
  status: "idle" | "loading" | "ok" | "empty" | "unavailable" | "timeout" | "error";
  title: string;
  summary: string;
  extractedText?: string;
  ocrEngine?: string | null;
  confidenceSupported?: boolean;
  averageConfidence?: number | null;
  ocrBlocks?: OCRWordBlock[];
  documentInfo?: DocumentIntelligenceResult;
  intelligenceItems?: ObjectIntelligenceItem[];
  objectInventory?: ObjectInventorySummary;
  observedFacts?: string[];
  activityInference?: SceneActivityInference;
  temporalChanges?: SceneTemporalChanges;
  spatialRelations?: string[];
  warnings?: string[];
  latencyMs?: number;
}

const ALLOWED_JARVIS_TOOLS = new Set<string>([
  "set_filter",
  "set_glasses_style",
  "remove_filter",
  "change_filter_scale",
  "change_filter_position",
  "set_mode",
  "identify_object",
  "extract_text",
  "describe_scene",
  "query_visual_memory",
  "clear_visual_memory",
  "answer_object_intelligence",
  "answer_scene_intelligence",
  "answer_document_intelligence",
  "open_camera",
  "close_camera",
  "run_segmentation",
  "run_pose_estimation",
  "classify_scene",
  "set_background_effect",
  "detect_faces",
  "set_motionsense",
  "set_air_drawing",
  "clear_drawing",
  "undo_drawing",
  "next_brush_color",
  "take_screenshot",
  "set_recording",
  "set_location_ar",
  "set_mystic_mode",
  "cast_mystic_spell",
  "set_mystic_element",
  "clear_mystic_spells",
  "set_studio_experience",
  "stop_speech",
  "reset_session",
]);

const MAX_CLIENT_TOOL_STEPS = 4;

const IDLE_VISUAL_INSIGHT: VisualInsightState = {
  kind: "object",
  status: "idle",
  title: "",
  summary: "",
};

const INITIAL_MESSAGES: ChatMessageItem[] = [
  {
    id: "init-1",
    sender: "jarvis",
    text: "Greetings. I am JARVIS, your real-time Vision AI Assistant. You can command 3D filters, extract text with local OCR, analyze scene context, or track full-body accessories. How may I assist you?",
    timestamp: "Online",
  },
];

interface UseJarvisAssistantArgs {
  videoRef: MutableRefObject<HTMLVideoElement | null>;
  captureVideoFrameBase64: (
    video: HTMLVideoElement,
    maxWidth?: number,
    quality?: number
  ) => string | null;
  setDetections: (dets: DetectedObjectItem[]) => void;
  currentMode: DashboardMode;
  setCurrentMode: (mode: DashboardMode) => void;
  activeFilterRef: MutableRefObject<string>;
  glassesScaleRef: MutableRefObject<number>;
  glassesStyleRef: MutableRefObject<GlassesStyle>;
  setActiveFilter: (next: string | ((prev: string) => string)) => void;
  setGlassesStyle: (style: GlassesStyle) => void;
  setGlassesScale: (scale: number) => void;
  applyPositionDelta: (dy: number, dz: number) => void;
  clearOverlays: () => void;
  body3DManagerRef: MutableRefObject<Body3DManager | null>;
  onVisionError: (err: string | null) => void;
  onMemoryCleared?: () => void;
  onMemorySnapshot?: (snapshot: VisualMemorySnapshotResponse) => void;
  onOpenCamera?: () => Promise<boolean> | void;
  onCloseCamera?: () => void;
  onRunUltralyticsTask?: (
    task: "segment" | "pose" | "classify",
    live?: boolean
  ) => Promise<string | void>;
  onSetBackgroundEffect?: (mode: "off" | "blur" | "violet") => void;
  onDetectFaces?: () => Promise<string | void>;
  onSetMotionSense?: (enabled: boolean) => void;
  onSetAirDrawing?: (enabled: boolean) => void;
  onClearDrawing?: () => void;
  onUndoDrawing?: () => void;
  onNextBrushColor?: () => string | void;
  onTakeScreenshot?: () => string | void;
  onSetRecording?: (enabled: boolean) => string | void;
  onSetLocationAR?: (enabled: boolean) => void;
  onSetMysticMode?: (enabled: boolean) => void;
  onCastMysticSpell?: (spell: string) => void;
  onSetMysticElement?: (element: string) => void;
  onClearMysticSpells?: () => void;
  onSetStudioExperience?: (experience: string) => void;
}

export function useJarvisAssistant({
  videoRef,
  captureVideoFrameBase64,
  setDetections,
  currentMode,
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
  onMemoryCleared,
  onMemorySnapshot,
  onOpenCamera,
  onCloseCamera,
  onRunUltralyticsTask,
  onSetBackgroundEffect,
  onDetectFaces,
  onSetMotionSense,
  onSetAirDrawing,
  onClearDrawing,
  onUndoDrawing,
  onNextBrushColor,
  onTakeScreenshot,
  onSetRecording,
  onSetLocationAR,
  onSetMysticMode,
  onCastMysticSpell,
  onSetMysticElement,
  onClearMysticSpells,
  onSetStudioExperience,
}: UseJarvisAssistantArgs) {
  const [voiceResponses, setVoiceResponses] = useState<boolean>(true);
  const voiceResponsesRef = useRef<boolean>(voiceResponses);
  const currentModeRef = useRef<DashboardMode>(currentMode);
  const [reasoningMode, setReasoningMode] = useState<ReasoningMode>("auto");
  const [cloudConsent, setCloudConsent] = useState<boolean>(false);
  const [lastEngineUsed, setLastEngineUsed] = useState<"local" | "gemini">("local");
  const [cloudNotice, setCloudNotice] = useState<string | null>(null);
  const reasoningModeRef = useRef<ReasoningMode>(reasoningMode);
  const cloudConsentRef = useRef<boolean>(cloudConsent);

  const [chatMessages, setChatMessages] = useState<ChatMessageItem[]>(INITIAL_MESSAGES);
  const [isAssistantProcessing, setIsAssistantProcessing] = useState<boolean>(false);
  const [executingStatus, setExecutingStatus] = useState<string | null>(null);
  const [visualInsight, setVisualInsight] = useState<VisualInsightState>(IDLE_VISUAL_INSIGHT);
  const lastCapturedFrameRef = useRef<{ videoTime: number; base64: string } | null>(null);
  const activeRequestSeqRef = useRef<number>(0);

  useEffect(() => {
    voiceResponsesRef.current = voiceResponses;
    if (!voiceResponses) {
      speechService.stopSpeaking();
    }
  }, [voiceResponses]);

  useEffect(() => {
    currentModeRef.current = currentMode;
  }, [currentMode]);

  useEffect(() => {
    reasoningModeRef.current = reasoningMode;
    if (reasoningMode === "local") {
      setCloudNotice(null);
      setLastEngineUsed("local");
    }
  }, [reasoningMode]);

  useEffect(() => {
    cloudConsentRef.current = cloudConsent;
  }, [cloudConsent]);

  const clearVisualInsight = useCallback(() => {
    setVisualInsight(IDLE_VISUAL_INSIGHT);
  }, []);

  const clearFrameCache = useCallback(() => {
    lastCapturedFrameRef.current = null;
  }, []);

  const cancelCurrentRequest = useCallback(() => {
    activeRequestSeqRef.current += 1;
    speechService.stopSpeaking();
    speechService.stopListening();
    setIsAssistantProcessing(false);
    setExecutingStatus(null);
  }, []);

  const speakAndDisplay = useCallback((speechText: string, actionPayload?: ApplicationActionPayload | null) => {
    const jarvisMsg: ChatMessageItem = {
      id: `jarvis-${Date.now()}`,
      sender: "jarvis",
      text: speechText,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      action: actionPayload ?? null,
    };
    setChatMessages((prev) => [...prev, jarvisMsg]);

    if (voiceResponsesRef.current && speechText) {
      speechService.speak(speechText);
    }
    setExecutingStatus(null);
  }, []);

  const getFrameBase64ReusingUnchanged = useCallback(
    (video: HTMLVideoElement): string | null => {
      const vt = typeof video.currentTime === "number" ? video.currentTime : -1;
      if (vt > 0 && lastCapturedFrameRef.current && lastCapturedFrameRef.current.videoTime === vt) {
        return lastCapturedFrameRef.current.base64;
      }
      const b64 = captureVideoFrameBase64(video, 640, 0.88);
      if (b64 && vt > 0) {
        lastCapturedFrameRef.current = { videoTime: vt, base64: b64 };
      }
      return b64;
    },
    [captureVideoFrameBase64]
  );

  const runVisualIdentification = useCallback(
    async (promptText: string, addUserMessage: boolean): Promise<string> => {
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        const msg = "Please start the camera feed first so I can inspect what you are holding.";
        setVisualInsight({
          kind: "object",
          status: "unavailable",
          title: "Camera Required",
          summary: msg,
        });
        speakAndDisplay(msg, null);
        return msg;
      }

      setExecutingStatus("Inspecting camera feed...");
      setIsAssistantProcessing(true);
      setVisualInsight({
        kind: "object",
        status: "loading",
        title: "Identifying Object",
        summary: "Inspecting live camera frame...",
      });

      if (addUserMessage) {
        setChatMessages((prev) => [
          ...prev,
          {
            id: `user-${Date.now()}`,
            sender: "user",
            text: "What am I holding / what do you see?",
            timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          },
        ]);
      }

      try {
        const base64 = getFrameBase64ReusingUnchanged(video);
        if (!base64) {
          const msg = "Unable to capture a frame from the camera.";
          setVisualInsight({ kind: "object", status: "error", title: "Capture Error", summary: msg });
          speakAndDisplay(msg, null);
          return msg;
        }

        const desc = isBackendAvailable()
          ? await describeVisualFrame(base64, promptText)
          : await browserDescribeVisual(base64, promptText);
        const dets = desc.detections ?? [];
        setDetections(dets);
        setVisualInsight({
          kind: "object",
          status: dets.length > 0 || desc.primary_object ? "ok" : "empty",
          title: desc.primary_object ? `Object: ${desc.primary_object}` : "Object Inspection",
          summary: desc.answer,
          extractedText: desc.ocr?.text || undefined,
          ocrEngine: desc.ocr?.engine,
          intelligenceItems: desc.intelligence_items,
          objectInventory: desc.inventory,
          spatialRelations: desc.scene?.spatial_relationships,
          latencyMs: desc.latency_ms,
        });

        speakAndDisplay(desc.answer, {
          tool: "identify_object",
          parameters: {
            prompt: promptText,
            primary_object: desc.primary_object ?? null,
            count: dets.length,
            answer: desc.answer,
          },
          confirmed_speech: desc.answer,
        });
        return desc.answer;
      } catch (err) {
        const msg = "Visual inference failed. Please ensure the backend is running and the item is well lit.";
        setVisualInsight({
          kind: "object",
          status: "error",
          title: "Visual Inference Error",
          summary: err instanceof Error ? err.message : msg,
        });
        speakAndDisplay(msg, null);
        return msg;
      } finally {
        setIsAssistantProcessing(false);
        setExecutingStatus(null);
      }
    },
    [getFrameBase64ReusingUnchanged, setDetections, speakAndDisplay, videoRef]
  );

  const runOCRScan = useCallback(
    async (addUserMessage: boolean = true): Promise<string> => {
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        const msg = "Please start the camera feed first so I can read visible text.";
        setVisualInsight({
          kind: "ocr",
          status: "unavailable",
          title: "Local OCR",
          summary: msg,
        });
        speakAndDisplay(msg, null);
        return msg;
      }

      setExecutingStatus("Extracting visible text...");
      setIsAssistantProcessing(true);
      setVisualInsight({
        kind: "ocr",
        status: "loading",
        title: "Local OCR",
        summary: "Reading visible text from camera frame...",
      });

      if (addUserMessage) {
        setChatMessages((prev) => [
          ...prev,
          {
            id: `user-${Date.now()}`,
            sender: "user",
            text: "Read visible text in front of the camera.",
            timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          },
        ]);
      }

      try {
        const base64 = getFrameBase64ReusingUnchanged(video);
        if (!base64) {
          const msg = "Unable to capture a frame for OCR.";
          setVisualInsight({ kind: "ocr", status: "error", title: "Local OCR", summary: msg });
          speakAndDisplay(msg, null);
          return msg;
        }

        const ocr = isBackendAvailable()
          ? await extractTextFromFrame(base64)
          : await browserExtractText(base64);
        const docInfo = ocr.document;
        let reply: string;
        if (ocr.status === "ok" && ocr.text) {
          reply =
            docInfo?.summary && docInfo.classification.type !== "unknown"
              ? docInfo.summary
              : `Extracted text (${ocr.engine || "local OCR"}): "${ocr.text}"`;
        } else if (ocr.status === "unavailable" || ocr.status === "unsupported_language") {
          reply = ocr.error || "Local OCR engine is unavailable on this host.";
        } else if (ocr.status === "timeout") {
          reply = ocr.error || "Local OCR timed out before completing recognition.";
        } else if (ocr.status === "error") {
          reply = ocr.error || "Local OCR encountered an error.";
        } else {
          const warnNote =
            ocr.quality_warnings && ocr.quality_warnings.length > 0
              ? ` ${ocr.quality_warnings.join(" ")}`
              : "";
          reply = `No readable text was detected in the frame.${warnNote}`;
        }

        setVisualInsight({
          kind: "ocr",
          status: ocr.status === "unsupported_language" ? "unavailable" : ocr.status,
          title: docInfo?.classification?.display_name
            ? `Document: ${docInfo.classification.display_name}`
            : `Local OCR${ocr.engine ? ` (${ocr.engine})` : ""}`,
          summary: reply,
          extractedText: ocr.text || undefined,
          ocrEngine: ocr.engine,
          confidenceSupported: Boolean(ocr.confidence_supported),
          averageConfidence: ocr.average_confidence ?? null,
          ocrBlocks: ocr.blocks,
          documentInfo: docInfo,
          warnings: docInfo?.unreadable_notes?.length
            ? docInfo.unreadable_notes
            : ocr.quality_warnings,
          latencyMs: ocr.latency_ms,
        });

        speakAndDisplay(reply, {
          tool: "extract_text",
          parameters: { status: ocr.status, text: ocr.text },
          confirmed_speech: reply,
        });
        return reply;
      } catch (err) {
        const msg = "OCR request failed. Please verify backend connectivity.";
        setVisualInsight({
          kind: "ocr",
          status: "error",
          title: "Local OCR Error",
          summary: err instanceof Error ? err.message : msg,
        });
        speakAndDisplay(msg, null);
        return msg;
      } finally {
        setIsAssistantProcessing(false);
        setExecutingStatus(null);
      }
    },
    [getFrameBase64ReusingUnchanged, speakAndDisplay, videoRef]
  );

  const runSceneUnderstanding = useCallback(
    async (
      promptText: string = "Describe the objects, visible text, and spatial layout of the scene.",
      addUserMessage: boolean = true
    ): Promise<string> => {
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        const msg = "Please start the camera feed first so I can analyze the scene.";
        setVisualInsight({
          kind: "scene",
          status: "unavailable",
          title: "Scene Understanding",
          summary: msg,
        });
        speakAndDisplay(msg, null);
        return msg;
      }

      setExecutingStatus("Analyzing scene context...");
      setIsAssistantProcessing(true);
      setVisualInsight({
        kind: "scene",
        status: "loading",
        title: "Scene Understanding",
        summary: "Combining object detection, spatial layout, and local OCR...",
      });

      if (addUserMessage) {
        setChatMessages((prev) => [
          ...prev,
          {
            id: `user-${Date.now()}`,
            sender: "user",
            text: "Analyze the current scene.",
            timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          },
        ]);
      }

      try {
        const base64 = getFrameBase64ReusingUnchanged(video);
        if (!base64) {
          const msg = "Unable to capture a frame for scene analysis.";
          setVisualInsight({ kind: "scene", status: "error", title: "Scene Understanding", summary: msg });
          speakAndDisplay(msg, null);
          return msg;
        }

        const sceneRes = isBackendAvailable()
          ? await analyzeSceneFrame(base64, promptText, true)
          : await browserAnalyzeScene(base64, promptText, true);
        const dets = sceneRes.detections ?? [];
        setDetections(dets);

        const summary = sceneRes.summary || sceneRes.answer;
        const sceneStruct = sceneRes.scene;
        const observedFacts: string[] = [];
        if (sceneStruct?.facts) {
          observedFacts.push(
            `${sceneStruct.facts.object_count} object(s) detected • Lighting: ${sceneStruct.facts.lighting}`
          );
          if (sceneStruct.inventory?.by_class?.length) {
            observedFacts.push(
              sceneStruct.inventory.by_class
                .slice(0, 4)
                .map((g) => `${g.display_name} ×${g.count}`)
                .join(", ")
            );
          }
        }
        setVisualInsight({
          kind: "scene",
          status: dets.length > 0 || sceneRes.ocr?.text ? "ok" : "empty",
          title: `Scene Context (${dets.length} item${dets.length === 1 ? "" : "s"})`,
          summary,
          extractedText: sceneRes.ocr?.text || undefined,
          ocrEngine: sceneRes.ocr?.engine,
          confidenceSupported: sceneRes.ocr?.confidence_supported,
          observedFacts: observedFacts.length > 0 ? observedFacts : undefined,
          activityInference: sceneStruct?.activity_inference,
          temporalChanges: sceneStruct?.temporal_changes,
          objectInventory: sceneStruct?.inventory ?? sceneRes.inventory,
          spatialRelations: sceneStruct?.spatial_relationships,
          warnings: sceneStruct?.facts?.quality_warnings,
          latencyMs: sceneRes.latency_ms,
        });

        speakAndDisplay(summary, {
          tool: "describe_scene",
          parameters: {
            count: dets.length,
            summary,
          },
          confirmed_speech: summary,
        });
        return summary;
      } catch (err) {
        const msg = "Scene understanding failed. Ensure the backend detector is ready.";
        setVisualInsight({
          kind: "scene",
          status: "error",
          title: "Scene Analysis Error",
          summary: err instanceof Error ? err.message : msg,
        });
        speakAndDisplay(msg, null);
        return msg;
      } finally {
        setIsAssistantProcessing(false);
        setExecutingStatus(null);
      }
    },
    [getFrameBase64ReusingUnchanged, setDetections, speakAndDisplay, videoRef]
  );

  const handleIdentifyObject = useCallback(async (): Promise<void> => {
    await runVisualIdentification(
      "Identify what object is in front of the camera and describe what it is used for.",
      true
    );
  }, [runVisualIdentification]);

  const handleReadText = useCallback(async (): Promise<void> => {
    await runOCRScan(true);
  }, [runOCRScan]);

  const handleAnalyzeScene = useCallback(async (): Promise<void> => {
    await runSceneUnderstanding(
      "Describe the objects, visible text, and spatial layout of the scene.",
      true
    );
  }, [runSceneUnderstanding]);

  const executeSingleTool = useCallback(
    async (
      act: ApplicationActionPayload,
      originalText: string
    ): Promise<{ handledSpeech?: string; unknownFilter?: boolean }> => {
      const { tool, parameters } = act;

      if (tool === "stop_speech") {
        speechService.stopSpeaking();
        return { handledSpeech: "" };
      }

      if (tool === "open_camera") {
        const result = await onOpenCamera?.();
        if (result === false) {
          const msg = "I could not open the camera. Please allow camera permission and try again.";
          speakAndDisplay(msg, null);
          return { handledSpeech: msg };
        }
        return {};
      }

      if (tool === "close_camera") {
        onCloseCamera?.();
        return {};
      }

      if (tool === "run_segmentation" || tool === "run_pose_estimation" || tool === "classify_scene") {
        const task =
          tool === "run_segmentation"
            ? "segment"
            : tool === "run_pose_estimation"
            ? "pose"
            : "classify";
        const live = Boolean(parameters?.live);
        const reply = await onRunUltralyticsTask?.(task, live);
        if (typeof reply === "string" && reply) {
          speakAndDisplay(reply, act);
          return { handledSpeech: reply };
        }
        return {};
      }

      if (tool === "set_background_effect") {
        const m = String(parameters?.mode || "off");
        const nextMode = m === "blur" || m === "violet" ? m : "off";
        onSetBackgroundEffect?.(nextMode);
        return {};
      }

      if (tool === "detect_faces") {
        const reply = await onDetectFaces?.();
        if (typeof reply === "string" && reply) {
          speakAndDisplay(reply, act);
          return { handledSpeech: reply };
        }
        return {};
      }

      if (tool === "set_motionsense") {
        onSetMotionSense?.(Boolean(parameters?.enabled));
        return {};
      }

      if (tool === "set_air_drawing") {
        onSetAirDrawing?.(Boolean(parameters?.enabled));
        return {};
      }

      if (tool === "clear_drawing") {
        onClearDrawing?.();
        return {};
      }

      if (tool === "undo_drawing") {
        onUndoDrawing?.();
        return {};
      }

      if (tool === "next_brush_color") {
        const reply = onNextBrushColor?.();
        if (typeof reply === "string" && reply) {
          speakAndDisplay(reply, act);
          return { handledSpeech: reply };
        }
        return {};
      }

      if (tool === "take_screenshot") {
        const reply = onTakeScreenshot?.();
        if (typeof reply === "string" && reply) {
          speakAndDisplay(reply, act);
          return { handledSpeech: reply };
        }
        return {};
      }

      if (tool === "set_recording") {
        const reply = onSetRecording?.(Boolean(parameters?.enabled));
        if (typeof reply === "string" && reply) {
          speakAndDisplay(reply, act);
          return { handledSpeech: reply };
        }
        return {};
      }

      if (tool === "set_location_ar") {
        onSetLocationAR?.(Boolean(parameters?.enabled));
        return {};
      }

      if (tool === "set_mystic_mode") {
        onSetMysticMode?.(Boolean(parameters?.enabled));
        return {};
      }

      if (tool === "cast_mystic_spell") {
        if (typeof parameters?.spell === "string") {
          onCastMysticSpell?.(parameters.spell);
        }
        return {};
      }

      if (tool === "set_mystic_element") {
        if (typeof parameters?.element === "string") {
          onSetMysticElement?.(parameters.element);
        }
        return {};
      }

      if (tool === "clear_mystic_spells") {
        onClearMysticSpells?.();
        return {};
      }

      if (tool === "set_studio_experience") {
        if (typeof parameters?.experience === "string") {
          onSetStudioExperience?.(parameters.experience);
        }
        return {};
      }

      if (tool === "reset_session") {
        clearFrameCache();
        onMemoryCleared?.();
        clearVisualInsight();
        setChatMessages(INITIAL_MESSAGES);
        return {};
      }

      if (tool === "set_glasses_style" && parameters?.style) {
        const nextStyle = parameters.style as GlassesStyle;
        setGlassesStyle(nextStyle);
        if (activeFilterRef.current !== "glasses3d") {
          setActiveFilter("glasses3d");
        }
        currentModeRef.current = "filters";
        setCurrentMode("filters");
        return {};
      }

      if (tool === "set_filter" && parameters?.filter_id) {
        const fid = String(parameters.filter_id);
        if (parameters?.style) {
          setGlassesStyle(parameters.style as GlassesStyle);
        }

        if (fid === "wings" || fid === "military_armor") {
          setActiveFilter(fid);
          currentModeRef.current = "body";
          setCurrentMode("body");
          if (body3DManagerRef.current) {
            void body3DManagerRef.current
              .setAccessory(fid)
              .then(() => {
                body3DManagerRef.current?.setVisible(true);
                onVisionError(null);
              })
              .catch((err) => {
                const detail = err instanceof Error ? err.message : "Failed to load body accessory";
                onVisionError(`Unable to load 3D accessory '${fid}': ${detail}`);
              });
          }
          return {};
        }

        if (AVAILABLE_3D_MODELS.some((m) => m.id === fid) || OVERLAY_2D_IDS.has(fid)) {
          setActiveFilter(fid);
          currentModeRef.current = "filters";
          setCurrentMode("filters");
          return {};
        }

        if (fid === "none") {
          clearOverlays();
          return {};
        }

        return { unknownFilter: true };
      }

      if (tool === "remove_filter") {
        clearOverlays();
        return {};
      }

      if (tool === "change_filter_scale" && typeof parameters?.scale === "number") {
        setGlassesScale(parameters.scale);
        return {};
      }

      if (tool === "change_filter_position") {
        const dy = typeof parameters?.heightOffset === "number" ? parameters.heightOffset : 0;
        const dz = typeof parameters?.depthOffset === "number" ? parameters.depthOffset : 0;
        applyPositionDelta(dy, dz);
        return {};
      }

      if (tool === "set_mode" && parameters?.mode) {
        const nextMode = parameters.mode as DashboardMode;
        currentModeRef.current = nextMode;
        setCurrentMode(nextMode);
        return {};
      }

      if (tool === "extract_text") {
        const answer = await runOCRScan(false);
        return { handledSpeech: answer };
      }

      if (tool === "describe_scene") {
        const prompt =
          typeof parameters?.prompt === "string" && parameters.prompt
            ? parameters.prompt
            : originalText;
        const answer = await runSceneUnderstanding(prompt, false);
        return { handledSpeech: answer };
      }

      if (tool === "identify_object") {
        const prompt =
          typeof parameters?.prompt === "string" && parameters.prompt
            ? parameters.prompt
            : originalText;
        const answer = await runVisualIdentification(prompt, false);
        return { handledSpeech: answer };
      }

      if (tool === "query_visual_memory") {
        const snap = parameters?.snapshot as VisualMemorySnapshotResponse | undefined;
        const distinction =
          typeof parameters?.distinction === "string" ? parameters.distinction : "none";
        if (snap) {
          onMemorySnapshot?.(snap);
        }
        setVisualInsight({
          kind: "scene",
          status: distinction === "none" ? "empty" : "ok",
          title:
            distinction === "current"
              ? "Visual Memory (Current View)"
              : distinction === "historical"
              ? "Visual Memory (Session History)"
              : distinction === "uncertain"
              ? "Visual Memory (Camera Motion Guard)"
              : "Visual Memory (Empty)",
          summary: act.confirmed_speech,
          warnings: snap?.camera_motion_detected
            ? ["Global camera motion detected — movement inference suppressed."]
            : undefined,
        });
        return {};
      }

      if (tool === "clear_visual_memory") {
        onMemoryCleared?.();
        setVisualInsight({
          kind: "scene",
          status: "empty",
          title: "Visual Memory Cleared",
          summary: "Cleared tracked objects and scene events for this session.",
        });
        return {};
      }

      if (tool === "answer_document_intelligence") {
        const needsLiveFrame = Boolean(parameters?.needs_live_frame);
        const video = videoRef.current;
        if (needsLiveFrame && video && video.readyState >= 2) {
          const answer = await runOCRScan(false);
          return { handledSpeech: answer };
        }
        const docInfo = parameters?.document as DocumentIntelligenceResult | null | undefined;
        const dStatus = typeof parameters?.status === "string" ? parameters.status : "ok";
        setVisualInsight({
          kind: "ocr",
          status:
            dStatus === "empty"
              ? "empty"
              : dStatus === "unavailable"
              ? "unavailable"
              : "ok",
          title: docInfo?.classification?.display_name
            ? `Document: ${docInfo.classification.display_name}`
            : "Document Intelligence",
          summary: act.confirmed_speech,
          extractedText: docInfo?.raw_text || undefined,
          documentInfo: docInfo || undefined,
          warnings: docInfo?.unreadable_notes,
        });
        return {};
      }

      if (tool === "answer_scene_intelligence") {
        const needsLiveFrame = Boolean(parameters?.needs_live_frame);
        const video = videoRef.current;
        if (needsLiveFrame && video && video.readyState >= 2) {
          const question =
            typeof parameters?.question === "string" && parameters.question
              ? parameters.question
              : originalText;
          const answer = await runSceneUnderstanding(question, false);
          return { handledSpeech: answer };
        }
        const sceneStruct = parameters?.scene as SceneStructure | null | undefined;
        const sStatus = typeof parameters?.status === "string" ? parameters.status : "ok";
        const observedFacts: string[] = [];
        if (sceneStruct?.facts) {
          observedFacts.push(
            `${sceneStruct.facts.object_count} object(s) detected • Lighting: ${sceneStruct.facts.lighting}`
          );
        }
        setVisualInsight({
          kind: "scene",
          status:
            sStatus === "empty"
              ? "empty"
              : sStatus === "unavailable"
              ? "unavailable"
              : "ok",
          title: "Scene Intelligence",
          summary: act.confirmed_speech,
          extractedText: sceneStruct?.facts?.ocr?.text || undefined,
          ocrEngine: sceneStruct?.facts?.ocr?.engine,
          observedFacts: observedFacts.length > 0 ? observedFacts : undefined,
          activityInference: sceneStruct?.activity_inference,
          temporalChanges: sceneStruct?.temporal_changes,
          spatialRelations: sceneStruct?.spatial_relationships,
          warnings: sceneStruct?.temporal_changes?.uncertain_due_to_camera_motion
            ? ["Camera motion detected — positional changes are uncertain."]
            : sceneStruct?.facts?.quality_warnings,
        });
        return {};
      }

      if (tool === "answer_object_intelligence") {
        const needsLiveFrame = Boolean(parameters?.needs_live_frame);
        const video = videoRef.current;
        if (needsLiveFrame && video && video.readyState >= 2) {
          const question =
            typeof parameters?.question === "string" && parameters.question
              ? parameters.question
              : originalText;
          const answer = await runVisualIdentification(question, false);
          return { handledSpeech: answer };
        }
        const qStatus = typeof parameters?.status === "string" ? parameters.status : "ok";
        setVisualInsight({
          kind: "object",
          status: qStatus === "empty" ? "empty" : "ok",
          title: "Object Intelligence",
          summary: act.confirmed_speech,
          intelligenceItems: Array.isArray(parameters?.intelligence_items)
            ? (parameters.intelligence_items as ObjectIntelligenceItem[])
            : undefined,
          objectInventory: parameters?.inventory as ObjectInventorySummary | undefined,
        });
        return {};
      }

      return {};
    },
    [
      activeFilterRef,
      applyPositionDelta,
      body3DManagerRef,
      clearFrameCache,
      clearOverlays,
      clearVisualInsight,
      onMemoryCleared,
      onMemorySnapshot,
      onOpenCamera,
      onCloseCamera,
      onRunUltralyticsTask,
      onSetBackgroundEffect,
      onDetectFaces,
      onSetMotionSense,
      onSetAirDrawing,
      onClearDrawing,
      onUndoDrawing,
      onNextBrushColor,
      onTakeScreenshot,
      onSetRecording,
      onSetLocationAR,
      onSetMysticMode,
      onCastMysticSpell,
      onSetMysticElement,
      onClearMysticSpells,
      onSetStudioExperience,
      onVisionError,
      runOCRScan,
      runSceneUnderstanding,
      runVisualIdentification,
      setActiveFilter,
      setCurrentMode,
      setGlassesScale,
      setGlassesStyle,
      speakAndDisplay,
      videoRef,
    ]
  );

  const handleSendCommand = useCallback(
    async (text: string): Promise<string | void> => {
      if (!text.trim()) return;
      const reqSeq = ++activeRequestSeqRef.current;
      setIsAssistantProcessing(true);

      const userMsg: ChatMessageItem = {
        id: `user-${Date.now()}`,
        sender: "user",
        text,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };
      setChatMessages((prev) => [...prev, userMsg]);

      try {
        const res = isBackendAvailable()
          ? await sendJarvisCommand(
              text,
              activeFilterRef.current,
              glassesScaleRef.current,
              currentModeRef.current,
              glassesStyleRef.current,
              reasoningModeRef.current,
              cloudConsentRef.current
            )
          : resolveLocalJarvisCommand(
              text,
              activeFilterRef.current,
              glassesScaleRef.current,
              currentModeRef.current,
              glassesStyleRef.current
            );
        if (reqSeq !== activeRequestSeqRef.current) return;

        const respCtx = res.context ?? {};
        const engine = respCtx.engine === "gemini" ? "gemini" : "local";
        setLastEngineUsed(engine);
        if (respCtx.fallback_used && typeof respCtx.cloud_notice === "string") {
          setCloudNotice(respCtx.cloud_notice);
        } else {
          setCloudNotice(null);
        }

        const rawQueue: ApplicationActionPayload[] =
          res.actions && res.actions.length > 0
            ? res.actions
            : res.action && res.action.tool
            ? [res.action]
            : [];
        const toolQueue = rawQueue
          .filter((a) => ALLOWED_JARVIS_TOOLS.has(a.tool))
          .slice(0, MAX_CLIENT_TOOL_STEPS);

        if (toolQueue.length > 0) {
          const partialErrors: string[] = [];
          for (let i = 0; i < toolQueue.length; i++) {
            if (reqSeq !== activeRequestSeqRef.current) return;
            const act = toolQueue[i];
            if (toolQueue.length > 1) {
              setExecutingStatus(`Step ${i + 1}/${toolQueue.length}: ${act.tool.replace(/_/g, " ")}...`);
            }
            let outcome: { handledSpeech?: string; unknownFilter?: boolean } = {};
            try {
              outcome = await executeSingleTool(act, text);
            } catch (stepErr) {
              const msg = stepErr instanceof Error ? stepErr.message : "Step failed";
              partialErrors.push(`${act.tool.replace(/_/g, " ")}: ${msg}`);
              continue;
            }
            if (reqSeq !== activeRequestSeqRef.current) return;
            if (outcome.handledSpeech !== undefined && toolQueue.length === 1) {
              if (outcome.handledSpeech === "") {
                setIsAssistantProcessing(false);
                setExecutingStatus(null);
                return;
              }
              return outcome.handledSpeech;
            }
            if (outcome.unknownFilter) {
              speakAndDisplay("I couldn't find that filter in your collection.", null);
              return;
            }
          }
          const finalSpeech =
            partialErrors.length > 0
              ? `${res.speech} (Some steps failed: ${partialErrors.join("; ")})`
              : res.speech;
          speakAndDisplay(finalSpeech, res.action ?? toolQueue[0]);
          return finalSpeech;
        } else {
          speakAndDisplay(res.speech, null);
        }

        return res.speech;
      } catch (err) {
        if (reqSeq !== activeRequestSeqRef.current) return;
        const msg = err instanceof Error ? err.message : "";
        if (msg.includes("HTTP 404")) {
          const localRes = resolveLocalJarvisCommand(
            text,
            activeFilterRef.current,
            glassesScaleRef.current,
            currentModeRef.current,
            glassesStyleRef.current
          );
          const localQueue = (localRes.actions ?? []).filter((a) => ALLOWED_JARVIS_TOOLS.has(a.tool));
          for (const act of localQueue) {
            await executeSingleTool(act, text);
          }
          if (localQueue.length === 0 || !localQueue.some((a) => a.tool === "extract_text" || a.tool === "describe_scene" || a.tool === "identify_object")) {
            speakAndDisplay(localRes.speech, localRes.action ?? null);
          }
          return localRes.speech;
        }
        speakAndDisplay(
          "I am having trouble connecting to the neural backend. Please ensure FastAPI is running on port 8000.",
          null
        );
      } finally {
        if (reqSeq === activeRequestSeqRef.current) {
          setIsAssistantProcessing(false);
          setExecutingStatus(null);
        }
      }
    },
    [
      activeFilterRef,
      executeSingleTool,
      glassesScaleRef,
      glassesStyleRef,
      speakAndDisplay,
    ]
  );

  return {
    voiceResponses,
    setVoiceResponses,
    reasoningMode,
    setReasoningMode,
    cloudConsent,
    setCloudConsent,
    lastEngineUsed,
    cloudNotice,
    chatMessages,
    isAssistantProcessing,
    executingStatus,
    visualInsight,
    clearVisualInsight,
    clearFrameCache,
    cancelCurrentRequest,
    handleIdentifyObject,
    handleReadText,
    handleAnalyzeScene,
    handleSendCommand,
  };
}
