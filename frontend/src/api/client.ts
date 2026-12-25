/**
 * TypeScript API Client for Smart Vision AI Backend.
 * Handles health status, Jarvis commands, YOLO object detection, and visual understanding queries.
 */

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  object_model_ready: boolean;
  object_model_status?: string;
  object_model_name?: string;
  object_model_error?: string | null;
  ultralytics_version?: string | null;
  mediapipe_version?: string | null;
  ocr_ready?: boolean;
  ocr_status?: string;
  ocr_engine?: string | null;
  ocr_warmed_up?: boolean;
  ocr_warmup_latency_ms?: number | null;
  ocr_confidence_supported?: boolean;
  ocr_init_error?: string | null;
  ocr_continuous_interval_ms?: number;
  allow_cloud_vision: boolean;
  gemini_enabled?: boolean;
  gemini_configured?: boolean;
  gemini_available?: boolean;
  gemini_model?: string;
  active_sessions?: number;
}

export type ReasoningMode = "local" | "auto" | "gemini";

export interface ApplicationActionPayload {
  tool: string;
  parameters: Record<string, any>;
  confirmed_speech: string;
}

export interface JarvisCommandResponse {
  status: string;
  session_id?: string;
  speech: string;
  action: ApplicationActionPayload | null;
  actions?: ApplicationActionPayload[] | null;
  action_executed: boolean;
  context?: Record<string, any>;
  latency_ms: number;
}

export interface DetectedObjectBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  pixel_x1: number;
  pixel_y1: number;
  pixel_x2: number;
  pixel_y2: number;
}

export interface DetectedObjectItem {
  label: string;
  confidence: number;
  box: DetectedObjectBox;
  track_id?: number;
  movement_direction?: string;
  track_state?: "active" | "occluded" | string;
}

export interface SceneEventItem {
  event: "appeared" | "reappeared" | "moved" | "disappeared" | "camera_unstable" | string;
  label: string;
  track_id: number | null;
  region?: string;
  direction?: string;
  certainty?: "observed" | "uncertain" | string;
  timestamp: number;
  description: string;
}

export interface TrackedObjectSummary {
  track_id: number;
  label: string;
  confidence: number;
  box: DetectedObjectBox;
  region: string;
  movement_direction: string;
  state: "active" | "occluded" | string;
  missed_frames: number;
  first_seen_at: number;
  last_seen_at: number;
}

export interface VisualMemorySnapshotResponse {
  status?: string;
  session_id: string;
  active_tracks: TrackedObjectSummary[];
  occluded_tracks: TrackedObjectSummary[];
  recent_objects: TrackedObjectSummary[];
  events: SceneEventItem[];
  camera_motion_detected: boolean;
}

export interface ObjectIntelligenceItem {
  label: string;
  display_name: string;
  category: string;
  knowledge_known: boolean;
  known_facts: {
    description: string;
    purpose: string;
    characteristics: string[];
  };
  visual_observation: {
    confidence: number | null;
    certainty: "high" | "moderate" | "uncertain" | string;
    region?: string | null;
    color?: string | null;
    track_id?: number | null;
  };
}

export interface ObjectClassCountSummary {
  label: string;
  display_name: string;
  count: number;
  regions: string[];
  track_ids: number[];
  max_confidence: number;
  knowledge_known: boolean;
  purpose: string;
  characteristics: string[];
}

export interface ObjectInventorySummary {
  total_count: number;
  by_class: ObjectClassCountSummary[];
  near_pairs: string[];
}

export interface ObjectDetectionResponse {
  status: string;
  detections: DetectedObjectItem[];
  count: number;
  latency_ms: number;
  session_id?: string;
  tracks?: TrackedObjectSummary[];
  occluded_count?: number;
  events?: SceneEventItem[];
  camera_motion_detected?: boolean;
  inventory?: ObjectInventorySummary;
}

export interface OCRWordBlock {
  text: string;
  confidence: number | null;
  box: DetectedObjectBox;
}

export interface DocumentIntelligenceResult {
  status: string;
  raw_text: string;
  normalized_text: string;
  lines: Array<{ text: string; box: DetectedObjectBox | null; height: number; word_count: number }>;
  paragraphs: Array<{ text: string; lines: string[]; box: DetectedObjectBox | null }>;
  classification: {
    type: "general_document" | "form" | "receipt" | "notice_sign" | "unknown" | string;
    display_name: string;
    confidence: "high" | "moderate" | "low" | "insufficient" | string;
    indicators: string[];
  };
  key_info: {
    headings: string[];
    dates: string[];
    amounts: string[];
    total_amount: string | null;
    emails: string[];
    phones: string[];
    key_values: Array<{ label: string; value: string }>;
  };
  summary: string;
  facts_note?: string;
  unreadable_notes: string[];
  interpretation_is_inferred: boolean;
}

export interface OCRResponse {
  status: "ok" | "empty" | "unavailable" | "unsupported_language" | "timeout" | "error";
  available: boolean;
  engine: string | null;
  language: string;
  text: string;
  lines: string[];
  blocks: OCRWordBlock[];
  document?: DocumentIntelligenceResult;
  confidence_supported?: boolean;
  average_confidence?: number | null;
  quality_warnings?: string[];
  cached?: boolean;
  latency_ms?: number;
  error?: string;
}

export interface SceneActivityInference {
  label: string;
  hypothesis: string;
  evidence_classes: string[];
  certainty: "inferred_moderate" | "inferred_low" | "insufficient" | string;
  is_inferred: boolean;
}

export interface SceneTemporalChanges {
  has_previous: boolean;
  changed: boolean;
  newly_detected: Array<{ label: string; display_name: string; region: string; confidence: number }>;
  missing: Array<{ label: string; display_name: string; last_region: string }>;
  repositioned: Array<{
    label: string;
    display_name: string;
    from_region: string;
    to_region: string;
    displacement: number;
  }>;
  unchanged_count: number;
  uncertain_due_to_camera_motion: boolean;
  uncertain_count: number;
  summary: string;
}

export interface SceneStructure {
  facts: {
    detected_objects: Array<{
      label: string;
      display_name: string;
      confidence: number;
      color: string | null;
      region: string;
      box: DetectedObjectBox;
    }>;
    object_count: number;
    lighting: string;
    mean_luma: number;
    quality_warnings?: string[];
    ocr?: {
      status: string;
      available: boolean;
      engine: string | null;
      text: string;
      line_count: number;
      block_count: number;
      confidence_supported?: boolean;
    } | null;
  };
  inventory?: ObjectInventorySummary;
  activity_inference?: SceneActivityInference;
  temporal_changes?: SceneTemporalChanges;
  spatial_relationships: string[];
  interpretations?: {
    activity?: SceneActivityInference;
    note?: string;
  };
  inferred_summary: string;
  summary: string;
  grounding_note?: string;
}

export interface VisualDescribeResponse {
  status: string;
  mode?: string;
  answer: string;
  summary?: string;
  primary_object?: string;
  confidence?: number;
  detections?: DetectedObjectItem[];
  inventory?: ObjectInventorySummary;
  intelligence_items?: ObjectIntelligenceItem[];
  ocr?: OCRResponse;
  scene?: SceneStructure;
  cached?: boolean;
  latency_ms?: number;
}

const DEFAULT_TIMEOUT_MS = 15_000;
const VISION_TIMEOUT_MS = 25_000;
const HEALTH_TIMEOUT_MS = 8_000;

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<Response> {
  const controller = new AbortController();
  let timedOut = false;
  const externalSignal = init.signal;

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timerId = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, Math.max(500, timeoutMs));

  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (timedOut) {
      throw new ApiHttpError(`Request timed out after ${Math.round(timeoutMs / 1000)}s`, 408, "timeout");
    }
    throw err;
  } finally {
    clearTimeout(timerId);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export async function extractTextFromFrame(
  imageBase64: string,
  language: string = "en-US",
  signal?: AbortSignal
): Promise<OCRResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/vision/ocr`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        image: imageBase64,
        language,
        session_id: getOrCreateSessionId(),
      }),
    },
    VISION_TIMEOUT_MS
  );
  if (!response.ok) {
    throw await parseErrorResponse(response, "OCR extraction failed");
  }
  return (await response.json()) as OCRResponse;
}

export async function analyzeSceneFrame(
  imageBase64: string,
  prompt?: string,
  includeOcr: boolean = true,
  language: string = "en-US"
): Promise<VisualDescribeResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/vision/scene`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: imageBase64,
        prompt: prompt || undefined,
        include_ocr: includeOcr,
        language,
        session_id: getOrCreateSessionId(),
      }),
    },
    VISION_TIMEOUT_MS
  );
  if (!response.ok) {
    throw await parseErrorResponse(response, "Scene analysis failed");
  }
  return (await response.json()) as VisualDescribeResponse;
}

export function resolveApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL?.trim();
  if (configured) {
    return configured.replace(/\/+$/, "");
  }
  if (import.meta.env.DEV) {
    return "http://localhost:8000";
  }
  // In production builds, avoid silently depending on localhost; default to same-origin when proxied.
  if (typeof window !== "undefined" && window.location?.origin) {
    console.warn(
      "[ApiClient] VITE_API_BASE_URL is not configured for production build; defaulting to current origin."
    );
    return window.location.origin;
  }
  return "";
}

const API_BASE_URL = resolveApiBaseUrl();
const SESSION_STORAGE_KEY = "smart_vision_session_id";
let fallbackSessionId: string | null = null;
let backendAvailable = true;

/**
 * Tracks whether a FastAPI backend is reachable for this runtime session.
 * Defaults to `true` (preserving unit-test & remote-API behavior); `App.tsx` sets
 * `false` when `/health` is unavailable (e.g. standalone Vercel deployment) so all
 * vision, OCR, tracking, TTS, and JARVIS commands switch to browser-native engines.
 */
export function setBackendAvailable(available: boolean): void {
  backendAvailable = available;
}

export function isBackendAvailable(): boolean {
  return backendAvailable;
}

export function getOrCreateSessionId(): string {
  const createId = (): string =>
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `sv-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;

  try {
    const existing = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && existing.trim()) {
      return existing;
    }
    const created = createId();
    window.sessionStorage.setItem(SESSION_STORAGE_KEY, created);
    return created;
  } catch {
    if (!fallbackSessionId) {
      fallbackSessionId = createId();
    }
    return fallbackSessionId;
  }
}

export async function fetchBackendHealth(): Promise<HealthResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/health`,
    {
      method: "GET",
    },
    HEALTH_TIMEOUT_MS
  );
  if (!response.ok) {
    throw new Error(`Backend returned HTTP ${response.status}`);
  }
  return (await response.json()) as HealthResponse;
}

export async function sendJarvisCommand(
  text: string,
  currentFilter: string = "none",
  currentScale: number = 1.0,
  currentMode: string = "filters",
  currentStyle: string = "classic_black",
  reasoningMode: ReasoningMode = "auto",
  cloudConsent: boolean = false
): Promise<JarvisCommandResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/agent/command`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        session_id: getOrCreateSessionId(),
        current_filter: currentFilter,
        current_scale: currentScale,
        current_mode: currentMode,
        current_style: currentStyle,
        reasoning_mode: reasoningMode,
        cloud_consent: cloudConsent,
      }),
    },
    DEFAULT_TIMEOUT_MS
  );
  if (!response.ok) {
    throw new Error(`Jarvis command failed: HTTP ${response.status}`);
  }
  return (await response.json()) as JarvisCommandResponse;
}

export class ApiHttpError extends Error {
  public readonly status: number;
  public readonly code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
    this.code = code;
  }
}

async function parseErrorResponse(response: Response, prefix: string): Promise<ApiHttpError> {
  let code: string | undefined;
  let detailMsg = `HTTP ${response.status}`;
  try {
    const payload = await response.json();
    const detail = payload?.detail;
    if (detail && typeof detail === "object") {
      if (typeof detail.error === "string") code = detail.error;
      if (typeof detail.message === "string") detailMsg = detail.message;
    } else if (typeof detail === "string") {
      detailMsg = detail;
    }
  } catch {
    // Non-JSON error body; keep status code summary
  }
  return new ApiHttpError(`${prefix}: ${detailMsg}`, response.status, code);
}

export async function detectObjectsInFrame(
  imageBase64: string,
  confidenceThreshold: number = 0.35,
  track: boolean = true,
  signal?: AbortSignal
): Promise<ObjectDetectionResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/detect/objects`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        image: imageBase64,
        confidence_threshold: confidenceThreshold,
        session_id: getOrCreateSessionId(),
        track,
      }),
    },
    DEFAULT_TIMEOUT_MS
  );
  if (!response.ok) {
    throw await parseErrorResponse(response, "Object detection failed");
  }
  return (await response.json()) as ObjectDetectionResponse;
}

export async function fetchVisualMemory(): Promise<VisualMemorySnapshotResponse> {
  const sid = encodeURIComponent(getOrCreateSessionId());
  const response = await fetch(`${API_BASE_URL}/vision/memory?session_id=${sid}`);
  if (!response.ok) {
    throw await parseErrorResponse(response, "Visual memory fetch failed");
  }
  return (await response.json()) as VisualMemorySnapshotResponse;
}

export async function clearVisualMemoryRequest(): Promise<{
  status: string;
  session_id: string;
  cleared: boolean;
}> {
  const response = await fetch(`${API_BASE_URL}/vision/memory/clear`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: getOrCreateSessionId() }),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response, "Visual memory clear failed");
  }
  return (await response.json()) as { status: string; session_id: string; cleared: boolean };
}

export interface TTSResponse {
  status: string;
  audio_base64: string;
  mime_type: string;
  latency_ms: number;
}

export async function synthesizeJarvisVoice(
  text: string,
  rate: number = 1.0
): Promise<TTSResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/agent/tts`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, rate }),
    },
    DEFAULT_TIMEOUT_MS
  );
  if (!response.ok) {
    throw new Error(`TTS failed: HTTP ${response.status}`);
  }
  return (await response.json()) as TTSResponse;
}

export async function describeVisualFrame(
  imageBase64: string,
  prompt?: string
): Promise<VisualDescribeResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/vision/describe`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: imageBase64,
        prompt: prompt || undefined,
      }),
    },
    VISION_TIMEOUT_MS
  );
  if (!response.ok) {
    throw await parseErrorResponse(response, "Visual description failed");
  }
  return (await response.json()) as VisualDescribeResponse;
}

// --- Structured Ultralytics Multi-Task API (YOLO26: detect / segment / pose / classify) ---
export interface UltralyticsTaskStatus {
  filename: string;
  folder: string;
  weight_present: boolean;
  size_mb: number | null;
  loaded: boolean;
  status: string;
  active_model?: string;
  error?: string | null;
}

export interface UltralyticsStatusResponse {
  status: string;
  ultralytics_version: string | null;
  base_dir: string;
  default_files: Record<string, string>;
  trackers_available: string[];
  tasks: Record<string, UltralyticsTaskStatus>;
}

export interface UltralyticsSegmentInstance {
  label: string;
  confidence: number;
  box: DetectedObjectBox;
  polygon: Array<[number, number]>;
}

export interface UltralyticsSegmentResponse {
  status: string;
  task: "segment";
  model: string;
  instances: UltralyticsSegmentInstance[];
  count: number;
  latency_ms: number;
}

export interface UltralyticsPoseKeypoint {
  name: string;
  x: number;
  y: number;
  confidence: number | null;
}

export interface UltralyticsPosePerson {
  confidence: number;
  box: { x1: number; y1: number; x2: number; y2: number };
  keypoints: UltralyticsPoseKeypoint[];
}

export interface UltralyticsPoseResponse {
  status: string;
  task: "pose";
  model: string;
  poses: UltralyticsPosePerson[];
  count: number;
  latency_ms: number;
}

export interface UltralyticsClassifyResponse {
  status: string;
  task: "classify";
  model: string;
  predictions: Array<{ class_id: number; label: string; confidence: number }>;
  top_label: string | null;
  latency_ms: number;
}

export async function fetchUltralyticsStatus(): Promise<UltralyticsStatusResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/ultralytics/status`);
  if (!response.ok) {
    throw await parseErrorResponse(response, "Ultralytics status failed");
  }
  return (await response.json()) as UltralyticsStatusResponse;
}

export async function segmentFrame(
  imageBase64: string,
  confidenceThreshold: number = 0.35
): Promise<UltralyticsSegmentResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/ultralytics/segment`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: imageBase64, confidence_threshold: confidenceThreshold }),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response, "Segmentation failed");
  }
  return (await response.json()) as UltralyticsSegmentResponse;
}

export async function estimatePoseFrame(
  imageBase64: string,
  confidenceThreshold: number = 0.35
): Promise<UltralyticsPoseResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/ultralytics/pose`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: imageBase64, confidence_threshold: confidenceThreshold }),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response, "Pose estimation failed");
  }
  return (await response.json()) as UltralyticsPoseResponse;
}

export async function classifyFrame(
  imageBase64: string,
  topK: number = 5
): Promise<UltralyticsClassifyResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/ultralytics/classify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: imageBase64, top_k: topK }),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response, "Image classification failed");
  }
  return (await response.json()) as UltralyticsClassifyResponse;
}

// --- Structured MediaPipe Tasks API ---
export interface MediaPipeModelInfo {
  path: string;
  available: boolean;
  size_kb: number | null;
  loaded_backend: boolean;
  error?: string | null;
}

export interface MediaPipeStatusResponse {
  status: string;
  mediapipe_version: string | null;
  models: Record<string, MediaPipeModelInfo>;
}

export interface MediaPipeFaceDetection {
  confidence: number;
  box: { x1: number; y1: number; x2: number; y2: number };
  keypoints: Array<{ x: number; y: number }>;
}

export interface MediaPipeFaceDetectResponse {
  status: string;
  model: string;
  faces: MediaPipeFaceDetection[];
  count: number;
  latency_ms: number;
}

export async function fetchMediaPipeStatus(): Promise<MediaPipeStatusResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/mediapipe/status`);
  if (!response.ok) {
    throw await parseErrorResponse(response, "MediaPipe status failed");
  }
  return (await response.json()) as MediaPipeStatusResponse;
}

export async function detectFacesMediaPipe(
  imageBase64: string,
  minConfidence: number = 0.5
): Promise<MediaPipeFaceDetectResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/mediapipe/face-detect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: imageBase64, min_confidence: minConfidence }),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response, "MediaPipe face detection failed");
  }
  return (await response.json()) as MediaPipeFaceDetectResponse;
}

// --- AR.js (v3.4.8) Marker, NFT & Location-Based AR API ---
export interface ARjsAssetInfo {
  path: string;
  web_path: string;
  available: boolean;
  size_kb: number | null;
}

export interface ARjsStatusResponse {
  status: string;
  repo: string;
  version: string;
  license: string;
  capabilities: {
    marker_tracking: boolean;
    nft_image_tracking: boolean;
    location_based_ar: boolean;
  };
  assets: Record<string, ARjsAssetInfo>;
}

export async function fetchARjsStatus(): Promise<ARjsStatusResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/arjs/status`);
  if (!response.ok) {
    throw await parseErrorResponse(response, "AR.js status failed");
  }
  return (await response.json()) as ARjsStatusResponse;
}
