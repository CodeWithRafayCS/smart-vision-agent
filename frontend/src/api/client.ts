/**
 * TypeScript API Client for Smart Vision AI Backend.
 * Handles health status, Jarvis commands, YOLO object detection, and visual understanding queries.
 */

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  object_model_ready: boolean;
  allow_cloud_vision: boolean;
}

export interface ApplicationActionPayload {
  tool: string;
  parameters: Record<string, any>;
  confirmed_speech: string;
}

export interface JarvisCommandResponse {
  status: string;
  speech: string;
  action: ApplicationActionPayload | null;
  action_executed: boolean;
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
}

export interface ObjectDetectionResponse {
  status: string;
  detections: DetectedObjectItem[];
  count: number;
  latency_ms: number;
}

export interface VisualDescribeResponse {
  status: string;
  mode?: string;
  answer: string;
  primary_object?: string;
  confidence?: number;
  detections?: DetectedObjectItem[];
  latency_ms?: number;
}

const API_BASE_URL = "http://localhost:8000";

export async function fetchBackendHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
  });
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
  currentStyle: string = "classic_black"
): Promise<JarvisCommandResponse> {
  const response = await fetch(`${API_BASE_URL}/agent/command`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      current_filter: currentFilter,
      current_scale: currentScale,
      current_mode: currentMode,
      current_style: currentStyle,
    }),
  });
  if (!response.ok) {
    throw new Error(`Jarvis command failed: HTTP ${response.status}`);
  }
  return (await response.json()) as JarvisCommandResponse;
}

export async function detectObjectsInFrame(
  imageBase64: string,
  confidenceThreshold: number = 0.35
): Promise<ObjectDetectionResponse> {
  const response = await fetch(`${API_BASE_URL}/detect/objects`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image: imageBase64,
      confidence_threshold: confidenceThreshold,
    }),
  });
  if (!response.ok) {
    throw new Error(`Object detection failed: HTTP ${response.status}`);
  }
  return (await response.json()) as ObjectDetectionResponse;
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
  const response = await fetch(`${API_BASE_URL}/agent/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, rate }),
  });
  if (!response.ok) {
    throw new Error(`TTS failed: HTTP ${response.status}`);
  }
  return (await response.json()) as TTSResponse;
}

export async function describeVisualFrame(
  imageBase64: string,
  prompt?: string
): Promise<VisualDescribeResponse> {
  const response = await fetch(`${API_BASE_URL}/vision/describe`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image: imageBase64,
      prompt: prompt || undefined,
    }),
  });
  if (!response.ok) {
    throw new Error(`Visual description failed: HTTP ${response.status}`);
  }
  return (await response.json()) as VisualDescribeResponse;
}
