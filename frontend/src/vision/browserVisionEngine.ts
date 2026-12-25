/**
 * 100% Client-Side Browser Vision & Intelligence Engine.
 * Runs object detection, temporal tracking, spatial inventory, OCR (via Tesseract.js),
 * document intelligence, scene understanding, segmentation, pose estimation,
 * image classification, and BlazeFace directly in the browser without requiring a FastAPI server.
 */

import type {
  ARjsStatusResponse,
  DetectedObjectItem,
  DocumentIntelligenceResult,
  HealthResponse,
  MediaPipeFaceDetectResponse,
  MediaPipeStatusResponse,
  ObjectDetectionResponse,
  ObjectIntelligenceItem,
  ObjectInventorySummary,
  OCRResponse,
  OCRWordBlock,
  SceneActivityInference,
  SceneEventItem,
  SceneStructure,
  SceneTemporalChanges,
  TrackedObjectSummary,
  UltralyticsClassifyResponse,
  UltralyticsPoseResponse,
  UltralyticsSegmentResponse,
  UltralyticsStatusResponse,
  VisualDescribeResponse,
  VisualMemorySnapshotResponse,
} from "../api/client";
import { visionManager } from "./mediaPipeLoader";

interface ObjectKnowledgeEntry {
  category: string;
  description: string;
  purpose: string;
  characteristics: string[];
}

const OBJECT_KNOWLEDGE_BASE: Record<string, ObjectKnowledgeEntry> = {
  person: {
    category: "person",
    description: "A human figure detected within the camera view.",
    purpose: "Interactive subject for pose, AR tracking, or gesture control.",
    characteristics: ["human silhouette", "tracks movement across frames"],
  },
  bottle: {
    category: "drinkware",
    description: "A portable container typically used for water or beverages.",
    purpose: "Holds liquids for hydration or storage.",
    characteristics: ["cylindrical body", "narrow neck or cap"],
  },
  cup: {
    category: "drinkware",
    description: "An open-top beverage container such as a mug or tumbler.",
    purpose: "Used for drinking water, coffee, tea, or other beverages.",
    characteristics: ["open rim", "often includes a handle"],
  },
  "cell phone": {
    category: "electronics",
    description: "A handheld smartphone or mobile device.",
    purpose: "Communication, browsing, photography, and mobile apps.",
    characteristics: ["rectangular screen", "pocket-sized"],
  },
  laptop: {
    category: "electronics",
    description: "A portable clamshell personal computer.",
    purpose: "Computing, coding, writing, and multimedia work.",
    characteristics: ["hinged display", "integrated keyboard"],
  },
  book: {
    category: "stationery",
    description: "A bound printed document, notebook, or textbook.",
    purpose: "Reading, studying, reference, or note-taking.",
    characteristics: ["rectangular pages", "printed cover or spine"],
  },
  chair: {
    category: "furniture",
    description: "A single-person seat with a backrest.",
    purpose: "Provides seated support at a desk or table.",
    characteristics: ["seat surface", "backrest support"],
  },
  keyboard: {
    category: "electronics",
    description: "An input device with keys for typing.",
    purpose: "Text entry and shortcut control for a computer.",
    characteristics: ["key grid layout", "desktop peripheral"],
  },
  mouse: {
    category: "electronics",
    description: "A handheld pointing device.",
    purpose: "Controls cursor movement and clicking on screen.",
    characteristics: ["compact ergonomic shell", "scroll wheel & buttons"],
  },
  backpack: {
    category: "bag",
    description: "A shoulder-worn carry pack.",
    purpose: "Carrying books, laptops, and personal gear.",
    characteristics: ["fabric body", "shoulder straps"],
  },
  clock: {
    category: "accessory",
    description: "A timepiece or digital time display.",
    purpose: "Shows the current time.",
    characteristics: ["dial or numeric readout"],
  },
};

function getObjectKnowledge(label: string): ObjectKnowledgeEntry & { known: boolean } {
  const key = label.trim().toLowerCase();
  const entry = OBJECT_KNOWLEDGE_BASE[key];
  if (entry) return { ...entry, known: true };
  return {
    category: "detected_object",
    description: `Visual match classified as "${label}".`,
    purpose: `Recognized locally in the camera frame as a ${label}.`,
    characteristics: ["detected via on-device EfficientDet-Lite0"],
    known: false,
  };
}

function boxRegion(box: { x1: number; y1: number; x2: number; y2: number }): string {
  const cx = (box.x1 + box.x2) * 0.5;
  const cy = (box.y1 + box.y2) * 0.5;
  const horiz = cx < 0.36 ? "left" : cx > 0.64 ? "right" : "center";
  const vert = cy < 0.36 ? "upper" : cy > 0.64 ? "lower" : "middle";
  return `${vert}-${horiz}`;
}

function boxIoU(
  a: { x1: number; y1: number; x2: number; y2: number },
  b: { x1: number; y1: number; x2: number; y2: number }
): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1));
  return inter / (areaA + areaB - inter);
}

// Persistent session-scoped browser visual memory
const memoryState = {
  nextTrackId: 1,
  tracks: new Map<number, TrackedObjectSummary>(),
  events: [] as SceneEventItem[],
  lastOcrResult: null as OCRResponse | null,
  lastOcrSig: "",
  lastFrameImageSig: "",
};

let decodeCanvas: HTMLCanvasElement | null = null;
let decodeCtx: CanvasRenderingContext2D | null = null;

async function base64ToCanvas(imageBase64: string): Promise<HTMLCanvasElement> {
  const clean = imageBase64.includes(",") ? imageBase64.split(",")[1] : imageBase64;
  const dataUrl = `data:image/jpeg;base64,${clean}`;
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Could not decode frame image in browser."));
    el.src = dataUrl;
  });

  if (!decodeCanvas) {
    decodeCanvas = document.createElement("canvas");
    decodeCtx = decodeCanvas.getContext("2d", { willReadFrequently: true });
  }
  const w = img.naturalWidth || 640;
  const h = img.naturalHeight || 360;
  if (decodeCanvas.width !== w) decodeCanvas.width = w;
  if (decodeCanvas.height !== h) decodeCanvas.height = h;
  decodeCtx!.drawImage(img, 0, 0, w, h);
  return decodeCanvas;
}

function estimateLighting(canvas: HTMLCanvasElement): { lighting: string; meanLuma: number } {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return { lighting: "normal", meanLuma: 128 };
  const sampleW = Math.min(64, canvas.width);
  const sampleH = Math.min(64, canvas.height);
  const data = ctx.getImageData(0, 0, sampleW, sampleH).data;
  let sum = 0;
  const count = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  const mean = Math.round(sum / Math.max(1, count));
  const lighting = mean < 65 ? "dim" : mean > 190 ? "bright" : "normal";
  return { lighting, meanLuma: mean };
}

function buildInventory(dets: DetectedObjectItem[]): ObjectInventorySummary {
  const groups = new Map<string, DetectedObjectItem[]>();
  for (const d of dets) {
    const key = d.label.toLowerCase();
    const list = groups.get(key) ?? [];
    list.push(d);
    groups.set(key, list);
  }
  const by_class = Array.from(groups.entries()).map(([key, list]) => {
    const knowledge = getObjectKnowledge(key);
    const regions = Array.from(new Set(list.map((i) => boxRegion(i.box))));
    const track_ids = list
      .map((i) => i.track_id)
      .filter((id): id is number => typeof id === "number");
    const max_confidence = Math.max(...list.map((i) => i.confidence));
    const display_name = key.charAt(0).toUpperCase() + key.slice(1);
    return {
      label: key,
      display_name,
      count: list.length,
      regions,
      track_ids,
      max_confidence,
      knowledge_known: knowledge.known,
      purpose: knowledge.purpose,
      characteristics: knowledge.characteristics,
    };
  });

  const near_pairs: string[] = [];
  for (let i = 0; i < dets.length; i++) {
    for (let j = i + 1; j < dets.length; j++) {
      const a = dets[i];
      const b = dets[j];
      const ax = (a.box.x1 + a.box.x2) * 0.5;
      const ay = (a.box.y1 + a.box.y2) * 0.5;
      const bx = (b.box.x1 + b.box.x2) * 0.5;
      const by = (b.box.y1 + b.box.y2) * 0.5;
      if (Math.hypot(ax - bx, ay - by) < 0.28) {
        near_pairs.push(`${a.label} & ${b.label}`);
      }
    }
  }

  return {
    total_count: dets.length,
    by_class,
    near_pairs: near_pairs.slice(0, 6),
  };
}

function updateTemporalTracks(
  dets: DetectedObjectItem[],
  enableTracking: boolean
): {
  trackedDets: DetectedObjectItem[];
  activeTracks: TrackedObjectSummary[];
  newEvents: SceneEventItem[];
  occludedCount: number;
} {
  if (!enableTracking) {
    return {
      trackedDets: dets,
      activeTracks: Array.from(memoryState.tracks.values()),
      newEvents: [],
      occludedCount: 0,
    };
  }

  const now = Date.now() / 1000;
  const matchedTrackIds = new Set<number>();
  const newEvents: SceneEventItem[] = [];
  const trackedDets: DetectedObjectItem[] = [];

  for (const det of dets) {
    let bestId: number | null = null;
    let bestScore = 0;
    for (const [tid, track] of memoryState.tracks.entries()) {
      if (matchedTrackIds.has(tid)) continue;
      if (track.label.toLowerCase() !== det.label.toLowerCase()) continue;
      const iou = boxIoU(det.box, track.box);
      const acx = (det.box.x1 + det.box.x2) * 0.5;
      const acy = (det.box.y1 + det.box.y2) * 0.5;
      const bcx = (track.box.x1 + track.box.x2) * 0.5;
      const bcy = (track.box.y1 + track.box.y2) * 0.5;
      const dist = Math.hypot(acx - bcx, acy - bcy);
      const score = iou > 0.15 ? iou + 0.5 : dist < 0.22 ? 0.35 - dist : 0;
      if (score > bestScore) {
        bestScore = score;
        bestId = tid;
      }
    }

    const region = boxRegion(det.box);
    if (bestId !== null) {
      matchedTrackIds.add(bestId);
      const prev = memoryState.tracks.get(bestId)!;
      const dx = (det.box.x1 + det.box.x2) * 0.5 - (prev.box.x1 + prev.box.x2) * 0.5;
      const dy = (det.box.y1 + det.box.y2) * 0.5 - (prev.box.y1 + prev.box.y2) * 0.5;
      let direction = "stationary";
      if (Math.hypot(dx, dy) > 0.045) {
        direction =
          Math.abs(dx) >= Math.abs(dy)
            ? dx > 0
              ? "moving right"
              : "moving left"
            : dy > 0
            ? "moving down"
            : "moving up";
        newEvents.push({
          event: "moved",
          label: det.label,
          track_id: bestId,
          region,
          direction,
          certainty: "observed",
          timestamp: now,
          description: `${det.label} (#${bestId}) moved ${direction.replace("moving ", "")} toward ${region}.`,
        });
      } else if (prev.state === "occluded") {
        newEvents.push({
          event: "reappeared",
          label: det.label,
          track_id: bestId,
          region,
          certainty: "observed",
          timestamp: now,
          description: `${det.label} (#${bestId}) reappeared in ${region}.`,
        });
      }

      memoryState.tracks.set(bestId, {
        ...prev,
        confidence: det.confidence,
        box: det.box,
        region,
        movement_direction: direction,
        state: "active",
        missed_frames: 0,
        last_seen_at: now,
      });

      trackedDets.push({
        ...det,
        track_id: bestId,
        movement_direction: direction,
        track_state: "active",
      });
    } else {
      const tid = memoryState.nextTrackId++;
      matchedTrackIds.add(tid);
      memoryState.tracks.set(tid, {
        track_id: tid,
        label: det.label,
        confidence: det.confidence,
        box: det.box,
        region,
        movement_direction: "stationary",
        state: "active",
        missed_frames: 0,
        first_seen_at: now,
        last_seen_at: now,
      });
      newEvents.push({
        event: "appeared",
        label: det.label,
        track_id: tid,
        region,
        certainty: "observed",
        timestamp: now,
        description: `${det.label} (#${tid}) appeared in ${region}.`,
      });
      trackedDets.push({
        ...det,
        track_id: tid,
        movement_direction: "stationary",
        track_state: "active",
      });
    }
  }

  let occludedCount = 0;
  for (const [tid, track] of Array.from(memoryState.tracks.entries())) {
    if (matchedTrackIds.has(tid)) continue;
    const missed = track.missed_frames + 1;
    if (missed <= 3) {
      occludedCount += 1;
      memoryState.tracks.set(tid, { ...track, state: "occluded", missed_frames: missed });
    } else {
      memoryState.tracks.delete(tid);
      newEvents.push({
        event: "disappeared",
        label: track.label,
        track_id: tid,
        region: track.region,
        certainty: "observed",
        timestamp: now,
        description: `${track.label} (#${tid}) left the frame (${track.region}).`,
      });
    }
  }

  if (newEvents.length > 0) {
    memoryState.events = [...memoryState.events, ...newEvents].slice(-24);
  }

  const activeTracks = Array.from(memoryState.tracks.values()).filter((t) => t.state === "active");
  return { trackedDets, activeTracks, newEvents, occludedCount };
}

export function getBrowserStandaloneHealth(): HealthResponse {
  return {
    status: "ok",
    service: "Smart Vision AI (Browser Engine)",
    version: "2.0.0-web",
    object_model_ready: true,
    object_model_status: "ready",
    object_model_name: "efficientdet_lite0.tflite",
    object_model_error: null,
    ultralytics_version: null,
    mediapipe_version: "1.1.1",
    ocr_ready: true,
    ocr_status: "ready",
    ocr_engine: "tesseract.js (browser)",
    ocr_warmed_up: true,
    ocr_warmup_latency_ms: 0,
    ocr_confidence_supported: true,
    ocr_init_error: null,
    ocr_continuous_interval_ms: 2000,
    allow_cloud_vision: false,
    gemini_enabled: false,
    gemini_configured: false,
    gemini_available: false,
    active_sessions: 1,
  };
}

export function browserGetVisualMemorySnapshot(): VisualMemorySnapshotResponse {
  const all = Array.from(memoryState.tracks.values());
  return {
    status: "ok",
    session_id: "browser-session",
    active_tracks: all.filter((t) => t.state === "active"),
    occluded_tracks: all.filter((t) => t.state === "occluded"),
    recent_objects: all.slice(-12),
    events: memoryState.events.slice(-12),
    camera_motion_detected: false,
  };
}

export function browserClearVisualMemory(): {
  status: string;
  session_id: string;
  cleared: boolean;
} {
  memoryState.tracks.clear();
  memoryState.events = [];
  memoryState.nextTrackId = 1;
  return { status: "ok", session_id: "browser-session", cleared: true };
}

export async function browserDetectObjects(
  imageBase64: string,
  confidenceThreshold: number = 0.28,
  track: boolean = true
): Promise<ObjectDetectionResponse> {
  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const detector = await visionManager.getObjectDetector(confidenceThreshold);
  if (!detector) {
    throw new Error("Browser ObjectDetector could not initialize.");
  }

  const rawResult = detector.detect(canvas);
  const cw = Math.max(1, canvas.width);
  const ch = Math.max(1, canvas.height);

  const rawDets: DetectedObjectItem[] = [];
  for (const det of rawResult.detections ?? []) {
    const cat = det.categories?.[0];
    const bbox = det.boundingBox;
    if (!cat || !bbox) continue;
    const score = Number(cat.score ?? 0);
    if (score < confidenceThreshold) continue;
    const px1 = Math.max(0, bbox.originX);
    const py1 = Math.max(0, bbox.originY);
    const px2 = Math.min(cw, bbox.originX + bbox.width);
    const py2 = Math.min(ch, bbox.originY + bbox.height);
    rawDets.push({
      label: (cat.categoryName || "object").toLowerCase(),
      confidence: score,
      box: {
        x1: px1 / cw,
        y1: py1 / ch,
        x2: px2 / cw,
        y2: py2 / ch,
        pixel_x1: Math.round(px1),
        pixel_y1: Math.round(py1),
        pixel_x2: Math.round(px2),
        pixel_y2: Math.round(py2),
      },
    });
  }

  const { trackedDets, activeTracks, newEvents, occludedCount } = updateTemporalTracks(rawDets, track);
  const inventory = buildInventory(trackedDets);
  const latencyMs = Number((performance.now() - t0).toFixed(1));

  return {
    status: "ok",
    detections: trackedDets,
    count: trackedDets.length,
    latency_ms: latencyMs,
    session_id: "browser-session",
    tracks: activeTracks,
    occluded_count: occludedCount,
    events: newEvents,
    camera_motion_detected: false,
    inventory,
  };
}

let tesseractWorkerPromise: Promise<any> | null = null;

async function getTesseractWorker() {
  if (!tesseractWorkerPromise) {
    tesseractWorkerPromise = (async () => {
      const { createWorker } = await import("tesseract.js");
      return createWorker("eng");
    })();
  }
  return tesseractWorkerPromise;
}

function buildDocumentIntelligence(text: string): DocumentIntelligenceResult {
  const normalized = text.replace(/[ \t]+/g, " ").replace(/\n{3,}/g, "\n\n").trim();
  const lines = normalized
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  if (!normalized) {
    return {
      status: "empty",
      raw_text: "",
      normalized_text: "",
      lines: [],
      paragraphs: [],
      classification: {
        type: "unknown",
        display_name: "No Document Text",
        confidence: "insufficient",
        indicators: [],
      },
      key_info: {
        headings: [],
        dates: [],
        amounts: [],
        total_amount: null,
        emails: [],
        phones: [],
        key_values: [],
      },
      summary: "No readable text detected.",
      unreadable_notes: ["Hold text steady and well-lit inside the camera frame."],
      interpretation_is_inferred: false,
    };
  }

  const dates = Array.from(
    new Set(normalized.match(/\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b/gi) ?? [])
  );
  const amounts = Array.from(new Set(normalized.match(/[$€£¥]\s?\d+(?:[.,]\d{2})?/g) ?? []));
  const emails = Array.from(new Set(normalized.match(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g) ?? []));
  const phones = Array.from(new Set(normalized.match(/(?:\+?\d[\d\s\-().]{7,}\d)/g) ?? []));
  const key_values: Array<{ label: string; value: string }> = [];
  for (const line of lines) {
    const m = line.match(/^([A-Za-z][A-Za-z0-9\s/]{1,24}):\s*(.+)$/);
    if (m) key_values.push({ label: m[1].trim(), value: m[2].trim() });
  }

  const lower = normalized.toLowerCase();
  let docType: DocumentIntelligenceResult["classification"]["type"] = "general_document";
  let displayName = "General Printed Text";
  const indicators: string[] = [];
  if (lower.includes("total") || lower.includes("subtotal") || lower.includes("receipt") || amounts.length >= 2) {
    docType = "receipt";
    displayName = "Receipt / Invoice";
    indicators.push("currency_amounts_or_total");
  } else if (key_values.length >= 2 || lower.includes("name:") || lower.includes("date:")) {
    docType = "form";
    displayName = "Form / Structured Sheet";
    indicators.push("label_value_pairs");
  } else if (lines.length <= 4 && normalized.length <= 90) {
    docType = "notice_sign";
    displayName = "Notice / Sign";
    indicators.push("short_banner_text");
  }

  const preview = lines.slice(0, 2).join(" — ");
  return {
    status: "ok",
    raw_text: text.trim(),
    normalized_text: normalized,
    lines: lines.map((t) => ({ text: t, box: null, height: 0.05, word_count: t.split(/\s+/).length })),
    paragraphs: [{ text: normalized, lines, box: null }],
    classification: {
      type: docType,
      display_name: displayName,
      confidence: indicators.length > 0 ? "moderate" : "low",
      indicators,
    },
    key_info: {
      headings: lines.slice(0, 1),
      dates,
      amounts,
      total_amount: amounts.length > 0 ? amounts[amounts.length - 1] : null,
      emails,
      phones,
      key_values,
    },
    summary: `Read ${displayName.toLowerCase()}: "${preview}"`,
    unreadable_notes: [],
    interpretation_is_inferred: true,
  };
}

export async function browserExtractText(imageBase64: string): Promise<OCRResponse> {
  const sig = `${imageBase64.length}:${imageBase64.slice(0, 48)}:${imageBase64.slice(-48)}`;
  if (sig === memoryState.lastOcrSig && memoryState.lastOcrResult) {
    return { ...memoryState.lastOcrResult, cached: true };
  }

  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const worker = await getTesseractWorker();
  const res = await worker.recognize(canvas);
  const rawText = (res?.data?.text || "").trim();
  const words = Array.isArray(res?.data?.words) ? res.data.words : [];
  const cw = Math.max(1, canvas.width);
  const ch = Math.max(1, canvas.height);

  const blocks: OCRWordBlock[] = words
    .filter((w: any) => w?.text?.trim())
    .map((w: any) => {
      const b = w.bbox || { x0: 0, y0: 0, x1: cw * 0.2, y1: ch * 0.06 };
      return {
        text: String(w.text).trim(),
        confidence: typeof w.confidence === "number" ? Number((w.confidence / 100).toFixed(3)) : null,
        box: {
          x1: b.x0 / cw,
          y1: b.y0 / ch,
          x2: b.x1 / cw,
          y2: b.y1 / ch,
          pixel_x1: Math.round(b.x0),
          pixel_y1: Math.round(b.y0),
          pixel_x2: Math.round(b.x1),
          pixel_y2: Math.round(b.y1),
        },
      };
    });

  const confs = blocks.map((b) => b.confidence).filter((c): c is number => c !== null);
  const avgConf = confs.length > 0 ? confs.reduce((a, b) => a + b, 0) / confs.length : null;
  const lines = rawText
    .split(/\r?\n/)
    .map((l: string) => l.trim())
    .filter(Boolean);
  const docInfo = buildDocumentIntelligence(rawText);

  const output: OCRResponse = {
    status: rawText ? "ok" : "empty",
    available: true,
    engine: "tesseract.js (browser)",
    language: "en-US",
    text: rawText,
    lines,
    blocks,
    document: docInfo,
    confidence_supported: confs.length > 0,
    average_confidence: avgConf !== null ? Number(avgConf.toFixed(3)) : null,
    quality_warnings: rawText ? [] : ["No legible text found in the current view."],
    cached: false,
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };

  memoryState.lastOcrSig = sig;
  memoryState.lastOcrResult = output;
  return output;
}

export async function browserAnalyzeScene(
  imageBase64: string,
  _prompt?: string,
  includeOcr: boolean = true
): Promise<VisualDescribeResponse> {
  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const { lighting, meanLuma } = estimateLighting(canvas);
  const detRes = await browserDetectObjects(imageBase64, 0.28, true);
  const ocrRes = includeOcr ? await browserExtractText(imageBase64).catch(() => null) : null;

  const dets = detRes.detections;
  const inventory = detRes.inventory ?? buildInventory(dets);
  const spatial = dets.slice(0, 6).map((d) => `${d.label} is in the ${boxRegion(d.box)}.`);

  const labels = dets.map((d) => d.label);
  let activity: SceneActivityInference = {
    label: "general_observation",
    hypothesis: "No strong activity pattern inferred from current objects.",
    evidence_classes: Array.from(new Set(labels)),
    certainty: "insufficient",
    is_inferred: true,
  };
  if (labels.includes("laptop") || labels.includes("keyboard") || labels.includes("mouse")) {
    activity = {
      label: "computer_work",
      hypothesis: "Workspace or computer-based activity is suggested (inferred).",
      evidence_classes: labels.filter((l) => ["laptop", "keyboard", "mouse", "person"].includes(l)),
      certainty: "inferred_moderate",
      is_inferred: true,
    };
  } else if (labels.includes("book")) {
    activity = {
      label: "reading_or_study",
      hypothesis: "Reading or study activity is suggested (inferred).",
      evidence_classes: ["book"],
      certainty: "inferred_low",
      is_inferred: true,
    };
  }

  const parts: string[] = [];
  if (inventory.by_class.length > 0) {
    parts.push(
      `Detected ${inventory.by_class.map((c) => `${c.display_name} (${c.count})`).join(", ")}.`
    );
  } else {
    parts.push("No COCO objects were confidently detected in this frame.");
  }
  if (ocrRes?.text) {
    parts.push(`Visible text: "${ocrRes.text.slice(0, 90)}".`);
  }
  parts.push(`Lighting looks ${lighting}.`);
  const summary = parts.join(" ");

  const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
  const temporal: SceneTemporalChanges = {
    has_previous: memoryState.events.length > 0,
    changed: (detRes.events?.length ?? 0) > 0,
    newly_detected: (detRes.events ?? [])
      .filter((e) => e.event === "appeared")
      .map((e) => ({
        label: e.label,
        display_name: cap(e.label),
        region: e.region ?? "center",
        confidence: 0.85,
      })),
    missing: (detRes.events ?? [])
      .filter((e) => e.event === "disappeared")
      .map((e) => ({
        label: e.label,
        display_name: cap(e.label),
        last_region: e.region ?? "center",
      })),
    repositioned: (detRes.events ?? [])
      .filter((e) => e.event === "moved")
      .map((e) => ({
        label: e.label,
        display_name: cap(e.label),
        from_region: "previous",
        to_region: e.region ?? "center",
        displacement: 0.08,
      })),
    unchanged_count: dets.length,
    uncertain_due_to_camera_motion: false,
    uncertain_count: 0,
    summary:
      detRes.events && detRes.events.length > 0
        ? detRes.events.map((e) => e.description).join(" ")
        : "Scene objects remain steady.",
  };

  const scene: SceneStructure = {
    facts: {
      detected_objects: dets.map((d) => ({
        label: d.label,
        display_name: cap(d.label),
        confidence: d.confidence,
        color: null,
        region: boxRegion(d.box),
        box: d.box,
      })),
      object_count: dets.length,
      lighting,
      mean_luma: meanLuma,
      ocr: ocrRes
        ? {
            status: ocrRes.status,
            available: ocrRes.available,
            engine: ocrRes.engine,
            text: ocrRes.text,
            line_count: ocrRes.lines.length,
            block_count: ocrRes.blocks.length,
            confidence_supported: ocrRes.confidence_supported,
          }
        : undefined,
    },
    inventory,
    spatial_relationships: spatial,
    activity_inference: activity,
    temporal_changes: temporal,
    inferred_summary: summary,
    summary,
  };

  return {
    status: "ok",
    mode: "browser_inference",
    answer: summary,
    summary,
    detections: dets,
    inventory,
    ocr: ocrRes ?? undefined,
    scene,
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };
}

export async function browserDescribeVisual(
  imageBase64: string,
  prompt?: string
): Promise<VisualDescribeResponse> {
  const sceneRes = await browserAnalyzeScene(imageBase64, prompt, true);
  const dets = sceneRes.detections ?? [];
  const primary = dets[0]?.label ?? undefined;

  const intelligence_items: ObjectIntelligenceItem[] = dets.slice(0, 6).map((d) => {
    const k = getObjectKnowledge(d.label);
    return {
      label: d.label,
      display_name: d.label.charAt(0).toUpperCase() + d.label.slice(1),
      category: k.category,
      knowledge_known: k.known,
      known_facts: {
        description: k.description,
        purpose: k.purpose,
        characteristics: k.characteristics,
      },
      visual_observation: {
        confidence: d.confidence,
        certainty: d.confidence >= 0.6 ? "high" : d.confidence >= 0.38 ? "moderate" : "uncertain",
        region: boxRegion(d.box),
        track_id: d.track_id ?? null,
      },
    };
  });

  let answer = sceneRes.summary ?? sceneRes.answer;
  if (primary && intelligence_items[0]) {
    const k = intelligence_items[0];
    answer = `I see ${k.display_name} (${Math.round((k.visual_observation.confidence ?? 0) * 100)}% confidence) in the ${k.visual_observation.region}. ${k.known_facts.purpose}`;
  }

  return {
    status: "ok",
    mode: "browser_inference",
    primary_object: primary,
    detections: dets,
    inventory: sceneRes.inventory,
    intelligence_items,
    ocr: sceneRes.ocr,
    scene: sceneRes.scene,
    answer,
    latency_ms: sceneRes.latency_ms,
  };
}

export async function browserSegmentFrame(imageBase64: string): Promise<UltralyticsSegmentResponse> {
  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const segmenter = await visionManager.getImageSegmenterSnapshot();
  if (!segmenter) {
    throw new Error("Browser ImageSegmenter could not load.");
  }

  const result = segmenter.segment(canvas);
  const catMask = result.categoryMask;
  const instances: UltralyticsSegmentResponse["instances"] = [];
  if (catMask) {
    const mw = catMask.width;
    const mh = catMask.height;
    const data = catMask.getAsUint8Array();
    let minX = mw,
      minY = mh,
      maxX = -1,
      maxY = -1;
    const step = 4;
    const leftPts: Array<[number, number]> = [];
    const rightPts: Array<[number, number]> = [];

    for (let y = 0; y < mh; y += step) {
      let rowMinX = -1;
      let rowMaxX = -1;
      for (let x = 0; x < mw; x++) {
        // SelfieSegmenter category 0 = person foreground
        if (data[y * mw + x] === 0) {
          if (rowMinX === -1) rowMinX = x;
          rowMaxX = x;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
      if (rowMinX !== -1) {
        leftPts.push([rowMinX / mw, y / mh]);
        rightPts.push([rowMaxX / mw, y / mh]);
      }
    }
    catMask.close();

    if (leftPts.length >= 3 && maxX > minX && maxY > minY) {
      const polygon = [...leftPts, ...rightPts.reverse()];
      instances.push({
        label: "person",
        confidence: 0.92,
        box: {
          x1: minX / mw,
          y1: minY / mh,
          x2: maxX / mw,
          y2: maxY / mh,
          pixel_x1: Math.round((minX / mw) * canvas.width),
          pixel_y1: Math.round((minY / mh) * canvas.height),
          pixel_x2: Math.round((maxX / mw) * canvas.width),
          pixel_y2: Math.round((maxY / mh) * canvas.height),
        },
        polygon,
      });
    }
  }

  return {
    status: "ok",
    task: "segment",
    model: "selfie_segmenter_landscape.tflite",
    instances,
    count: instances.length,
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };
}

const COCO_FROM_MP_POSE: Array<[string, number]> = [
  ["nose", 0],
  ["left_eye", 2],
  ["right_eye", 5],
  ["left_ear", 7],
  ["right_ear", 8],
  ["left_shoulder", 11],
  ["right_shoulder", 12],
  ["left_elbow", 13],
  ["right_elbow", 14],
  ["left_wrist", 15],
  ["right_wrist", 16],
  ["left_hip", 23],
  ["right_hip", 24],
  ["left_knee", 25],
  ["right_knee", 26],
  ["left_ankle", 27],
  ["right_ankle", 28],
];

export async function browserEstimatePose(imageBase64: string): Promise<UltralyticsPoseResponse> {
  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const landmarker = await visionManager.getImagePoseLandmarker();
  if (!landmarker) {
    throw new Error("Browser PoseLandmarker could not load.");
  }

  const res = landmarker.detect(canvas);
  const poses: UltralyticsPoseResponse["poses"] = (res.landmarks ?? []).map((lms) => {
    let minX = 1,
      minY = 1,
      maxX = 0,
      maxY = 0;
    for (const p of lms) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const keypoints = COCO_FROM_MP_POSE.map(([name, idx]) => {
      const lm = lms[idx];
      return {
        name,
        x: lm ? lm.x : 0,
        y: lm ? lm.y : 0,
        confidence: lm ? Number((lm.visibility ?? 0.85).toFixed(3)) : 0,
      };
    });
    return {
      confidence: 0.9,
      box: { x1: Math.max(0, minX), y1: Math.max(0, minY), x2: Math.min(1, maxX), y2: Math.min(1, maxY) },
      keypoints,
    };
  });

  return {
    status: "ok",
    task: "pose",
    model: "pose_landmarker_full.task",
    poses,
    count: poses.length,
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };
}

export async function browserClassifyFrame(
  imageBase64: string,
  topK: number = 5
): Promise<UltralyticsClassifyResponse> {
  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const classifier = await visionManager.getImageClassifier(topK);
  if (!classifier) {
    throw new Error("Browser ImageClassifier could not load.");
  }
  const res = classifier.classify(canvas);
  const cats = res.classifications?.[0]?.categories ?? [];
  const predictions = cats.slice(0, topK).map((c, idx) => ({
    class_id: typeof c.index === "number" ? c.index : idx,
    label: c.categoryName || "object",
    confidence: Number(c.score ?? 0),
  }));

  return {
    status: "ok",
    task: "classify",
    model: "efficientnet_lite0.tflite",
    predictions,
    top_label: predictions[0]?.label ?? null,
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };
}

export async function browserDetectFaces(
  imageBase64: string,
  _minConfidence: number = 0.45
): Promise<MediaPipeFaceDetectResponse> {
  const t0 = performance.now();
  const canvas = await base64ToCanvas(imageBase64);
  const detector = await visionManager.getImageFaceDetector();
  if (!detector) {
    throw new Error("Browser BlazeFace detector could not load.");
  }
  const res = detector.detect(canvas);
  const cw = Math.max(1, canvas.width);
  const ch = Math.max(1, canvas.height);

  const faces = (res.detections ?? []).map((det) => {
    const b = det.boundingBox ?? { originX: 0, originY: 0, width: 0, height: 0 };
    const kps = (det.keypoints ?? []).map((kp) => ({ x: kp.x, y: kp.y }));
    return {
      confidence: Number(det.categories?.[0]?.score ?? 0.9),
      box: {
        x1: Math.max(0, b.originX / cw),
        y1: Math.max(0, b.originY / ch),
        x2: Math.min(1, (b.originX + b.width) / cw),
        y2: Math.min(1, (b.originY + b.height) / ch),
      },
      keypoints: kps,
    };
  });

  return {
    status: "ok",
    model: "blaze_face_short_range.tflite",
    faces,
    count: faces.length,
    latency_ms: Number((performance.now() - t0).toFixed(1)),
  };
}

export function getBrowserUltralyticsStatus(): UltralyticsStatusResponse {
  return {
    status: "ok",
    ultralytics_version: "Browser ML",
    base_dir: "/models",
    default_files: {
      detect: "efficientdet_lite0.tflite",
      segment: "selfie_segmenter_landscape.tflite",
      pose: "pose_landmarker_full.task",
      classify: "efficientnet_lite0.tflite",
    },
    trackers_available: ["browser_iou"],
    tasks: {
      detect: {
        filename: "efficientdet_lite0.tflite",
        folder: "mediapipe",
        weight_present: true,
        size_mb: 4.4,
        loaded: true,
        status: "ready (browser)",
      },
      segment: {
        filename: "selfie_segmenter_landscape.tflite",
        folder: "mediapipe",
        weight_present: true,
        size_mb: 0.24,
        loaded: true,
        status: "ready (browser)",
      },
      pose: {
        filename: "pose_landmarker_full.task",
        folder: "models",
        weight_present: true,
        size_mb: 9.0,
        loaded: true,
        status: "ready (browser)",
      },
      classify: {
        filename: "efficientnet_lite0.tflite",
        folder: "mediapipe",
        weight_present: true,
        size_mb: 5.2,
        loaded: true,
        status: "ready (browser)",
      },
    },
  };
}

export function getBrowserMediaPipeStatus(): MediaPipeStatusResponse {
  return {
    status: "ok",
    mediapipe_version: "1.1.1",
    models: {
      gesture_recognizer: { path: "/models/gesture_recognizer.task", available: true, size_kb: 8177, loaded_backend: true },
      face_landmarker: { path: "/models/face_landmarker.task", available: true, size_kb: 3670, loaded_backend: true },
      pose_landmarker: { path: "/models/pose_landmarker_full.task", available: true, size_kb: 9178, loaded_backend: true },
      image_segmenter: { path: "/models/mediapipe/image_segmenter/selfie_segmenter_landscape.tflite", available: true, size_kb: 244, loaded_backend: true },
      face_detector: { path: "/models/mediapipe/face_detector/blaze_face_short_range.tflite", available: true, size_kb: 224, loaded_backend: true },
    },
  };
}

export function getBrowserARjsStatus(): ARjsStatusResponse {
  return {
    status: "ok",
    repo: "AR-js-org/AR.js",
    version: "3.4.8",
    license: "MIT",
    capabilities: {
      marker_tracking: true,
      nft_image_tracking: true,
      location_based_ar: true,
    },
    assets: {},
  };
}
