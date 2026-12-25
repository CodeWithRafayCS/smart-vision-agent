/**
 * High-performance 2D canvas drawing routines for Hand Skeletons and AR Filters.
 */

import { Point2D, HAND_CONNECTIONS, THUMB_TIP, INDEX_TIP } from "./gestureRules";
import { POSE_CONNECTIONS, PoseLandmark } from "./body3DManager";
import { DetectedObjectItem } from "../api/client";

export class CanvasDrawer {
  /**
   * Draws 21-landmark hand skeleton with cyan joints and emerald bones.
   */
  public static drawHandSkeleton(
    ctx: CanvasRenderingContext2D,
    landmarks: Point2D[],
    width: number,
    height: number,
    isOK: boolean = false
  ): void {
    if (landmarks.length < 21) return;

    const pts = landmarks.map((lm) => ({
      x: lm.x * width,
      y: lm.y * height,
    }));

    // 1. Draw connecting bones
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const p1 = pts[startIdx];
      const p2 = pts[endIdx];
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }

    // 2. Draw landmarks
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const isFingertip = [4, 8, 12, 16, 20].includes(i);
      const isKnuckle = [5, 17].includes(i);

      ctx.beginPath();
      if (isFingertip) {
        ctx.arc(p.x, p.y, 6, 0, 2 * Math.PI);
        ctx.fillStyle = "#38bdf8";
        ctx.fill();
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 2;
        ctx.stroke();
      } else if (isKnuckle) {
        ctx.arc(p.x, p.y, 5, 0, 2 * Math.PI);
        ctx.fillStyle = "#f59e0b";
        ctx.fill();
      } else {
        ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
      }
    }

    // 3. Highlight OK pinch connection
    if (isOK) {
      const pThumb = pts[THUMB_TIP];
      const pIndex = pts[INDEX_TIP];
      const midX = (pThumb.x + pIndex.x) / 2;
      const midY = (pThumb.y + pIndex.y) / 2;

      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(pThumb.x, pThumb.y);
      ctx.lineTo(pIndex.x, pIndex.y);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(midX, midY, 14, 0, 2 * Math.PI);
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#22c55e";
      ctx.font = "bold 12px sans-serif";
      ctx.fillText("OK PINCH", midX + 16, midY + 4);
    }
  }

  /**
   * Draws 33-landmark full body pose skeleton with joints and limb segments.
   */
  public static drawPoseSkeleton(
    ctx: CanvasRenderingContext2D,
    landmarks: PoseLandmark[],
    width: number,
    height: number
  ): void {
    if (!landmarks || landmarks.length < 25) return;

    const pts = landmarks.map((lm) => ({
      x: lm.x * width,
      y: lm.y * height,
      v: lm.visibility ?? 1.0,
    }));

    // Draw connecting bones
    ctx.strokeStyle = "rgba(14, 165, 233, 0.75)";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";

    for (const [startIdx, endIdx] of POSE_CONNECTIONS) {
      const p1 = pts[startIdx];
      const p2 = pts[endIdx];
      if (p1 && p2 && p1.v > 0.4 && p2.v > 0.4) {
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }
    }

    // Draw joints
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.v > 0.4) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
        ctx.fillStyle = "#38bdf8";
        ctx.fill();
        ctx.strokeStyle = "#0284c7";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
  }

  /**
   * Draws real-time object detection boxes with labels and confidence meters.
   */
  public static drawObjectDetections(
    ctx: CanvasRenderingContext2D,
    detections: DetectedObjectItem[],
    width: number,
    height: number,
    mirrored: boolean = false,
    showTracking: boolean = true
  ): void {
    if (!detections || detections.length === 0) return;

    for (const det of detections) {
      const x1 = det.box.x1 * width;
      const y1 = det.box.y1 * height;
      const x2 = det.box.x2 * width;
      const y2 = det.box.y2 * height;
      const bw = Math.max(10, x2 - x1);
      const bh = Math.max(10, y2 - y1);

      // Neon bounding box
      ctx.strokeStyle = "#06b6d4";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1, y1, bw, bh);

      // Corner accent brackets
      const bracketLen = Math.min(16, bw / 4, bh / 4);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 3.5;

      // Top-left
      ctx.beginPath();
      ctx.moveTo(x1, y1 + bracketLen);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1 + bracketLen, y1);
      ctx.stroke();

      // Top-right
      ctx.beginPath();
      ctx.moveTo(x2 - bracketLen, y1);
      ctx.lineTo(x2, y1);
      ctx.lineTo(x2, y1 + bracketLen);
      ctx.stroke();

      // Bottom-left
      ctx.beginPath();
      ctx.moveTo(x1, y2 - bracketLen);
      ctx.lineTo(x1, y2);
      ctx.lineTo(x1 + bracketLen, y2);
      ctx.stroke();

      // Bottom-right
      ctx.beginPath();
      ctx.moveTo(x2 - bracketLen, y2);
      ctx.lineTo(x2, y2);
      ctx.lineTo(x2, y2 - bracketLen);
      ctx.stroke();

      // Label badge (un-flip text locally when CSS mirrors the canvas)
      const trackPrefix =
        showTracking && typeof det.track_id === "number" ? `#${det.track_id} ` : "";
      const moveSuffix =
        showTracking &&
        det.movement_direction &&
        det.movement_direction !== "stationary" &&
        det.movement_direction !== "uncertain"
          ? ` [${det.movement_direction}]`
          : "";
      const label = `${trackPrefix}${(det.label || "OBJECT").toUpperCase()} ${Math.round(
        det.confidence * 100
      )}%${moveSuffix}`;
      ctx.font = "bold 12px Inter, system-ui, sans-serif";
      const textWidth = ctx.measureText(label).width;
      const badgeW = textWidth + 14;
      const badgeH = 22;
      const badgeY = Math.max(0, y1 - badgeH);
      const badgeX = Math.max(0, Math.min(x1, Math.max(0, width - badgeW)));

      ctx.save();
      if (mirrored) {
        const badgeCenterX = badgeX + badgeW / 2;
        ctx.translate(badgeCenterX, badgeY + badgeH / 2);
        ctx.scale(-1, 1);
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        ctx.fillRect(-badgeW / 2, -badgeH / 2, badgeW, badgeH);
        ctx.fillStyle = "#38bdf8";
        ctx.fillText(label, -badgeW / 2 + 7, 4);
      } else {
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
        ctx.fillStyle = "#38bdf8";
        ctx.fillText(label, badgeX + 7, badgeY + badgeH - 7);
      }
      ctx.restore();
    }
  }

  /**
   * Draws a transparent AR accessory image rotated and scaled around its center.
   */
  public static drawAROverlay(
    ctx: CanvasRenderingContext2D,
    image: HTMLImageElement,
    cx: number,
    cy: number,
    targetWidth: number,
    angleDeg: number,
    alpha: number = 1.0
  ): void {
    if (!image.complete || image.naturalWidth <= 0 || image.naturalHeight <= 0 || targetWidth <= 5 || alpha <= 0.01) {
      return;
    }

    const aspect = image.naturalHeight / image.naturalWidth;
    const targetHeight = targetWidth * aspect;

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.translate(cx, cy);
    ctx.rotate((angleDeg * Math.PI) / 180);

    ctx.drawImage(
      image,
      -targetWidth / 2,
      -targetHeight / 2,
      targetWidth,
      targetHeight
    );

    ctx.restore();
  }
}
