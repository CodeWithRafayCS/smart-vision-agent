/**
 * High-performance 2D canvas drawing routines for Hand Skeletons and AR Filters.
 */

import { Point2D, HAND_CONNECTIONS, THUMB_TIP, INDEX_TIP } from "./gestureRules";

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
   * Draws a transparent AR accessory image rotated and scaled around its center.
   */
  public static drawAROverlay(
    ctx: CanvasRenderingContext2D,
    image: HTMLImageElement,
    cx: number,
    cy: number,
    targetWidth: number,
    angleDeg: number
  ): void {
    if (!image.complete || targetWidth <= 5) return;

    const aspect = image.naturalHeight / image.naturalWidth;
    const targetHeight = targetWidth * aspect;

    ctx.save();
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
