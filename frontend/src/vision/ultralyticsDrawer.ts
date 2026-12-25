// Shared 2D canvas overlay renderer for Ultralytics YOLO26 instance segmentation & COCO-17 pose.
import type {
  UltralyticsPosePerson,
  UltralyticsSegmentInstance,
} from "../api/client";

export const COCO_SKELETON: Array<[string, string]> = [
  ["nose", "left_eye"],
  ["nose", "right_eye"],
  ["left_eye", "left_ear"],
  ["right_eye", "right_ear"],
  ["left_shoulder", "right_shoulder"],
  ["left_shoulder", "left_elbow"],
  ["left_elbow", "left_wrist"],
  ["right_shoulder", "right_elbow"],
  ["right_elbow", "right_wrist"],
  ["left_shoulder", "left_hip"],
  ["right_shoulder", "right_hip"],
  ["left_hip", "right_hip"],
  ["left_hip", "left_knee"],
  ["left_knee", "left_ankle"],
  ["right_hip", "right_knee"],
  ["right_knee", "right_ankle"],
];

export function drawSegmentationOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  instances: UltralyticsSegmentInstance[],
  mirrorLabels: boolean = false
): void {
  instances.forEach((inst, idx) => {
    const hue = (idx * 67 + 260) % 360;
    if (inst.polygon.length >= 3) {
      ctx.beginPath();
      inst.polygon.forEach(([px, py], i) => {
        if (i === 0) ctx.moveTo(px * width, py * height);
        else ctx.lineTo(px * width, py * height);
      });
      ctx.closePath();
      ctx.fillStyle = `hsla(${hue}, 92%, 62%, 0.24)`;
      ctx.fill();
      ctx.strokeStyle = `hsl(${hue}, 96%, 72%)`;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }

    const bx = inst.box.x1 * width;
    const by = inst.box.y1 * height;
    const bw = (inst.box.x2 - inst.box.x1) * width;
    const bh = (inst.box.y2 - inst.box.y1) * height;
    ctx.strokeStyle = `hsla(${hue}, 96%, 74%, 0.85)`;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, bw, bh);

    const label = `${inst.label} ${(inst.confidence * 100).toFixed(0)}%`;
    ctx.font = "600 13px 'Share Tech Mono', ui-monospace, monospace";
    const textW = ctx.measureText(label).width;
    const padX = 7;
    const boxW = textW + padX * 2;
    const boxH = 22;
    const ly = Math.max(0, by - boxH - 2);

    ctx.save();
    if (mirrorLabels) {
      // Un-flip text so labels read left-to-right on a mirrored selfie canvas
      ctx.translate(bx + boxW / 2, ly + boxH / 2);
      ctx.scale(-1, 1);
      ctx.fillStyle = "rgba(8, 4, 18, 0.84)";
      ctx.fillRect(-boxW / 2, -boxH / 2, boxW, boxH);
      ctx.strokeStyle = `hsl(${hue}, 90%, 70%)`;
      ctx.lineWidth = 1;
      ctx.strokeRect(-boxW / 2, -boxH / 2, boxW, boxH);
      ctx.fillStyle = "#f5f3ff";
      ctx.fillText(label, -boxW / 2 + padX, 4);
    } else {
      ctx.fillStyle = "rgba(8, 4, 18, 0.84)";
      ctx.fillRect(bx, ly, boxW, boxH);
      ctx.strokeStyle = `hsl(${hue}, 90%, 70%)`;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, ly, boxW, boxH);
      ctx.fillStyle = "#f5f3ff";
      ctx.fillText(label, bx + padX, ly + 15);
    }
    ctx.restore();
  });
}

export function drawPoseOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  poses: UltralyticsPosePerson[]
): void {
  poses.forEach((person) => {
    const kpMap = new Map(person.keypoints.map((kp) => [kp.name, kp]));
    ctx.strokeStyle = "#f5a623";
    ctx.lineWidth = 3;
    ctx.shadowColor = "rgba(245, 166, 35, 0.65)";
    ctx.shadowBlur = 8;

    for (const [a, b] of COCO_SKELETON) {
      const ka = kpMap.get(a);
      const kb = kpMap.get(b);
      if (!ka || !kb) continue;
      if ((ka.confidence ?? 0) < 0.35 || (kb.confidence ?? 0) < 0.35) continue;
      ctx.beginPath();
      ctx.moveTo(ka.x * width, ka.y * height);
      ctx.lineTo(kb.x * width, kb.y * height);
      ctx.stroke();
    }

    ctx.shadowBlur = 0;
    for (const kp of person.keypoints) {
      if ((kp.confidence ?? 0) < 0.35) continue;
      ctx.beginPath();
      ctx.arc(kp.x * width, kp.y * height, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#c084fc";
      ctx.fill();
      ctx.strokeStyle = "#fef3c7";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  });
}
