import { ElementPalette } from "../types";
import { ImpactRipple } from "../spells/SpellController";

export interface EffectDrawContext {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  x: number;
  y: number;
  x2?: number;
  y2?: number;
  timeSec: number;
  rotationRad: number;
  scale: number;
  intensity: number;
  chargeLevel: number;
  aimX: number;
  aimY: number;
  palette: ElementPalette;
  glowPasses: 1 | 2;
  runeSegments: number;
  lightningDepth: number;
}

function strokeGlow(
  ctx: CanvasRenderingContext2D,
  palette: ElementPalette,
  width: number,
  glowPasses: 1 | 2,
  intensity: number,
  drawPath: () => void
): void {
  if (glowPasses === 2) {
    ctx.strokeStyle = palette.glow;
    ctx.lineWidth = width * 3.1;
    ctx.globalAlpha = Math.min(1, 0.24 * intensity);
    ctx.beginPath();
    drawPath();
    ctx.stroke();

    ctx.strokeStyle = palette.primary;
    ctx.lineWidth = width * 1.6;
    ctx.globalAlpha = Math.min(1, 0.55 * intensity);
    ctx.beginPath();
    drawPath();
    ctx.stroke();
  }
  ctx.strokeStyle = palette.core;
  ctx.lineWidth = width;
  ctx.globalAlpha = Math.min(1, 0.92 * intensity);
  ctx.beginPath();
  drawPath();
  ctx.stroke();
}

export function drawMandala(ec: EffectDrawContext): void {
  const { ctx, x, y, timeSec, rotationRad, scale, intensity, palette, glowPasses, runeSegments } =
    ec;
  const baseR = Math.min(ec.width, ec.height) * 0.16 * scale;
  const rot = timeSec * 0.9 + rotationRad;

  ctx.save();
  ctx.translate(x, y);
  ctx.globalCompositeOperation = "lighter";

  // Outer rotating ring + tick runes
  ctx.save();
  ctx.rotate(rot);
  strokeGlow(ctx, palette, 2.2, glowPasses, intensity, () => {
    ctx.arc(0, 0, baseR, 0, Math.PI * 2);
  });
  strokeGlow(ctx, palette, 1.5, glowPasses, intensity * 0.85, () => {
    ctx.arc(0, 0, baseR * 0.86, 0, Math.PI * 2);
  });
  strokeGlow(ctx, palette, 1.3, glowPasses, intensity * 0.9, () => {
    for (let i = 0; i < runeSegments; i++) {
      const a = (Math.PI * 2 * i) / runeSegments;
      const r1 = baseR * 0.86;
      const r2 = baseR * 1.0;
      ctx.moveTo(Math.cos(a) * r1, Math.sin(a) * r1);
      ctx.lineTo(Math.cos(a) * r2, Math.sin(a) * r2);
      const a2 = a + Math.PI / runeSegments / 2;
      ctx.moveTo(Math.cos(a) * (baseR * 0.93), Math.sin(a) * (baseR * 0.93));
      ctx.lineTo(Math.cos(a2) * (baseR * 0.96), Math.sin(a2) * (baseR * 0.96));
    }
  });
  ctx.restore();

  // Counter-rotating sacred hexagram / square pair
  ctx.save();
  ctx.rotate(-rot * 1.25);
  strokeGlow(ctx, palette, 1.8, glowPasses, intensity * 0.9, () => {
    for (let k = 0; k < 2; k++) {
      const offset = (k * Math.PI) / 4;
      for (let i = 0; i <= 4; i++) {
        const a = offset + (i * Math.PI) / 2;
        const px = Math.cos(a) * baseR * 0.78;
        const py = Math.sin(a) * baseR * 0.78;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }
  });
  ctx.restore();

  // Inner harmonic circle & core pulse
  const pulse = 1 + 0.08 * Math.sin(timeSec * 6.5);
  strokeGlow(ctx, palette, 2.0, glowPasses, intensity, () => {
    ctx.arc(0, 0, baseR * 0.44 * pulse, 0, Math.PI * 2);
  });
  const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, baseR * 0.42 * pulse);
  grad.addColorStop(0, palette.core);
  grad.addColorStop(0.35, palette.primary);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalAlpha = Math.min(1, 0.55 * intensity);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, baseR * 0.42 * pulse, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

export function drawEnergyCore(ec: EffectDrawContext): void {
  const { ctx, x, y, timeSec, scale, intensity, chargeLevel, palette, glowPasses } = ec;
  const charge = Math.max(0.15, chargeLevel);
  const r = Math.min(ec.width, ec.height) * (0.065 + charge * 0.085) * scale;
  const pulse = 1 + Math.sin(timeSec * (6 + charge * 10)) * 0.09;

  ctx.save();
  ctx.translate(x, y);
  ctx.globalCompositeOperation = "lighter";

  // Radial plasma glow
  const grad = ctx.createRadialGradient(0, 0, r * 0.08, 0, 0, r * 1.9 * pulse);
  grad.addColorStop(0, palette.core);
  grad.addColorStop(0.28, palette.primary);
  grad.addColorStop(0.65, palette.glow);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalAlpha = Math.min(1, (0.5 + charge * 0.45) * intensity);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, r * 1.9 * pulse, 0, Math.PI * 2);
  ctx.fill();

  // Charge progress arc
  strokeGlow(ctx, palette, 3.0, glowPasses, intensity, () => {
    ctx.arc(0, 0, r * 1.18, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * charge);
  });

  // Orbiting plasma filaments
  for (let i = 0; i < 3; i++) {
    ctx.save();
    ctx.rotate(timeSec * (1.8 + i * 0.7) * (i % 2 === 0 ? 1 : -1));
    strokeGlow(ctx, palette, 1.5, glowPasses, intensity * 0.85, () => {
      ctx.ellipse(0, 0, r * (0.72 + i * 0.14), r * 0.28, 0, 0, Math.PI * 2);
    });
    ctx.restore();
  }

  ctx.restore();
}

export function drawEnergyBeam(ec: EffectDrawContext): void {
  const { ctx, x, y, aimX, aimY, width, height, timeSec, intensity, palette, glowPasses } = ec;
  const len = Math.hypot(width, height) * 0.82;
  const endX = x + aimX * len;
  const endY = y + aimY * len;
  const nx = -aimY;
  const ny = aimX;

  ctx.save();
  ctx.globalCompositeOperation = "lighter";

  // Main lance beam
  strokeGlow(ctx, palette, 5.2, glowPasses, intensity, () => {
    ctx.moveTo(x, y);
    ctx.lineTo(endX, endY);
  });

  // Spiraling energy ribbon along beam
  strokeGlow(ctx, palette, 1.6, glowPasses, intensity * 0.8, () => {
    const steps = 26;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const wave = Math.sin(t * 16 - timeSec * 18) * (10 + t * 18);
      const px = x + aimX * len * t + nx * wave;
      const py = y + aimY * len * t + ny * wave;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
  });

  // Emitter muzzle flare
  const grad = ctx.createRadialGradient(x, y, 2, x, y, 42);
  grad.addColorStop(0, palette.core);
  grad.addColorStop(0.4, palette.primary);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalAlpha = Math.min(1, 0.85 * intensity);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(x, y, 42, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

export function drawShield(ec: EffectDrawContext): void {
  const { ctx, x, y, x2, y2, timeSec, scale, intensity, palette, glowPasses } = ec;
  const cx = x2 !== undefined ? (x + x2) * 0.5 : x;
  const cy = y2 !== undefined && y !== undefined ? (y + y2) * 0.5 : y;
  const span =
    x2 !== undefined && y2 !== undefined
      ? Math.max(95, Math.hypot(x2 - x, y2 - y) * 0.68)
      : Math.min(ec.width, ec.height) * 0.23;
  const r = span * scale;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.globalCompositeOperation = "lighter";

  // Translucent barrier dome
  const grad = ctx.createRadialGradient(0, 0, r * 0.1, 0, 0, r);
  grad.addColorStop(0, "rgba(0,0,0,0)");
  grad.addColorStop(0.72, palette.glow + "44");
  grad.addColorStop(1, palette.primary + "88");
  ctx.globalAlpha = Math.min(1, 0.65 * intensity);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, r, 0, Math.PI * 2);
  ctx.fill();

  // Outer hexagonal frame
  strokeGlow(ctx, palette, 2.8, glowPasses, intensity, () => {
    for (let i = 0; i <= 6; i++) {
      const a = (i * Math.PI) / 3 + Math.sin(timeSec * 1.4) * 0.04;
      const px = Math.cos(a) * r;
      const py = Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
  });

  // Inner honeycomb lattice
  const hexR = r * 0.28;
  strokeGlow(ctx, palette, 1.15, glowPasses, intensity * 0.72, () => {
    const centers: [number, number][] = [[0, 0]];
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3;
      centers.push([Math.cos(a) * hexR * 1.72, Math.sin(a) * hexR * 1.72]);
    }
    for (const [hx, hy] of centers) {
      for (let i = 0; i <= 6; i++) {
        const a = (i * Math.PI) / 3;
        const px = hx + Math.cos(a) * hexR * 0.92;
        const py = hy + Math.sin(a) * hexR * 0.92;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }
  });

  ctx.restore();
}

export function drawPortal(ec: EffectDrawContext): void {
  const { ctx, x, y, x2, y2, timeSec, scale, intensity, palette, glowPasses, runeSegments } = ec;
  const cx = x2 !== undefined ? (x + x2) * 0.5 : x;
  const cy = y2 !== undefined ? (y + y2) * 0.5 : y;
  const rx = Math.min(ec.width, ec.height) * 0.22 * scale;
  const ry = rx * 1.18;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.globalCompositeOperation = "lighter";

  // Dark inner dimensional depth vignette (normal blend)
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  const depth = ctx.createRadialGradient(0, 0, rx * 0.1, 0, 0, rx * 0.96);
  depth.addColorStop(0, "rgba(10, 6, 26, 0.76)");
  depth.addColorStop(0.75, "rgba(18, 10, 38, 0.42)");
  depth.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = depth;
  ctx.beginPath();
  ctx.ellipse(0, 0, rx * 0.94, ry * 0.94, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Concentric spinning spark rings
  strokeGlow(ctx, palette, 3.2, glowPasses, intensity, () => {
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
  });
  strokeGlow(ctx, palette, 1.8, glowPasses, intensity * 0.85, () => {
    ctx.ellipse(0, 0, rx * 0.88, ry * 0.88, timeSec * 0.35, 0, Math.PI * 2);
  });

  // Tangential sling sparks around perimeter
  strokeGlow(ctx, palette, 1.5, glowPasses, intensity * 0.92, () => {
    const sparks = Math.max(12, runeSegments * 2);
    for (let i = 0; i < sparks; i++) {
      const a = (Math.PI * 2 * i) / sparks + timeSec * 2.8;
      const sx = Math.cos(a) * rx;
      const sy = Math.sin(a) * ry;
      const tx = -Math.sin(a) * (16 + (i % 4) * 7);
      const ty = Math.cos(a) * (16 + (i % 4) * 7);
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + tx, sy + ty);
    }
  });

  ctx.restore();
}

export function drawRepulsor(ec: EffectDrawContext): void {
  const { ctx, x, y, timeSec, scale, intensity, palette, glowPasses } = ec;
  const r = Math.min(ec.width, ec.height) * 0.1 * scale;
  const pulse = 1 + 0.12 * Math.sin(timeSec * 12);

  ctx.save();
  ctx.translate(x, y);
  ctx.globalCompositeOperation = "lighter";

  const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, r * 1.8 * pulse);
  grad.addColorStop(0, "#ffffff");
  grad.addColorStop(0.26, palette.core);
  grad.addColorStop(0.58, palette.primary);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalAlpha = Math.min(1, 0.9 * intensity);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, r * 1.8 * pulse, 0, Math.PI * 2);
  ctx.fill();

  strokeGlow(ctx, palette, 2.4, glowPasses, intensity, () => {
    ctx.arc(0, 0, r * 0.65, 0, Math.PI * 2);
  });
  strokeGlow(ctx, palette, 1.8, glowPasses, intensity * 0.85, () => {
    const segs = 6;
    for (let i = 0; i < segs; i++) {
      const a = (Math.PI * 2 * i) / segs + timeSec * 1.5;
      ctx.moveTo(Math.cos(a) * r * 0.72, Math.sin(a) * r * 0.72);
      ctx.arc(0, 0, r * 1.05, a, a + 0.55);
    }
  });

  ctx.restore();
}

export function drawEnergyWeb(ec: EffectDrawContext): void {
  const { ctx, x, y, aimX, aimY, width, height, scale, intensity, palette, glowPasses } = ec;
  const reach = Math.min(width, height) * 0.42 * scale;
  const tx = x + aimX * reach;
  const ty = y + aimY * reach;

  ctx.save();
  ctx.globalCompositeOperation = "lighter";

  // Anchor tether line
  strokeGlow(ctx, palette, 2.6, glowPasses, intensity, () => {
    ctx.moveTo(x, y);
    ctx.lineTo(tx, ty);
  });

  // Radial geometric web net at target
  const webR = Math.min(width, height) * 0.14 * scale;
  const spokes = 8;
  strokeGlow(ctx, palette, 1.4, glowPasses, intensity * 0.9, () => {
    for (let i = 0; i < spokes; i++) {
      const a = (Math.PI * 2 * i) / spokes;
      ctx.moveTo(tx, ty);
      ctx.lineTo(tx + Math.cos(a) * webR, ty + Math.sin(a) * webR);
    }
    for (let ring = 1; ring <= 3; ring++) {
      const rr = (webR * ring) / 3;
      for (let i = 0; i <= spokes; i++) {
        const a = (Math.PI * 2 * i) / spokes;
        const px = tx + Math.cos(a) * rr;
        const py = ty + Math.sin(a) * rr;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }
  });

  ctx.restore();
}

type ArcSegment = [number, number, number, number];

let cachedLightningTimeSec = -1;
let cachedLightningSegments: ArcSegment[] = [];

function buildLightningBranch(
  out: ArcSegment[],
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  jitter: number,
  depth: number
): void {
  if (depth <= 0) {
    out.push([x1, y1, x2, y2]);
    return;
  }
  const mx = (x1 + x2) * 0.5 + (Math.random() - 0.5) * jitter;
  const my = (y1 + y2) * 0.5 + (Math.random() - 0.5) * jitter;
  buildLightningBranch(out, x1, y1, mx, my, jitter * 0.56, depth - 1);
  buildLightningBranch(out, mx, my, x2, y2, jitter * 0.56, depth - 1);
  if (depth >= 2 && Math.random() < 0.45) {
    const bx = mx + (Math.random() - 0.5) * jitter * 1.1;
    const by = my + (Math.random() - 0.5) * jitter * 1.1;
    buildLightningBranch(out, mx, my, bx, by, jitter * 0.4, depth - 2);
  }
}

export function drawLightning(ec: EffectDrawContext): void {
  const { ctx, x, y, x2, y2, width, height, timeSec, intensity, palette, glowPasses, lightningDepth } = ec;

  // Regenerate branching geometry at ~16 Hz for realistic crackle & minimal CPU cost
  if (
    cachedLightningTimeSec < 0 ||
    Math.abs(timeSec - cachedLightningTimeSec) >= 0.062 ||
    cachedLightningSegments.length === 0
  ) {
    cachedLightningTimeSec = timeSec;
    const segs: ArcSegment[] = [];
    if (x2 !== undefined && y2 !== undefined) {
      buildLightningBranch(segs, x, y, x2, y2, 42 * palette.sparkJitter, lightningDepth);
      buildLightningBranch(segs, x, y, x2, y2, 24 * palette.sparkJitter, lightningDepth);
    } else {
      const rays = 4;
      const rad = Math.min(width, height) * 0.24;
      for (let i = 0; i < rays; i++) {
        const a = Math.random() * Math.PI * 2;
        buildLightningBranch(
          segs,
          x,
          y,
          x + Math.cos(a) * rad,
          y + Math.sin(a) * rad,
          36 * palette.sparkJitter,
          lightningDepth
        );
      }
    }
    cachedLightningSegments = segs;
  }

  ctx.save();
  ctx.globalCompositeOperation = "lighter";

  strokeGlow(ctx, palette, 2.2, glowPasses, intensity, () => {
    for (let i = 0; i < cachedLightningSegments.length; i++) {
      const [ax, ay, bx, by] = cachedLightningSegments[i];
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
    }
  });

  ctx.restore();
}

export function drawImpactRipples(
  ctx: CanvasRenderingContext2D,
  ripples: ImpactRipple[],
  palette: ElementPalette,
  glowPasses: 1 | 2,
  intensity: number
): void {
  if (ripples.length === 0) return;
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (const r of ripples) {
    const t = Math.min(1, r.age / r.maxAge);
    const radius = r.maxRadius * (0.2 + 0.8 * t);
    const alpha = (1 - t) * intensity;
    strokeGlow(ctx, palette, 3.0 * (1 - t * 0.5), glowPasses, alpha, () => {
      ctx.arc(r.x, r.y, radius, 0, Math.PI * 2);
    });
  }
  ctx.restore();
}
