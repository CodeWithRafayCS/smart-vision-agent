import { ElementPalette } from "../types";

const CUBE_EDGES: [number, number][] = [
  [0, 1], [1, 3], [3, 2], [2, 0],
  [4, 5], [5, 7], [7, 6], [6, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

const SUBCUBE_OFFSETS: [number, number, number][] = [
  [-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
  [-1, -1, 1],  [1, -1, 1],  [-1, 1, 1],  [1, 1, 1],
];

const RUNE_CARD_TITLES = [
  { glyph: "◈", title: "AETHER" },
  { glyph: "△", title: "PRISM" },
  { glyph: "⬡", title: "AEGIS" },
  { glyph: "◎", title: "VORTEX" },
  { glyph: "✦", title: "NOVA" },
];

export interface InteractiveState {
  // Pinch-grabbable virtual orb (normalized 0..1)
  orbX: number;
  orbY: number;
  orbScale: number;
  grabbed: boolean;
  // 3D Cube assembly explosion factor (0 = assembled, 1 = exploded)
  explodeFactor: number;
  cubeRotX: number;
  cubeRotY: number;
  // Rune carousel rotation angle + inertia
  carouselAngle: number;
  carouselVelocity: number;
}

/**
 * Original 3D-projected interactive objects (assembly/disassembly cube, pinch-grab orb,
 * and procedural floating rune-card carousel — zero external JPGs or copyrighted art).
 */
export class InteractiveObjects {
  state: InteractiveState = {
    orbX: 0.5,
    orbY: 0.5,
    orbScale: 1,
    grabbed: false,
    explodeFactor: 0.25,
    cubeRotX: 0.45,
    cubeRotY: 0.65,
    carouselAngle: 0,
    carouselVelocity: 0.18,
  };

  reset(): void {
    this.state = {
      orbX: 0.5,
      orbY: 0.5,
      orbScale: 1,
      grabbed: false,
      explodeFactor: 0.25,
      cubeRotX: 0.45,
      cubeRotY: 0.65,
      carouselAngle: 0,
      carouselVelocity: 0.18,
    };
  }

  update(
    dt: number,
    pinchActive: boolean,
    pinchPoint: { x: number; y: number; z: number } | null,
    horizontalVelocity: number,
    handDistance: number,
    palmScale: number = 0.14
  ): void {
    const safeDt = Math.min(0.05, Math.max(0, dt));

    // Smooth cube rotation driven by horizontal hand swipe
    this.state.cubeRotY += safeDt * 0.72 + horizontalVelocity * safeDt * 0.65;
    this.state.cubeRotX += safeDt * 0.32;

    // Use real 2D palmScale (distance from camera) OR two-hand distance for cube assembly/explosion
    const scaleNorm = Math.min(1, Math.max(0, (palmScale - 0.09) / 0.18));
    const targetExplode =
      handDistance > 0.08
        ? Math.min(1, Math.max(0, (handDistance - 0.14) * 2.2))
        : pinchActive
        ? scaleNorm
        : 0.22 + 0.12 * Math.sin(performance.now() * 0.0015);
    this.state.explodeFactor += (targetExplode - this.state.explodeFactor) * Math.min(1, safeDt * 7);

    // Pinch grabbing logic with real palmScale-based sizing
    if (pinchActive && pinchPoint) {
      this.state.grabbed = true;
      this.state.orbX += (pinchPoint.x - this.state.orbX) * Math.min(1, safeDt * 14);
      this.state.orbY += (pinchPoint.y - this.state.orbY) * Math.min(1, safeDt * 14);
      const targetScale = Math.min(1.85, Math.max(0.68, 0.72 + scaleNorm * 1.05));
      this.state.orbScale += (targetScale - this.state.orbScale) * Math.min(1, safeDt * 8);
    } else {
      this.state.grabbed = false;
      this.state.orbScale += (1 - this.state.orbScale) * Math.min(1, safeDt * 3.5);
    }

    // Carousel inertia rotation driven by mirrored-corrected horizontal hand velocity
    if (Math.abs(horizontalVelocity) > 0.14) {
      this.state.carouselVelocity = horizontalVelocity * 2.1;
    } else {
      this.state.carouselVelocity *= 0.94;
      if (Math.abs(this.state.carouselVelocity) < 0.08) {
        this.state.carouselVelocity = 0.08;
      }
    }
    this.state.carouselAngle += this.state.carouselVelocity * safeDt;
  }

  private project(
    vx: number,
    vy: number,
    vz: number,
    cx: number,
    cy: number,
    fov: number
  ): [number, number] {
    const rotY = this.state.cubeRotY;
    const rotX = this.state.cubeRotX;
    const cosY = Math.cos(rotY);
    const sinY = Math.sin(rotY);
    const x1 = vx * cosY - vz * sinY;
    const z1 = vx * sinY + vz * cosY;

    const cosX = Math.cos(rotX);
    const sinX = Math.sin(rotX);
    const y2 = vy * cosX - z1 * sinX;
    const z2 = vy * sinX + z1 * cosX;

    const perspective = fov / Math.max(120, fov + z2);
    return [cx + x1 * perspective, cy + y2 * perspective];
  }

  renderAssemblyCube(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    palette: ElementPalette,
    glowPasses: 1 | 2,
    intensity: number
  ): void {
    const cx = this.state.orbX * width;
    const cy = this.state.orbY * height;
    const baseSize = Math.min(width, height) * 0.068 * this.state.orbScale;
    const spread = baseSize * (1.1 + this.state.explodeFactor * 1.9);
    const fov = 560;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    const drawAllEdges = () => {
      for (const [ox, oy, oz] of SUBCUBE_OFFSETS) {
        const bx = ox * spread;
        const by = oy * spread;
        const bz = oz * spread;
        const pts: [number, number][] = [];
        for (const [sx, sy, sz] of SUBCUBE_OFFSETS) {
          pts.push(
            this.project(
              bx + sx * baseSize * 0.45,
              by + sy * baseSize * 0.45,
              bz + sz * baseSize * 0.45,
              cx,
              cy,
              fov
            )
          );
        }
        for (const [a, b] of CUBE_EDGES) {
          ctx.moveTo(pts[a][0], pts[a][1]);
          ctx.lineTo(pts[b][0], pts[b][1]);
        }
      }
    };

    if (glowPasses === 2) {
      ctx.strokeStyle = palette.glow;
      ctx.lineWidth = 4.2;
      ctx.globalAlpha = Math.min(1, 0.25 * intensity);
      ctx.beginPath();
      drawAllEdges();
      ctx.stroke();
    }

    ctx.strokeStyle = this.state.grabbed ? "#ffffff" : palette.primary;
    ctx.lineWidth = this.state.grabbed ? 2.1 : 1.5;
    ctx.globalAlpha = Math.min(1, 0.9 * intensity);
    ctx.beginPath();
    drawAllEdges();
    ctx.stroke();

    // Central core anchor
    ctx.fillStyle = palette.core;
    ctx.globalAlpha = Math.min(1, 0.85 * intensity);
    ctx.beginPath();
    ctx.arc(cx, cy, 5 + this.state.explodeFactor * 5, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  renderRuneCarousel(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    palette: ElementPalette,
    intensity: number,
    mirrored: boolean = true
  ): void {
    const cx = width * 0.5;
    const cy = height * 0.5;
    const radiusX = width * 0.28;
    const radiusZ = 140;
    const count = RUNE_CARD_TITLES.length;

    const items = RUNE_CARD_TITLES.map((card, i) => {
      const ang = this.state.carouselAngle + (Math.PI * 2 * i) / count;
      const x = Math.sin(ang) * radiusX;
      const z = Math.cos(ang) * radiusZ;
      const depth = (z + radiusZ) / (2 * radiusZ);
      return { card, x, z, depth };
    }).sort((a, b) => a.z - b.z);

    ctx.save();
    for (const item of items) {
      const scale = 0.62 + item.depth * 0.5;
      const cardW = Math.min(width, height) * 0.16 * scale;
      const cardH = cardW * 1.48;
      const px = cx + item.x;
      const py = cy + (1 - item.depth) * 18;
      const alpha = Math.min(1, (0.35 + item.depth * 0.62) * intensity);

      ctx.save();
      ctx.translate(px, py);
      ctx.globalAlpha = alpha;

      // Translucent obsidian card body
      ctx.fillStyle = "rgba(15, 10, 28, 0.82)";
      ctx.strokeStyle = item.depth > 0.7 ? palette.core : palette.primary;
      ctx.lineWidth = item.depth > 0.7 ? 2.4 : 1.4;
      ctx.beginPath();
      ctx.roundRect(-cardW / 2, -cardH / 2, cardW, cardH, 10 * scale);
      ctx.fill();
      ctx.stroke();

      // Inner geometric border
      ctx.strokeStyle = palette.secondary;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(
        -cardW / 2 + 6 * scale,
        -cardH / 2 + 6 * scale,
        cardW - 12 * scale,
        cardH - 12 * scale,
        7 * scale
      );
      ctx.stroke();

      // Un-mirror text when canvas overlay is CSS scaleX(-1) so titles read left-to-right
      if (mirrored) {
        ctx.scale(-1, 1);
      }

      // Procedural glyph + title
      ctx.fillStyle = palette.core;
      ctx.font = `600 ${Math.round(30 * scale)}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(item.card.glyph, 0, -cardH * 0.08);

      ctx.fillStyle = palette.secondary;
      ctx.font = `600 ${Math.round(11 * scale)}px monospace`;
      ctx.fillText(item.card.title, 0, cardH * 0.28);
      ctx.restore();
    }
    ctx.restore();
  }
}
