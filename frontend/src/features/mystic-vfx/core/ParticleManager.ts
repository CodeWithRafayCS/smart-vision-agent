export type ParticleMode = "burst" | "orbit" | "trail" | "attract" | "spark";

interface PooledParticle {
  active: boolean;
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  size: number;
  color: string;
  alpha: number;
  mode: ParticleMode;
  targetX: number;
  targetY: number;
  gravityY: number;
}

/**
 * Fixed-capacity object-pooled particle manager.
 * Zero per-frame heap allocations during continuous VFX rendering.
 */
export class ParticleManager {
  private pool: PooledParticle[] = [];
  private maxCapacity: number;
  private cursor = 0;
  private activeCount = 0;

  constructor(maxCapacity: number = 180) {
    this.maxCapacity = Math.max(16, Math.floor(maxCapacity));
    this.allocatePool(this.maxCapacity);
  }

  private allocatePool(capacity: number): void {
    this.pool = [];
    for (let i = 0; i < capacity; i++) {
      this.pool.push({
        active: false,
        x: 0,
        y: 0,
        vx: 0,
        vy: 0,
        life: 0,
        maxLife: 1,
        size: 2,
        color: "#f59e0b",
        alpha: 1,
        mode: "burst",
        targetX: 0,
        targetY: 0,
        gravityY: 0,
      });
    }
    this.cursor = 0;
    this.activeCount = 0;
  }

  setCapacity(nextCapacity: number): void {
    const clamped = Math.max(16, Math.floor(nextCapacity));
    if (clamped === this.maxCapacity) return;
    this.maxCapacity = clamped;
    this.allocatePool(clamped);
  }

  getActiveCount(): number {
    return this.activeCount;
  }

  getCapacity(): number {
    return this.maxCapacity;
  }

  private acquireSlot(): PooledParticle {
    const p = this.pool[this.cursor];
    this.cursor = (this.cursor + 1) % this.maxCapacity;
    if (!p.active) {
      this.activeCount += 1;
    }
    p.active = true;
    return p;
  }

  spawnBurst(
    x: number,
    y: number,
    count: number,
    color: string,
    speed: number = 140,
    gravityY: number = 0
  ): void {
    const n = Math.min(count, this.maxCapacity);
    for (let i = 0; i < n; i++) {
      const p = this.acquireSlot();
      const angle = (Math.PI * 2 * i) / Math.max(1, n) + (Math.random() - 0.5) * 0.4;
      const mag = speed * (0.45 + Math.random() * 0.75);
      p.x = x;
      p.y = y;
      p.vx = Math.cos(angle) * mag;
      p.vy = Math.sin(angle) * mag;
      p.life = 0;
      p.maxLife = 0.45 + Math.random() * 0.45;
      p.size = 2 + Math.random() * 2.8;
      p.color = color;
      p.alpha = 1;
      p.mode = "burst";
      p.targetX = x;
      p.targetY = y;
      p.gravityY = gravityY;
    }
  }

  spawnTrail(
    x: number,
    y: number,
    vx: number,
    vy: number,
    color: string,
    size: number = 2.6,
    maxLife: number = 0.38
  ): void {
    const p = this.acquireSlot();
    p.x = x + (Math.random() - 0.5) * 8;
    p.y = y + (Math.random() - 0.5) * 8;
    p.vx = vx + (Math.random() - 0.5) * 28;
    p.vy = vy + (Math.random() - 0.5) * 28;
    p.life = 0;
    p.maxLife = maxLife;
    p.size = size;
    p.color = color;
    p.alpha = 0.9;
    p.mode = "trail";
    p.targetX = x;
    p.targetY = y;
    p.gravityY = 0;
  }

  spawnAttract(
    targetX: number,
    targetY: number,
    radius: number,
    count: number,
    color: string
  ): void {
    const n = Math.min(count, Math.max(1, Math.floor(this.maxCapacity / 4)));
    for (let i = 0; i < n; i++) {
      const p = this.acquireSlot();
      const angle = Math.random() * Math.PI * 2;
      const dist = radius * (0.9 + Math.random() * 0.55);
      p.x = targetX + Math.cos(angle) * dist;
      p.y = targetY + Math.sin(angle) * dist;
      p.vx = -Math.sin(angle) * 55;
      p.vy = Math.cos(angle) * 55;
      p.life = 0;
      p.maxLife = 0.55 + Math.random() * 0.4;
      p.size = 1.8 + Math.random() * 2.2;
      p.color = color;
      p.alpha = 0.85;
      p.mode = "attract";
      p.targetX = targetX;
      p.targetY = targetY;
      p.gravityY = 0;
    }
  }

  update(dt: number): void {
    const safeDt = Math.min(0.05, Math.max(0, dt));
    let alive = 0;

    for (let i = 0; i < this.maxCapacity; i++) {
      const p = this.pool[i];
      if (!p.active) continue;

      p.life += safeDt;
      if (p.life >= p.maxLife) {
        p.active = false;
        continue;
      }

      if (p.mode === "attract") {
        const dx = p.targetX - p.x;
        const dy = p.targetY - p.y;
        p.vx += dx * safeDt * 6.5;
        p.vy += dy * safeDt * 6.5;
        p.vx *= 0.94;
        p.vy *= 0.94;
      } else {
        p.vy += p.gravityY * safeDt;
        p.vx *= 0.97;
        p.vy *= 0.97;
      }

      p.x += p.vx * safeDt;
      p.y += p.vy * safeDt;
      p.alpha = Math.max(0, 1 - p.life / p.maxLife);
      alive += 1;
    }

    this.activeCount = alive;
  }

  render(ctx: CanvasRenderingContext2D, glowPasses: 1 | 2 = 2): void {
    if (this.activeCount === 0) return;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    for (let i = 0; i < this.maxCapacity; i++) {
      const p = this.pool[i];
      if (!p.active) continue;

      if (glowPasses === 2) {
        ctx.globalAlpha = p.alpha * 0.3;
        ctx.fillStyle = p.color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size * 2.1, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.globalAlpha = p.alpha;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  clear(): void {
    for (let i = 0; i < this.maxCapacity; i++) {
      this.pool[i].active = false;
    }
    this.activeCount = 0;
  }
}
