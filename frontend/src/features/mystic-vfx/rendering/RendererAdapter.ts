/**
 * Isolated VFX Rendering Adapter (Option C from MYSTIC_VFX_LICENSE_AUDIT.md).
 *
 * Keeps existing Three.js WebGLRenderer AR managers (Glasses3DManager, Body3DManager,
 * MiraCore3D) completely untouched and avoids mounting duplicate webcam streams or
 * mixing incompatible three/webgpu vs three core renderers on the same canvas.
 */
export interface RendererAdapterInfo {
  mode: "isolated-canvas2d-additive";
  webgpuSupported: boolean;
  rollshadeIntegrated: false;
  reason: string;
}

export function detectWebGPUSupport(): boolean {
  if (typeof navigator === "undefined") return false;
  return "gpu" in navigator && Boolean((navigator as { gpu?: unknown }).gpu);
}

export function getRendererAdapterInfo(): RendererAdapterInfo {
  const webgpuSupported = detectWebGPUSupport();
  return {
    mode: "isolated-canvas2d-additive",
    webgpuSupported,
    rollshadeIntegrated: false,
    reason: webgpuSupported
      ? "Using isolated zero-blur additive Canvas2D VFX layer to avoid mixing three/webgpu with existing WebGLRenderer AR managers."
      : "WebGPU unavailable; using isolated zero-blur additive Canvas2D VFX layer for reliable cross-GPU performance.",
  };
}

export class RendererAdapter {
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  readonly info: RendererAdapterInfo;

  constructor() {
    this.info = getRendererAdapterInfo();
  }

  attach(canvas: HTMLCanvasElement): CanvasRenderingContext2D | null {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: true });
    return this.ctx;
  }

  ensureSize(width: number, height: number): CanvasRenderingContext2D | null {
    if (!this.canvas) return null;
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    return this.ctx;
  }

  clear(): void {
    if (!this.canvas || !this.ctx) return;
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  dispose(): void {
    this.clear();
    this.canvas = null;
    this.ctx = null;
  }
}
