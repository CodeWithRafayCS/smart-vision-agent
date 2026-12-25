// Hides a WebGL canvas while its context is lost to prevent a blank white flash.
export function hideWhileLost(canvas: HTMLCanvasElement): () => void {
  const lost = (e: Event) => {
    e.preventDefault();
    canvas.style.visibility = "hidden";
  };
  const restored = () => {
    canvas.style.visibility = "";
  };
  canvas.addEventListener("webglcontextlost", lost, false);
  canvas.addEventListener("webglcontextrestored", restored, false);
  return () => {
    canvas.removeEventListener("webglcontextlost", lost, false);
    canvas.removeEventListener("webglcontextrestored", restored, false);
  };
}

export function hideIfLost(canvas: HTMLCanvasElement, gl: WebGLRenderingContext | null): void {
  if (gl && typeof gl.isContextLost === "function" && gl.isContextLost()) {
    canvas.style.visibility = "hidden";
  }
}
