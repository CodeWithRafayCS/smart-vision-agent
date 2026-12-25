import { render, cleanup } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MiraField } from "../components/mira/MiraField";

describe("MiraField reduced-motion support", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("does not schedule continuous RAF loop when prefers-reduced-motion is enabled and resumes when toggled off", () => {
    const holder: { handler: ((ev: MediaQueryListEvent) => void) | null } = { handler: null };
    const mockGl = {
      VERTEX_SHADER: 1,
      FRAGMENT_SHADER: 2,
      COMPILE_STATUS: 3,
      LINK_STATUS: 4,
      ARRAY_BUFFER: 5,
      STATIC_DRAW: 6,
      FLOAT: 7,
      TRIANGLES: 8,
      createShader: () => ({}),
      shaderSource: () => {},
      compileShader: () => {},
      getShaderParameter: () => true,
      deleteShader: () => {},
      createProgram: () => ({}),
      attachShader: () => {},
      linkProgram: () => {},
      getProgramParameter: () => true,
      deleteProgram: () => {},
      useProgram: () => {},
      createBuffer: () => ({}),
      bindBuffer: () => {},
      bufferData: () => {},
      deleteBuffer: () => {},
      getAttribLocation: () => 0,
      enableVertexAttribArray: () => {},
      vertexAttribPointer: () => {},
      getUniformLocation: () => ({}),
      uniform1f: () => {},
      uniform2f: () => {},
      viewport: () => {},
      drawArrays: vi.fn(),
      isContextLost: () => false,
    };

    const origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = vi.fn().mockReturnValue(mockGl) as never;

    const rafSpy = vi.spyOn(window, "requestAnimationFrame").mockReturnValue(42);
    const cafSpy = vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});

    window.matchMedia = vi.fn().mockReturnValue({
      matches: true,
      media: "(prefers-reduced-motion: reduce)",
      addEventListener: (_: string, fn: (ev: MediaQueryListEvent) => void) => {
        holder.handler = fn;
      },
      removeEventListener: vi.fn(),
    }) as never;

    render(<MiraField state="idle" />);
    // Static frame drawn once, ZERO continuous requestAnimationFrame scheduled
    expect(mockGl.drawArrays).toHaveBeenCalledTimes(1);
    expect(rafSpy).not.toHaveBeenCalled();

    // User turns OFF reduced motion at runtime -> RAF loop starts
    holder.handler?.({ matches: false } as MediaQueryListEvent);
    expect(rafSpy).toHaveBeenCalledTimes(1);

    // User turns ON reduced motion again -> RAF loop is cancelled cleanly
    holder.handler?.({ matches: true } as MediaQueryListEvent);
    expect(cafSpy).toHaveBeenCalledWith(42);

    HTMLCanvasElement.prototype.getContext = origGetContext;
  });
});
