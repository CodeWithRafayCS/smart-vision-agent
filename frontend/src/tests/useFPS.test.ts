import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useFPS } from "../hooks/useFPS";

describe("useFPS", () => {
  it("computes sliding-window FPS and throttles UI state emissions to 250ms", () => {
    let nowMs = 1000;
    vi.spyOn(performance, "now").mockImplementation(() => nowMs);

    const { result } = renderHook(() => useFPS(5));

    // Tick 1 establishes baseline timestamp
    act(() => {
      result.current.tick();
    });
    expect(result.current.fps).toBe(0);

    // Ticks within 250ms window do not force React re-render until >= 250ms elapsed
    nowMs = 1040; // +40ms (25 FPS)
    act(() => {
      result.current.tick();
    });
    expect(result.current.fps).toBeCloseTo(25, 1);

    nowMs = 1080; // only +40ms since last UI emit at 1040 -> throttled
    act(() => {
      result.current.tick();
    });
    expect(result.current.fps).toBeCloseTo(25, 1);

    nowMs = 1300; // +220ms delta -> throttled window exceeded (1300 - 1040 = 260ms)
    act(() => {
      result.current.tick();
    });
    // Deltas: [0.04, 0.04, 0.22] -> avg 0.1s -> 10 FPS
    expect(result.current.fps).toBeCloseTo(10, 1);

    act(() => {
      result.current.reset();
    });
    expect(result.current.fps).toBe(0);
  });
});
