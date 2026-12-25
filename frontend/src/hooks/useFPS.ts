import { useRef, useState, useCallback } from "react";

export interface UseFPSReturn {
  fps: number;
  tick: () => void;
  reset: () => void;
}

const FPS_UI_EMIT_INTERVAL_MS = 250;

/**
 * Computes a sliding-window moving-average FPS driven by the active
 * render/inference loop, throttling React state updates to avoid
 * per-frame full-tree re-renders.
 */
export function useFPS(windowSize: number = 30): UseFPSReturn {
  const [fps, setFps] = useState<number>(0);
  const deltasRef = useRef<number[]>([]);
  const lastTimeRef = useRef<number | null>(null);
  const lastEmitMsRef = useRef<number>(0);

  const tick = useCallback(() => {
    const nowMs = performance.now();
    const now = nowMs / 1000;
    if (lastTimeRef.current !== null) {
      const delta = now - lastTimeRef.current;
      if (delta > 0.000001) {
        deltasRef.current.push(delta);
        if (deltasRef.current.length > windowSize) {
          deltasRef.current.shift();
        }
        if (nowMs - lastEmitMsRef.current >= FPS_UI_EMIT_INTERVAL_MS) {
          lastEmitMsRef.current = nowMs;
          const avgDelta =
            deltasRef.current.reduce((sum, d) => sum + d, 0) / deltasRef.current.length;
          setFps(avgDelta > 0 ? 1 / avgDelta : 0);
        }
      }
    }
    lastTimeRef.current = now;
  }, [windowSize]);

  const reset = useCallback(() => {
    deltasRef.current = [];
    lastTimeRef.current = null;
    lastEmitMsRef.current = 0;
    setFps(0);
  }, []);

  return { fps, tick, reset };
}
