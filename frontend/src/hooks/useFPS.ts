import { useRef, useState, useCallback } from "react";

export interface UseFPSReturn {
  fps: number;
  tick: () => void;
  reset: () => void;
}

/**
 * Computes a sliding-window moving-average FPS matching the Phase 2
 * backend MovingAverageFPS utility.
 */
export function useFPS(windowSize: number = 30): UseFPSReturn {
  const [fps, setFps] = useState<number>(0);
  const deltasRef = useRef<number[]>([]);
  const lastTimeRef = useRef<number | null>(null);

  const tick = useCallback(() => {
    const now = performance.now() / 1000;
    if (lastTimeRef.current !== null) {
      const delta = now - lastTimeRef.current;
      if (delta > 0.000001) {
        deltasRef.current.push(delta);
        if (deltasRef.current.length > windowSize) {
          deltasRef.current.shift();
        }
        const avgDelta =
          deltasRef.current.reduce((sum, d) => sum + d, 0) / deltasRef.current.length;
        setFps(avgDelta > 0 ? 1 / avgDelta : 0);
      }
    }
    lastTimeRef.current = now;
  }, [windowSize]);

  const reset = useCallback(() => {
    deltasRef.current = [];
    lastTimeRef.current = null;
    setFps(0);
  }, []);

  return { fps, tick, reset };
}
