import { useCallback, useEffect, useRef, useState } from "react";
import { Body3DManager } from "../vision/body3DManager";
import {
  AVAILABLE_3D_MODELS,
  BODY_ACCESSORY_IDS,
  CATALOG_POS_MAX,
  CATALOG_POS_MIN,
  CATALOG_SCALE_MAX,
  CATALOG_SCALE_MIN,
  GlassesStyle,
  OVERLAY_2D_FILTERS,
} from "../vision/filterCatalog";
import { Glasses3DManager } from "../vision/glasses3DManager";

export function useARFilters(onVisionError: (err: string | null) => void) {
  const [activeFilter, setActiveFilterState] = useState<string>("cowboy_hat");
  const [glassesStyle, setGlassesStyleState] = useState<GlassesStyle>("classic_black");
  const [glassesScale, setGlassesScaleState] = useState<number>(1.0);
  const [heightOffset, setHeightOffsetState] = useState<number>(0.0);
  const [depthOffset, setDepthOffsetState] = useState<number>(0.0);

  const activeFilterRef = useRef<string>(activeFilter);
  const glassesStyleRef = useRef<GlassesStyle>(glassesStyle);
  const glassesScaleRef = useRef<number>(glassesScale);
  const heightOffsetRef = useRef<number>(heightOffset);
  const depthOffsetRef = useRef<number>(depthOffset);

  const threeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bodyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const glasses3DManagerRef = useRef<Glasses3DManager | null>(null);
  const body3DManagerRef = useRef<Body3DManager | null>(null);
  const filterImagesRef = useRef<Record<string, HTMLImageElement>>({});

  // Initialize Three.js face & body managers once
  useEffect(() => {
    if (threeCanvasRef.current && !glasses3DManagerRef.current) {
      glasses3DManagerRef.current = new Glasses3DManager(threeCanvasRef.current);
    }
    if (bodyCanvasRef.current && !body3DManagerRef.current) {
      body3DManagerRef.current = new Body3DManager(bodyCanvasRef.current);
    }
    return () => {
      glasses3DManagerRef.current?.destroy();
      glasses3DManagerRef.current = null;
      body3DManagerRef.current?.destroy();
      body3DManagerRef.current = null;
    };
  }, []);

  // Preload 2D overlay PNGs from canonical catalog
  useEffect(() => {
    for (const overlay of OVERLAY_2D_FILTERS) {
      const img = new Image();
      img.src = overlay.imagePath;
      filterImagesRef.current[overlay.id] = img;
    }
    if (filterImagesRef.current["mustache_2d"]) {
      filterImagesRef.current["mustache"] = filterImagesRef.current["mustache_2d"];
    }
  }, []);

  const setActiveFilter = useCallback(
    (next: string | ((prev: string) => string)) => {
      setActiveFilterState((prev) => {
        const resolved = typeof next === "function" ? next(prev) : next;
        activeFilterRef.current = resolved;
        if (resolved === "none") {
          glasses3DManagerRef.current?.setVisible(false);
          body3DManagerRef.current?.setVisible(false);
        }
        return resolved;
      });
    },
    []
  );

  const setGlassesStyle = useCallback((style: GlassesStyle) => {
    glassesStyleRef.current = style;
    setGlassesStyleState(style);
    glasses3DManagerRef.current?.setStyle(style);
  }, []);

  const setGlassesScale = useCallback((scale: number) => {
    const clamped = Math.max(CATALOG_SCALE_MIN, Math.min(CATALOG_SCALE_MAX, Number(scale.toFixed(2))));
    glassesScaleRef.current = clamped;
    setGlassesScaleState(clamped);
    glasses3DManagerRef.current?.setSizeMultiplier(clamped);
  }, []);

  const setHeightOffset = useCallback((offset: number) => {
    const clamped = Math.max(CATALOG_POS_MIN, Math.min(CATALOG_POS_MAX, Number(offset.toFixed(3))));
    heightOffsetRef.current = clamped;
    setHeightOffsetState(clamped);
    glasses3DManagerRef.current?.setHeightOffset(clamped);
  }, []);

  const setDepthOffset = useCallback((offset: number) => {
    const clamped = Math.max(CATALOG_POS_MIN, Math.min(CATALOG_POS_MAX, Number(offset.toFixed(3))));
    depthOffsetRef.current = clamped;
    setDepthOffsetState(clamped);
    glasses3DManagerRef.current?.setDepthOffset(clamped);
  }, []);

  const applyPositionDelta = useCallback(
    (dy: number, dz: number) => {
      if (dy !== 0) {
        setHeightOffset(heightOffsetRef.current + dy);
      }
      if (dz !== 0) {
        setDepthOffset(depthOffsetRef.current + dz);
      }
    },
    [setDepthOffset, setHeightOffset]
  );

  const handleResetCalibration = useCallback(() => {
    glassesScaleRef.current = 1.0;
    heightOffsetRef.current = 0.0;
    depthOffsetRef.current = 0.0;
    setGlassesScaleState(1.0);
    setHeightOffsetState(0.0);
    setDepthOffsetState(0.0);
    glasses3DManagerRef.current?.resetCalibration();
  }, []);

  const selectBodyAccessory = useCallback(
    (accessory: string) => {
      setActiveFilter(accessory);
      if (body3DManagerRef.current) {
        if (accessory === "wings" || accessory === "military_armor") {
          void body3DManagerRef.current
            .setAccessory(accessory)
            .then(() => {
              body3DManagerRef.current?.setVisible(true);
              onVisionError(null);
            })
            .catch((err) => {
              const detail = err instanceof Error ? err.message : "Failed to load body accessory";
              onVisionError(`Unable to load 3D accessory '${accessory}': ${detail}`);
            });
        } else {
          body3DManagerRef.current.setVisible(false);
        }
      }
    },
    [onVisionError, setActiveFilter]
  );

  const clearOverlays = useCallback(() => {
    setActiveFilter("none");
    glasses3DManagerRef.current?.setVisible(false);
    body3DManagerRef.current?.setVisible(false);
  }, [setActiveFilter]);

  // Load 3D face model whenever activeFilter switches to a 3D face asset
  useEffect(() => {
    const is3D = AVAILABLE_3D_MODELS.some((m) => m.id === activeFilter);
    if (is3D && !BODY_ACCESSORY_IDS.has(activeFilter) && glasses3DManagerRef.current) {
      void glasses3DManagerRef.current
        .setModel(activeFilter)
        .then(() => {
          glasses3DManagerRef.current?.setVisible(true);
          onVisionError(null);
        })
        .catch((err) => {
          const detail = err instanceof Error ? err.message : "Failed to load 3D model";
          console.warn("[useARFilters] 3D face model load failed:", detail);
          onVisionError(`Unable to load 3D filter '${activeFilter}': ${detail}. Camera remains active.`);
        });
    }
  }, [activeFilter, onVisionError]);

  return {
    activeFilter,
    activeFilterRef,
    glassesStyle,
    glassesStyleRef,
    glassesScale,
    glassesScaleRef,
    heightOffset,
    depthOffset,
    setActiveFilter,
    setGlassesStyle,
    setGlassesScale,
    setHeightOffset,
    setDepthOffset,
    applyPositionDelta,
    handleResetCalibration,
    selectBodyAccessory,
    clearOverlays,
    threeCanvasRef,
    bodyCanvasRef,
    glasses3DManagerRef,
    body3DManagerRef,
    filterImagesRef,
  };
}
