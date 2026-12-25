import { useState } from "react";
import { ObjectInventorySummary, OCRResponse, SceneEventItem } from "../api/client";
import {
  AVAILABLE_3D_MODELS,
  CATALOG_SCALE_MAX,
  CATALOG_SCALE_MIN,
  GlassesStyle,
  ModelCategory,
  OVERLAY_2D_FILTERS,
} from "../vision/filterCatalog";
import {
  CANONICAL_GESTURES,
  CanonicalGesture,
  DEFAULT_GESTURE_MAPPINGS,
  GESTURE_CONFIDENCE_THRESHOLD_DEFAULT,
  GESTURE_NONE,
  GestureIgnoreReason,
  HandSide,
  SAFE_GESTURE_ACTIONS,
  SafeGestureActionId,
} from "../vision/gestureRules";

export type { GlassesStyle, ModelCategory };
export type DashboardMode = "preview" | "filters" | "body" | "objects" | "gestures";
export type FilterType = string;

interface ModeTabsProps {
  currentMode: DashboardMode;
  onSelectMode: (mode: DashboardMode) => void;
  activeFilter: FilterType;
  onSelectFilter: (filter: FilterType) => void;
  glassesStyle?: GlassesStyle;
  onSelectGlassesStyle?: (style: GlassesStyle) => void;
  glassesScale?: number;
  onSelectGlassesScale?: (scale: number) => void;
  heightOffset?: number;
  onSelectHeightOffset?: (offset: number) => void;
  depthOffset?: number;
  onSelectDepthOffset?: (offset: number) => void;
  onResetCalibration?: () => void;
  isModelLoading?: boolean;
  arTrackingStatus?: "idle" | "loading" | "searching" | "tracking";
  onIdentifyObjectClick?: () => void;
  onReadTextClick?: () => void;
  onAnalyzeSceneClick?: () => void;
  trackingEnabled?: boolean;
  onToggleTracking?: () => void;
  trackedCount?: number;
  objectInventory?: ObjectInventorySummary | null;
  recentEvents?: SceneEventItem[];
  cameraMotionDetected?: boolean;
  onClearVisualMemory?: () => void;
  ocrReady?: boolean;
  ocrStatus?: string;
  ocrEngine?: string | null;
  continuousOcrEnabled?: boolean;
  onToggleContinuousOcr?: () => void;
  continuousOcrProcessing?: boolean;
  continuousOcrResult?: OCRResponse | null;
  bodyAccessory?: string;
  onSelectBodyAccessory?: (acc: string) => void;
  gestureControlEnabled?: boolean;
  onToggleGestureControl?: () => void;
  detectedGesture?: string;
  gestureConfidence?: number;
  detectedHandedness?: HandSide;
  stableGesture?: string;
  lastTriggeredAction?: string | null;
  gestureIgnoredReason?: GestureIgnoreReason | null;
  gestureIgnoredMessage?: string | null;
  gestureAwaitingNeutral?: boolean;
  gestureCooldownProgress?: number;
  gestureMinConfidence?: number;
  onChangeGestureMinConfidence?: (value: number) => void;
  gestureMappings?: Record<CanonicalGesture, SafeGestureActionId>;
  onChangeGestureMapping?: (gesture: CanonicalGesture, actionId: SafeGestureActionId) => void;
  onResetGestureMappings?: () => void;
  isPreviewPaused?: boolean;
  onTogglePreviewPause?: () => void;
}

type TabCategory = "All" | ModelCategory | "2D Overlays";

export function ModeTabs({
  currentMode,
  onSelectMode,
  activeFilter,
  onSelectFilter,
  glassesStyle = "classic_black",
  onSelectGlassesStyle,
  glassesScale = 1.0,
  onSelectGlassesScale,
  heightOffset = 0.0,
  onSelectHeightOffset,
  depthOffset = 0.0,
  onSelectDepthOffset,
  onResetCalibration,
  isModelLoading = false,
  arTrackingStatus = "idle",
  onIdentifyObjectClick,
  onReadTextClick,
  onAnalyzeSceneClick,
  trackingEnabled = true,
  onToggleTracking,
  trackedCount = 0,
  objectInventory = null,
  recentEvents = [],
  cameraMotionDetected = false,
  onClearVisualMemory,
  ocrReady = false,
  ocrStatus = "unavailable",
  ocrEngine = null,
  continuousOcrEnabled = false,
  onToggleContinuousOcr,
  continuousOcrProcessing = false,
  continuousOcrResult = null,
  bodyAccessory = "wings",
  onSelectBodyAccessory,
  gestureControlEnabled = false,
  onToggleGestureControl,
  detectedGesture = GESTURE_NONE,
  gestureConfidence = 0,
  detectedHandedness = "Unknown",
  stableGesture = GESTURE_NONE,
  lastTriggeredAction = null,
  gestureIgnoredReason = null,
  gestureIgnoredMessage = null,
  gestureAwaitingNeutral = false,
  gestureCooldownProgress = 1.0,
  gestureMinConfidence = GESTURE_CONFIDENCE_THRESHOLD_DEFAULT,
  onChangeGestureMinConfidence,
  gestureMappings = DEFAULT_GESTURE_MAPPINGS,
  onChangeGestureMapping,
  onResetGestureMappings,
  isPreviewPaused = false,
  onTogglePreviewPause,
}: ModeTabsProps) {
  const [selectedCategory, setSelectedCategory] = useState<TabCategory>("All");

  const categories: TabCategory[] = [
    "All",
    "Hats & Caps",
    "Glasses & Eyes",
    "Masks & Helmets",
    "Beards & Mustaches",
    "Ears & Horns",
    "Body & Wings",
    "2D Overlays",
  ];

  const filtered3DModels =
    selectedCategory === "All"
      ? AVAILABLE_3D_MODELS
      : selectedCategory === "2D Overlays"
      ? []
      : AVAILABLE_3D_MODELS.filter((m) => m.category === selectedCategory);

  const is3DFilterActive = AVAILABLE_3D_MODELS.some((m) => m.id === activeFilter);
  const active3DModel = AVAILABLE_3D_MODELS.find((m) => m.id === activeFilter);
  const arStatusLabel =
    arTrackingStatus === "tracking"
      ? "TRACKING"
      : arTrackingStatus === "searching"
      ? currentMode === "body"
        ? "SEARCHING BODY"
        : "SEARCHING FACE"
      : arTrackingStatus === "loading"
      ? "LOADING MODEL"
      : "STANDBY";

  return (
    <div className="mode-navigation-bar">
      {/* Primary Dashboard Mode Selector */}
      <div className="mode-tabs-group" role="tablist" aria-label="Vision Assistant Modes">
        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "filters"}
          className={`tab-btn ${currentMode === "filters" ? "active" : ""}`}
          onClick={() => onSelectMode("filters")}
        >
          👓 3D Face Filters
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "body"}
          className={`tab-btn ${currentMode === "body" ? "active" : ""}`}
          onClick={() => onSelectMode("body")}
        >
          🪽 Full-Body Tracking
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "objects"}
          className={`tab-btn ${currentMode === "objects" ? "active" : ""}`}
          onClick={() => onSelectMode("objects")}
        >
          🔍 Object Recognition & OCR
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "gestures"}
          className={`tab-btn ${currentMode === "gestures" ? "active" : ""}`}
          onClick={() => onSelectMode("gestures")}
        >
          🖐 Hand Gestures
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "preview"}
          className={`tab-btn ${currentMode === "preview" ? "active" : ""}`}
          onClick={() => onSelectMode("preview")}
        >
          📷 Camera Preview
        </button>
      </div>

      {/* AR Filter selection container when in filters mode */}
      {currentMode === "filters" && (
        <div className="filter-controls-container">
          {/* Category Selector Bar */}
          <div className="category-tabs-bar" role="tablist" aria-label="Filter Categories">
            <span className="filter-label">Categories:</span>
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                className={`category-btn ${selectedCategory === cat ? "active" : ""}`}
                onClick={() => setSelectedCategory(cat)}
              >
                {cat}
              </button>
            ))}
            <button
              type="button"
              className={`filter-pill clear-pill ${activeFilter === "none" ? "selected" : ""}`}
              onClick={() => onSelectFilter("none")}
            >
              ❌ Clear Filter
            </button>
            <span
              className={`ar-status-pill status-${arTrackingStatus}`}
              aria-label="AR tracking status"
              aria-live="polite"
            >
              {arStatusLabel}
            </span>
          </div>

          {/* Model Accessories Selection Grid/Pills */}
          <div className="filter-pills-bar">
            {filtered3DModels.map((item) => {
              const isSelected = activeFilter === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`filter-pill ${isSelected ? "selected glow-3d" : ""}`}
                  onClick={() => onSelectFilter(item.id)}
                  title={`${item.name} (${item.category}) - Dynamically placed on ${item.anchor}`}
                >
                  <span>{item.icon}</span>
                  <span>{item.name}</span>
                  {isSelected && isModelLoading && (
                    <span className="pill-spinner" aria-label="Loading model">
                      ⏳
                    </span>
                  )}
                </button>
              );
            })}

            {(selectedCategory === "All" || selectedCategory === "2D Overlays") && (
              <>
                {OVERLAY_2D_FILTERS.map((overlay) => (
                  <button
                    key={overlay.id}
                    type="button"
                    className={`filter-pill ${activeFilter === overlay.id ? "selected" : ""}`}
                    onClick={() => onSelectFilter(overlay.id)}
                  >
                    {overlay.icon} {overlay.name}
                  </button>
                ))}
              </>
            )}
          </div>

          {/* Dynamic 3D Controls & Fine-Tuning Sub-Bar */}
          {is3DFilterActive && (
            <div className="filter-sub-bar">
              <div className="sub-bar-group">
                <span className="filter-label">Active:</span>
                <span className="active-model-badge">
                  {active3DModel?.icon} {active3DModel?.name}
                  {isModelLoading && <span className="loading-tag"> (Loading...)</span>}
                </span>
                <span className="anchor-tag">Anchor: {active3DModel?.anchor}</span>
              </div>

              {activeFilter === "glasses3d" && onSelectGlassesStyle && (
                <div className="sub-bar-group">
                  <span className="filter-label">Finish:</span>
                  <button
                    type="button"
                    className={`style-pill ${glassesStyle === "classic_black" ? "selected" : ""}`}
                    onClick={() => onSelectGlassesStyle("classic_black")}
                  >
                    🕶 Matte Black
                  </button>
                  <button
                    type="button"
                    className={`style-pill ${glassesStyle === "woodgrain" ? "selected" : ""}`}
                    onClick={() => onSelectGlassesStyle("woodgrain")}
                  >
                    🪵 Woodgrain
                  </button>
                  <button
                    type="button"
                    className={`style-pill ${glassesStyle === "gold_luxury" ? "selected" : ""}`}
                    onClick={() => onSelectGlassesStyle("gold_luxury")}
                  >
                    🌟 Polished Gold
                  </button>
                  <button
                    type="button"
                    className={`style-pill ${glassesStyle === "cyber_tint" ? "selected" : ""}`}
                    onClick={() => onSelectGlassesStyle("cyber_tint")}
                  >
                    ⚡ Cyber Cyan
                  </button>
                </div>
              )}

              <div className="sub-bar-group tuning-controls">
                {onSelectGlassesScale && (
                  <div className="size-adjuster" title="Adjust 3D model scale">
                    <span className="filter-label">Size:</span>
                    <button
                      type="button"
                      className="btn-scale-step"
                      onClick={() =>
                        onSelectGlassesScale(
                          Math.max(CATALOG_SCALE_MIN, Number((glassesScale - 0.05).toFixed(2)))
                        )
                      }
                    >
                      −
                    </button>
                    <span className="scale-display-badge">
                      {Math.round(glassesScale * 100)}%
                    </span>
                    <button
                      type="button"
                      className="btn-scale-step"
                      onClick={() =>
                        onSelectGlassesScale(
                          Math.min(CATALOG_SCALE_MAX, Number((glassesScale + 0.05).toFixed(2)))
                        )
                      }
                    >
                      +
                    </button>
                  </div>
                )}

                {onSelectHeightOffset && (
                  <div className="size-adjuster" title="Adjust vertical position on face">
                    <span className="filter-label">Height:</span>
                    <button
                      type="button"
                      className="btn-scale-step"
                      onClick={() =>
                        onSelectHeightOffset(Number((heightOffset - 0.02).toFixed(2)))
                      }
                    >
                      ▼
                    </button>
                    <span className="scale-display-badge">
                      {heightOffset > 0 ? `+${Math.round(heightOffset * 100)}` : Math.round(heightOffset * 100)}
                    </span>
                    <button
                      type="button"
                      className="btn-scale-step"
                      onClick={() =>
                        onSelectHeightOffset(Number((heightOffset + 0.02).toFixed(2)))
                      }
                    >
                      ▲
                    </button>
                  </div>
                )}

                {onSelectDepthOffset && (
                  <div className="size-adjuster" title="Adjust forward/backward depth">
                    <span className="filter-label">Depth:</span>
                    <button
                      type="button"
                      className="btn-scale-step"
                      onClick={() =>
                        onSelectDepthOffset(Number((depthOffset - 0.02).toFixed(2)))
                      }
                    >
                      ◀
                    </button>
                    <span className="scale-display-badge">
                      {depthOffset > 0 ? `+${Math.round(depthOffset * 100)}` : Math.round(depthOffset * 100)}
                    </span>
                    <button
                      type="button"
                      className="btn-scale-step"
                      onClick={() =>
                        onSelectDepthOffset(Number((depthOffset + 0.02).toFixed(2)))
                      }
                    >
                      ▶
                    </button>
                  </div>
                )}

                {onResetCalibration && (
                  <button
                    type="button"
                    className="style-pill reset-pill"
                    onClick={onResetCalibration}
                    title="Reset size and offsets to default"
                  >
                    ↺ Reset
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Body Tracking Mode Bar */}
      {currentMode === "body" && onSelectBodyAccessory && (
        <div className="filter-controls-container">
          <div className="filter-pills-bar">
            <span className="filter-label">Body Accessory:</span>
            <button
              type="button"
              className={`filter-pill ${bodyAccessory === "wings" ? "selected glow-3d" : ""}`}
              onClick={() => onSelectBodyAccessory("wings")}
            >
              🪽 Angel Wings (Spine Anchor)
            </button>
            <button
              type="button"
              className={`filter-pill ${bodyAccessory === "military_armor" ? "selected glow-3d" : ""}`}
              onClick={() => onSelectBodyAccessory("military_armor")}
            >
              🛡️ Combat Body Armor (Torso Anchor)
            </button>
            <button
              type="button"
              className={`filter-pill ${bodyAccessory === "none" ? "selected" : ""}`}
              onClick={() => onSelectBodyAccessory("none")}
            >
              ❌ No Wearable
            </button>
            <span
              className={`ar-status-pill status-${arTrackingStatus}`}
              aria-label="AR body tracking status"
              aria-live="polite"
            >
              {arStatusLabel}
            </span>
          </div>
        </div>
      )}

      {/* Object Recognition Mode Bar */}
      {currentMode === "objects" && (
        <div className="filter-controls-container">
          <div className="filter-pills-bar">
            <span className="filter-label">Object Vision AI:</span>
            {onIdentifyObjectClick && (
              <button
                type="button"
                className="filter-pill selected glow-3d"
                onClick={onIdentifyObjectClick}
              >
                🔍 Identify Visible Object & Explain
              </button>
            )}
            {onReadTextClick && (
              <button
                type="button"
                className="filter-pill"
                onClick={onReadTextClick}
              >
                📝 Read Text (OCR)
              </button>
            )}
            {onAnalyzeSceneClick && (
              <button
                type="button"
                className="filter-pill"
                onClick={onAnalyzeSceneClick}
              >
                🧠 Understand Scene
              </button>
            )}
            {onToggleTracking && (
              <button
                type="button"
                className={`filter-pill ${trackingEnabled ? "selected" : ""}`}
                onClick={onToggleTracking}
                aria-pressed={trackingEnabled}
              >
                {trackingEnabled ? `🎯 Track IDs: ON (${trackedCount})` : "🎯 Track IDs: OFF"}
              </button>
            )}
            {onToggleContinuousOcr && (
              <button
                type="button"
                className={`filter-pill ${continuousOcrEnabled ? "selected" : ""}`}
                onClick={onToggleContinuousOcr}
                aria-pressed={continuousOcrEnabled}
                title="Opt-in throttled continuous local text reading"
              >
                {continuousOcrEnabled ? "🔄 Continuous OCR: ON" : "🔄 Continuous OCR: OFF"}
              </button>
            )}
            <span className="filter-label" aria-label="OCR readiness status">
              {ocrReady
                ? `OCR: READY (${ocrEngine || "local"})`
                : `OCR: ${ocrStatus.toUpperCase()}`}
              {continuousOcrProcessing ? " • Reading..." : ""}
            </span>
            {onClearVisualMemory && (
              <button
                type="button"
                className="filter-pill"
                onClick={onClearVisualMemory}
                title="Clear ephemeral session tracking & recent scene events"
              >
                🧹 Clear Memory
              </button>
            )}
          </div>
          {(continuousOcrEnabled || continuousOcrResult) && (
            <div className="continuous-ocr-bar" role="region" aria-label="Continuous OCR Output">
              <div className="continuous-ocr-header">
                <span>
                  Live OCR{" "}
                  {continuousOcrProcessing
                    ? "(Scanning...)"
                    : continuousOcrResult
                    ? `[${continuousOcrResult.status.toUpperCase()}${
                        typeof continuousOcrResult.latency_ms === "number"
                          ? ` • ${continuousOcrResult.latency_ms}ms`
                          : ""
                      }]`
                    : "(Waiting for frame...)"}
                </span>
                {continuousOcrResult?.confidence_supported === false && (
                  <span className="ocr-conf-note">
                    Confidence N/A ({continuousOcrResult.engine || "WinRT"})
                  </span>
                )}
              </div>
              {continuousOcrResult ? (
                continuousOcrResult.text ? (
                  <>
                    <p className="continuous-ocr-text">{continuousOcrResult.text}</p>
                    {continuousOcrResult.confidence_supported &&
                      continuousOcrResult.blocks.some((b) => typeof b.confidence === "number") && (
                        <div className="ocr-confidence-row" aria-label="Continuous OCR word confidence">
                          {typeof continuousOcrResult.average_confidence === "number" && (
                            <span className="ocr-conf-chip avg">
                              Avg {Math.round(continuousOcrResult.average_confidence * 100)}%
                            </span>
                          )}
                          {continuousOcrResult.blocks
                            .filter((b) => typeof b.confidence === "number")
                            .slice(0, 6)
                            .map((b, idx) => (
                              <span key={`${b.text}-${idx}`} className="ocr-conf-chip">
                                {b.text} {Math.round((b.confidence as number) * 100)}%
                              </span>
                            ))}
                        </div>
                      )}
                  </>
                ) : (
                  <p className="continuous-ocr-text">
                    {continuousOcrResult.error || "No readable text detected in current view."}
                  </p>
                )
              ) : (
                <p className="continuous-ocr-text">Waiting for camera frame...</p>
              )}
            </div>
          )}
          {objectInventory && objectInventory.total_count > 0 && (
            <div className="object-inventory-strip" role="region" aria-label="Object Inventory Summary">
              <span className="filter-label">
                Inventory ({objectInventory.total_count}):
              </span>
              {objectInventory.by_class.slice(0, 5).map((grp) => (
                <span
                  key={grp.label}
                  className="inventory-item-chip"
                  title={grp.purpose}
                >
                  {grp.display_name} ×{grp.count} ({grp.regions.slice(0, 2).join(", ")})
                  {grp.knowledge_known ? ` — ${grp.purpose}` : ""}
                </span>
              ))}
            </div>
          )}
          {(recentEvents.length > 0 || cameraMotionDetected) && (
            <div className="tracking-events-strip" aria-label="Recent scene events">
              <span className="filter-label">Recent Events:</span>
              {cameraMotionDetected && (
                <span className="tracking-event-chip motion-guard">
                  Camera Motion Guard (movement suppressed)
                </span>
              )}
              {recentEvents.slice(0, 4).map((ev, idx) => (
                <span key={`${ev.track_id ?? "cam"}-${ev.event}-${idx}`} className="tracking-event-chip">
                  {ev.description}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
      {/* Hand Gestures Safe Control Panel */}
      {currentMode === "gestures" && (
        <div
          className="filter-controls-container gesture-control-panel"
          role="region"
          aria-label="Gesture Control Panel"
        >
          <div className="gesture-control-header">
            <div className="gesture-control-status-group">
              {onToggleGestureControl && (
                <button
                  type="button"
                  className={`filter-pill gesture-toggle-btn ${
                    gestureControlEnabled ? "selected glow-gesture-active" : ""
                  }`}
                  onClick={onToggleGestureControl}
                  aria-pressed={gestureControlEnabled}
                >
                  {gestureControlEnabled ? "🟢 Gesture Control: ON" : "⚪ Gesture Control: OFF"}
                </button>
              )}
              <span
                className={`gesture-active-indicator ${gestureControlEnabled ? "active" : "idle"}`}
                aria-live="polite"
              >
                {gestureControlEnabled ? "ACTIVE" : "DISABLED"}
              </span>
              {onTogglePreviewPause && (
                <button
                  type="button"
                  className={`filter-pill ${isPreviewPaused ? "selected" : ""}`}
                  onClick={onTogglePreviewPause}
                  aria-pressed={isPreviewPaused}
                >
                  {isPreviewPaused ? "▶ Resume Preview" : "⏸ Pause Preview"}
                </button>
              )}
            </div>

            <div className="gesture-live-metrics" aria-label="Detected gesture telemetry">
              <span className="gesture-metric-chip">
                Gesture: <strong>{detectedGesture}</strong>
              </span>
              <span className="gesture-metric-chip">
                Hand: <strong>{detectedHandedness === "Unknown" ? "—" : detectedHandedness}</strong>
              </span>
              <span className="gesture-metric-chip">
                Confidence:{" "}
                <strong>
                  {detectedGesture === GESTURE_NONE ? "—" : `${Math.round(gestureConfidence * 100)}%`}
                </strong>
              </span>
              <span className="gesture-metric-chip">
                Stable: <strong>{stableGesture}</strong>
              </span>
              <span className="gesture-metric-chip">
                Last Action: <strong>{lastTriggeredAction || "None"}</strong>
              </span>
              <span
                className="gesture-cooldown-meter"
                title={`Cooldown ready: ${Math.round(gestureCooldownProgress * 100)}%`}
                aria-label={`Cooldown ${Math.round(gestureCooldownProgress * 100)} percent`}
              >
                <span
                  className="gesture-cooldown-fill"
                  style={{ width: `${Math.round(gestureCooldownProgress * 100)}%` }}
                />
              </span>
            </div>
          </div>

          <div className="gesture-feedback-row" role="status" aria-live="polite">
            {gestureIgnoredMessage ? (
              <span className={`gesture-feedback-badge reason-${gestureIgnoredReason ?? "info"}`}>
                {gestureIgnoredMessage}
              </span>
            ) : gestureAwaitingNeutral ? (
              <span className="gesture-feedback-badge reason-awaiting_neutral">
                Relax hand to neutral before next action.
              </span>
            ) : gestureControlEnabled ? (
              <span className="gesture-feedback-badge reason-ready">
                Ready — show a configured gesture steady to trigger a safe in-app UI action.
              </span>
            ) : (
              <span className="gesture-feedback-badge reason-disabled">
                Gesture control is disabled. Hand preview stays visible; no actions will run.
              </span>
            )}
            <span className="gesture-safety-note">
              Allowlisted in-app UI actions only (local processing).
            </span>
          </div>

          <div className="gesture-config-row">
            <div className="gesture-mappings-grid" aria-label="Gesture to action mappings">
              {CANONICAL_GESTURES.map((gesture) => (
                <label key={gesture} className="gesture-mapping-item">
                  <span className="gesture-mapping-label">{gesture}</span>
                  <select
                    className="gesture-mapping-select"
                    aria-label={`Action for ${gesture}`}
                    value={gestureMappings[gesture] ?? "none"}
                    onChange={(e) =>
                      onChangeGestureMapping?.(gesture, e.target.value as SafeGestureActionId)
                    }
                  >
                    {SAFE_GESTURE_ACTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>

            <div className="gesture-threshold-controls">
              {onChangeGestureMinConfidence && (
                <label className="gesture-threshold-label">
                  <span>Min Confidence: {Math.round(gestureMinConfidence * 100)}%</span>
                  <input
                    type="range"
                    min={0.45}
                    max={0.95}
                    step={0.05}
                    value={gestureMinConfidence}
                    onChange={(e) => onChangeGestureMinConfidence(Number(e.target.value))}
                    aria-label="Minimum gesture confidence threshold"
                  />
                </label>
              )}
              {onResetGestureMappings && (
                <button
                  type="button"
                  className="style-pill reset-pill"
                  onClick={onResetGestureMappings}
                >
                  ↺ Reset Mappings
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
