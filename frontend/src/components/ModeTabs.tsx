import { useState } from "react";
import {
  AVAILABLE_3D_MODELS,
  GlassesStyle,
  ModelCategory,
} from "../vision/glasses3DManager";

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
  onIdentifyObjectClick?: () => void;
  bodyAccessory?: string;
  onSelectBodyAccessory?: (acc: string) => void;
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
  onIdentifyObjectClick,
  bodyAccessory = "wings",
  onSelectBodyAccessory,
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
                <button
                  type="button"
                  className={`filter-pill ${activeFilter === "glasses" ? "selected" : ""}`}
                  onClick={() => onSelectFilter("glasses")}
                >
                  🕶️ 2D Sunglasses
                </button>
                <button
                  type="button"
                  className={`filter-pill ${activeFilter === "hat_2d" ? "selected" : ""}`}
                  onClick={() => onSelectFilter("hat_2d")}
                >
                  🎩 2D Fedora Hat
                </button>
                <button
                  type="button"
                  className={`filter-pill ${activeFilter === "mustache_2d" ? "selected" : ""}`}
                  onClick={() => onSelectFilter("mustache_2d")}
                >
                  🧔 2D Mustache
                </button>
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
                          Math.max(0.5, Number((glassesScale - 0.05).toFixed(2)))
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
                          Math.min(2.0, Number((glassesScale + 0.05).toFixed(2)))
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
            <span className="filter-label">
              (Live YOLO bounding boxes are rendered continuously in real-time)
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
