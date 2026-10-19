export type DashboardMode = "preview" | "gestures" | "filters";
export type FilterType = "glasses" | "hat" | "mustache" | "none";

interface ModeTabsProps {
  currentMode: DashboardMode;
  onSelectMode: (mode: DashboardMode) => void;
  activeFilter: FilterType;
  onSelectFilter: (filter: FilterType) => void;
}

export function ModeTabs({
  currentMode,
  onSelectMode,
  activeFilter,
  onSelectFilter,
}: ModeTabsProps) {

  return (
    <div className="mode-navigation-bar">
      <div className="mode-tabs-group" role="tablist" aria-label="Vision Assistant Modes">
        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "preview"}
          className={`tab-btn ${currentMode === "preview" ? "active" : ""}`}
          onClick={() => onSelectMode("preview")}
        >
          📷 Camera Preview
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "gestures"}
          className={`tab-btn ${currentMode === "gestures" ? "active" : ""}`}
          onClick={() => onSelectMode("gestures")}
        >
          🖐 Hand Gestures (Phase 3)
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={currentMode === "filters"}
          className={`tab-btn ${currentMode === "filters" ? "active" : ""}`}
          onClick={() => onSelectMode("filters")}
        >
          👓 AR Face Filters (Phase 4)
        </button>
      </div>

      {/* AR Filter selection sub-bar when in filters mode */}
      {currentMode === "filters" && (
        <div className="filter-pills-bar">
          <span className="filter-label">Select Accessory:</span>
          <button
            type="button"
            className={`filter-pill ${activeFilter === "glasses" ? "selected" : ""}`}
            onClick={() => onSelectFilter("glasses")}
          >
            🕶 Sunglasses
          </button>
          <button
            type="button"
            className={`filter-pill ${activeFilter === "hat" ? "selected" : ""}`}
            onClick={() => onSelectFilter("hat")}
          >
            🎩 Fedora Hat
          </button>
          <button
            type="button"
            className={`filter-pill ${activeFilter === "mustache" ? "selected" : ""}`}
            onClick={() => onSelectFilter("mustache")}
          >
            🧔 Mustache
          </button>
          <button
            type="button"
            className={`filter-pill ${activeFilter === "none" ? "selected" : ""}`}
            onClick={() => onSelectFilter("none")}
          >
            ❌ Clear Filter
          </button>
        </div>
      )}
    </div>
  );
}
