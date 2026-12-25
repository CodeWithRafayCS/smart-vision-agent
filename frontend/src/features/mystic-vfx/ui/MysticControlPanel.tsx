import { useState } from "react";
import { ELEMENT_ORDER, ELEMENT_PALETTES, SPELL_ORDER, SPELL_REGISTRY } from "../spells/SpellRegistry";
import { ElementId, MysticSnapshot, QualityLevel, SpellId } from "../types";

interface MysticControlPanelProps {
  snapshot: MysticSnapshot;
  onToggleEnabled: () => void;
  onToggleLock?: () => void;
  onToggleDuel?: () => void;
  onToggleAudio?: () => void;
  onClearPlaced?: () => void;
  onSelectSpell: (spell: SpellId) => void;
  onSelectElement: (element: ElementId) => void;
  onSelectQuality: (quality: QualityLevel) => void;
  onChangeIntensity: (value: number) => void;
  onClearAll: () => void;
}

const QUALITY_OPTIONS: QualityLevel[] = ["low", "medium", "high"];

export function MysticControlPanel({
  snapshot,
  onToggleEnabled,
  onToggleLock,
  onToggleDuel,
  onToggleAudio,
  onClearPlaced,
  onSelectSpell,
  onSelectElement,
  onSelectQuality,
  onChangeIntensity,
  onClearAll,
}: MysticControlPanelProps) {
  const [showGuide, setShowGuide] = useState(false);
  const activeSpellMeta =
    snapshot.activeSpell !== "none" ? SPELL_REGISTRY[snapshot.activeSpell] : null;
  const chargePct = Math.round(snapshot.chargeLevel * 100);

  return (
    <div className="mystic-panel" role="region" aria-label="Mystic VFX Engine Controls">
      <div className="mystic-row mystic-head">
        <div className="mystic-title-group">
          <span className="mystic-badge">MYSTIC VFX</span>
          <span className="mystic-meta">
            {snapshot.enabled
              ? `${activeSpellMeta?.label ?? "Idle"} · ${ELEMENT_PALETTES[snapshot.element].label}`
              : "Standby"}
            {snapshot.enabled && snapshot.fps > 0 ? ` · ${snapshot.fps} FPS` : ""}
          </span>
        </div>
        <div className="mystic-head-actions">
          <button
            type="button"
            className={`mira-drawer-btn ${snapshot.enabled ? "active" : ""}`}
            aria-pressed={snapshot.enabled}
            onClick={onToggleEnabled}
          >
            {snapshot.enabled ? "● Mystic ON" : "Enable Mystic"}
          </button>
          {onToggleLock && (
            <button
              type="button"
              className={`mira-drawer-btn ${snapshot.gestureLocked ? "active" : ""}`}
              aria-pressed={Boolean(snapshot.gestureLocked)}
              title="Lock the current spell so hands move/rotate it without switching spells"
              onClick={onToggleLock}
            >
              {snapshot.gestureLocked ? "🔒 Locked" : "Auto Switch"}
            </button>
          )}
          {onToggleDuel && (
            <button
              type="button"
              className={`mira-drawer-btn ${snapshot.duelActive ? "active" : ""}`}
              aria-pressed={Boolean(snapshot.duelActive)}
              title="Launch Sanctum Dark-Orb Duel game (shortcut: G)"
              onClick={onToggleDuel}
            >
              {snapshot.duelActive ? "■ End Duel" : "⚔ Duel (G)"}
            </button>
          )}
          {onToggleAudio && (
            <button
              type="button"
              className={`mira-drawer-btn ${snapshot.audioEnabled ? "active" : ""}`}
              aria-pressed={Boolean(snapshot.audioEnabled)}
              onClick={onToggleAudio}
            >
              {snapshot.audioEnabled ? "🔊 SFX ON" : "🔇 Muted"}
            </button>
          )}
          <button
            type="button"
            className={`mira-drawer-btn ${showGuide ? "active" : ""}`}
            onClick={() => setShowGuide((g) => !g)}
          >
            {showGuide ? "Hide Guide" : "Spells Guide"}
          </button>
          {onClearPlaced && (
            <button
              type="button"
              className="mira-drawer-btn"
              onClick={onClearPlaced}
              title="Clear placed portals and seals (shortcut: C)"
            >
              Clear Placed ({snapshot.placedCount ?? 0})
            </button>
          )}
          <button
            type="button"
            className="mira-drawer-btn"
            onClick={onClearAll}
            title="Deactivate all active spells"
          >
            Clear All
          </button>
        </div>
      </div>

      {/* Spell Selection */}
      <div className="mystic-row" role="group" aria-label="Spell selector">
        {SPELL_ORDER.map((id) => {
          const def = SPELL_REGISTRY[id];
          const active = snapshot.activeSpell === id;
          return (
            <button
              key={id}
              type="button"
              className={`mystic-pill ${active ? "active" : ""}`}
              aria-pressed={active}
              title={def.description}
              onClick={() => onSelectSpell(id)}
            >
              {def.shortLabel}
            </button>
          );
        })}
      </div>

      {/* Element Selection + Quality + Intensity */}
      <div className="mystic-row mystic-bottom-row">
        <div className="mystic-elements" role="group" aria-label="Element selector">
          {ELEMENT_ORDER.map((el) => {
            const pal = ELEMENT_PALETTES[el];
            const active = snapshot.element === el;
            return (
              <button
                key={el}
                type="button"
                className={`mystic-el-chip ${active ? "active" : ""}`}
                aria-pressed={active}
                onClick={() => onSelectElement(el)}
                style={
                  active
                    ? { borderColor: pal.primary, color: pal.core, boxShadow: `0 0 8px ${pal.glow}` }
                    : undefined
                }
              >
                <span
                  className="mystic-dot"
                  style={{ background: pal.primary }}
                  aria-hidden="true"
                />
                {pal.label}
              </button>
            );
          })}
        </div>

        <div className="mystic-tuning">
          {snapshot.recommendedQuality && snapshot.recommendedQuality !== snapshot.quality && (
            <button
              type="button"
              className="mystic-q-btn"
              title={`FPS is low — switch to ${snapshot.recommendedQuality.toUpperCase()} quality`}
              onClick={() => onSelectQuality(snapshot.recommendedQuality!)}
            >
              Try {snapshot.recommendedQuality.toUpperCase()}
            </button>
          )}
          <div className="mystic-quality-group" role="group" aria-label="VFX quality">
            {QUALITY_OPTIONS.map((q) => (
              <button
                key={q}
                type="button"
                className={`mystic-q-btn ${snapshot.quality === q ? "active" : ""}`}
                aria-pressed={snapshot.quality === q}
                onClick={() => onSelectQuality(q)}
              >
                {q.toUpperCase()}
              </button>
            ))}
          </div>

          <label className="mystic-slider-label">
            <span>Intensity</span>
            <input
              type="range"
              min={0.2}
              max={1.5}
              step={0.05}
              value={snapshot.intensity}
              aria-label="Effect intensity"
              onChange={(e) => onChangeIntensity(Number(e.target.value))}
            />
          </label>
        </div>
      </div>

      {/* Live Telemetry & Charge Meter */}
      <div className="mystic-row mystic-status-row">
        <span>
          Gesture:{" "}
          <strong>
            {snapshot.comboLabel
              ? snapshot.comboLabel
              : snapshot.sanctumGesture && snapshot.sanctumGesture !== "none"
              ? snapshot.sanctumGesture
              : snapshot.gesture === "none"
              ? "Waiting"
              : snapshot.gesture.replace(/_/g, " ")}
          </strong>{" "}
          ({snapshot.gesturePhase}
          {snapshot.gestureConfidence > 0
            ? ` · ${Math.round(snapshot.gestureConfidence * 100)}%`
            : ""}
          {` · ${snapshot.handsDetected ?? 0} hand${(snapshot.handsDetected ?? 0) === 1 ? "" : "s"}`}
          )
        </span>
        {snapshot.trackingError && (
          <span style={{ color: "#fda4af" }} role="alert">
            {snapshot.trackingError}
          </span>
        )}
        <div className="mystic-charge-wrap" aria-label={`Energy charge ${chargePct}%`}>
          <span>Charge {chargePct}%</span>
          <div className="mystic-charge-bar">
            <div
              className="mystic-charge-fill"
              style={{
                width: `${chargePct}%`,
                background: ELEMENT_PALETTES[snapshot.element].primary,
              }}
            />
          </div>
        </div>
        <span>Particles: {snapshot.particleCount}</span>
      </div>

      {showGuide && (
        <div
          className="mystic-row"
          style={{ fontSize: "11px", lineHeight: 1.5, opacity: 0.92, display: "block" }}
        >
          <strong>Open palm</strong> shield · <strong>Thrust palm</strong> energy blast ·{" "}
          <strong>Index circle</strong> portal · <strong>Still index</strong> laser beam ·{" "}
          <strong>V hold</strong> place seal · <strong>Pinch</strong> drag / <strong>2×Pinch</strong> resize ·{" "}
          <strong>3 fingers</strong> eldritch whip · <strong>Thumb+pinky</strong> time rewind ·{" "}
          <strong>Index+pinky</strong> mirror dimension · <strong>2×Mirror</strong> astral double ·{" "}
          <strong>2×Open</strong> lightning &amp; <strong>slam</strong> implosion ·{" "}
          <strong>2×V</strong> clones · <strong>2×Index</strong> crimson bands ·{" "}
          <strong>Palm+Fist</strong> black hole → butterflies · <strong>Palm+Index</strong> 3D galaxy ·{" "}
          <strong>Fist 1s</strong> clear
        </div>
      )}
    </div>
  );
}
