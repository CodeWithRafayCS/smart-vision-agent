import { useRef } from "react";
import {
  AirScribbleSound,
  AirScribblesSnapshot,
  AirStringsSnapshot,
  CatsCradleSnapshot,
  StudioExperienceId,
  XRayFit,
  XRayLayerKey,
  XRayMirrorSnapshot,
  XRayPreset,
  XRayRenderMode,
  XRayRevealMode,
} from "./types";

interface CreativeStudioPanelProps {
  activeExperience: StudioExperienceId;
  isStreaming: boolean;
  airStrings: AirStringsSnapshot | null;
  airScribbles: AirScribblesSnapshot | null;
  catsCradle: CatsCradleSnapshot | null;
  xrayMirror: XRayMirrorSnapshot | null;
  onCloseExperience: () => void;
  // Air Strings actions
  onClearAirStrings: () => void;
  onLoadSong: (file: File) => void;
  onClearSong: () => void;
  // Air Scribbles actions
  onToggleScribblePlay: () => void;
  onUndoScribble: () => void;
  onClearScribble: () => void;
  onChangeLoopSeconds: (sec: number) => void;
  onChangeScribbleSound: (sound: AirScribbleSound) => void;
  // X-Ray Mirror actions
  onXRayPreset: (preset: XRayPreset) => void;
  onXRayLayer: (layer: XRayLayerKey, val: boolean) => void;
  onXRayFit: (fit: Partial<XRayFit>) => void;
  onXRayResetFit: () => void;
  onXRayRenderMode: (mode: XRayRenderMode) => void;
  onXRayBrightness: (val: number) => void;
  onXRayRealThrough: (val: number) => void;
  onXRayEdgeFeather: (val: number) => void;
  onXRayRevealMode: (mode: XRayRevealMode) => void;
  onXRayToggleLens: () => void;
  onXRayDebugDots: (enabled: boolean) => void;
}

const SOUND_OPTIONS: ReadonlyArray<{ id: AirScribbleSound; label: string }> = [
  { id: "acoustic_grand_piano", label: "Grand Piano" },
  { id: "electric_piano_1", label: "Electric Piano" },
  { id: "acoustic_guitar_nylon", label: "Guitar" },
  { id: "marimba", label: "Marimba" },
];

export function CreativeStudioPanel({
  activeExperience,
  isStreaming,
  airStrings,
  airScribbles,
  catsCradle,
  xrayMirror,
  onCloseExperience,
  onClearAirStrings,
  onLoadSong,
  onClearSong,
  onToggleScribblePlay,
  onUndoScribble,
  onClearScribble,
  onChangeLoopSeconds,
  onChangeScribbleSound,
  onXRayPreset,
  onXRayLayer,
  onXRayFit,
  onXRayResetFit,
  onXRayRenderMode,
  onXRayBrightness,
  onXRayRealThrough,
  onXRayEdgeFeather,
  onXRayRevealMode,
  onXRayToggleLens,
  onXRayDebugDots,
}: CreativeStudioPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (activeExperience === "none") return null;

  return (
    <div className="mira-vision-lab-card" role="region" aria-label="Interactive Studio Mode Controls">
      {!isStreaming && (
        <p style={{ margin: "0 0 8px", color: "#fbbf24", fontSize: "12px" }}>
          Open the camera to run real-time hand/face tracking for this mode.
        </p>
      )}

      {activeExperience === "air_strings" && (
        <div>
          <div className="mira-lab-head">
            <span>AIR STRINGS · {airStrings?.stringCount ?? 0} strings</span>
            <button type="button" className="mira-drawer-btn" onClick={onCloseExperience}>
              Exit Air Strings
            </button>
          </div>
          <p className="mira-lab-sub">{airStrings?.status}</p>
          <div className="mira-lab-actions">
            <button type="button" className="mira-drawer-btn" onClick={onClearAirStrings}>
              Clear Strings
            </button>
            <button
              type="button"
              className="mira-drawer-btn"
              onClick={() => fileInputRef.current?.click()}
            >
              Load Song
            </button>
            {airStrings?.songName && (
              <button type="button" className="mira-drawer-btn" onClick={onClearSong}>
                Reset Synth ({airStrings.songName})
              </button>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                if (file) onLoadSong(file);
              }}
            />
          </div>
        </div>
      )}

      {activeExperience === "air_scribbles" && (
        <div>
          <div className="mira-lab-head">
            <span>AIR SCRIBBLES · Drawn Note Sequencer</span>
            <button type="button" className="mira-drawer-btn" onClick={onCloseExperience}>
              Exit Air Scribbles
            </button>
          </div>
          <p className="mira-lab-sub">
            {airScribbles?.status ?? "Point with index finger or drag on screen to paint notes."}
          </p>
          <div className="mira-lab-actions" style={{ alignItems: "center" }}>
            <button type="button" className="mira-drawer-btn" onClick={onToggleScribblePlay}>
              {airScribbles?.playing ? "Pause" : "Play"}
            </button>
            <button type="button" className="mira-drawer-btn" onClick={onUndoScribble}>
              Undo
            </button>
            <button type="button" className="mira-drawer-btn" onClick={onClearScribble}>
              Clear
            </button>
            <label style={{ fontSize: "12px", display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span>Loop {airScribbles?.loopSeconds ?? 4}s</span>
              <input
                type="range"
                min={2}
                max={10}
                step={0.5}
                value={airScribbles?.loopSeconds ?? 4}
                onChange={(e) => onChangeLoopSeconds(Number(e.target.value))}
                style={{ width: 90 }}
              />
            </label>
            <label style={{ fontSize: "12px", display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span>Sound</span>
              <select
                value={airScribbles?.sound ?? "acoustic_grand_piano"}
                onChange={(e) => onChangeScribbleSound(e.target.value as AirScribbleSound)}
              >
                {SOUND_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
      )}

      {activeExperience === "cats_cradle" && (
        <div>
          <div className="mira-lab-head">
            <span>
              NEON CAT&apos;S CRADLE · {catsCradle?.handsCount ?? 0}/2 hands
            </span>
            <button type="button" className="mira-drawer-btn" onClick={onCloseExperience}>
              Exit Cat&apos;s Cradle
            </button>
          </div>
          <p className="mira-lab-sub">{catsCradle?.status}</p>
        </div>
      )}

      {activeExperience === "xray_mirror" && xrayMirror && (
        <div>
          <div className="mira-lab-head">
            <span>
              X-RAY MIRROR · {xrayMirror.liveBadge} · {xrayMirror.fps} FPS
            </span>
            <button type="button" className="mira-drawer-btn" onClick={onCloseExperience}>
              Exit X-Ray
            </button>
          </div>
          <p className="mira-lab-sub">{xrayMirror.status}</p>

          {/* Layer Presets + Quick Tools */}
          <div className="mira-lab-actions" style={{ marginBottom: 8 }}>
            {(["skull", "brain", "muscles", "all"] as XRayPreset[]).map((p) => (
              <button
                key={p}
                type="button"
                className={`mira-drawer-btn ${xrayMirror.preset === p ? "active" : ""}`}
                onClick={() => onXRayPreset(p)}
              >
                {p === "all" ? "Everything" : p.charAt(0).toUpperCase() + p.slice(1)}
              </button>
            ))}
            <button
              type="button"
              className={`mira-drawer-btn ${xrayMirror.renderMode === "xray" ? "active" : ""}`}
              onClick={() => onXRayRenderMode("xray")}
            >
              X-Ray Look
            </button>
            <button
              type="button"
              className={`mira-drawer-btn ${xrayMirror.renderMode === "solid" ? "active" : ""}`}
              onClick={() => onXRayRenderMode("solid")}
            >
              Solid Look
            </button>
            <button
              type="button"
              className={`mira-drawer-btn ${xrayMirror.lensOn ? "active" : ""}`}
              onClick={onXRayToggleLens}
              title="Drag circle on video & scroll mouse wheel to resize"
            >
              {xrayMirror.lensOn ? "● Lens ON" : "Lens Inspection"}
            </button>
            <button
              type="button"
              className={`mira-drawer-btn ${xrayMirror.debugDots ? "active" : ""}`}
              onClick={() => onXRayDebugDots(!xrayMirror.debugDots)}
            >
              Tracking Data
            </button>
            <button type="button" className="mira-drawer-btn" onClick={onXRayResetFit}>
              Reset Fit
            </button>
          </div>

          {/* Layer Checkboxes */}
          <div className="mira-lab-actions" style={{ fontSize: "12px", marginBottom: 8 }}>
            {(
              [
                ["skull", "Skull & bones"],
                ["brain", "Brain"],
                ["muscles", "Muscles"],
                ["eyes", "Eyes"],
                ["outline", "Head outline"],
                ["hands", "Hand bones"],
                ["labels", "Labels"],
              ] as Array<[XRayLayerKey, string]>
            ).map(([k, label]) => (
              <label key={k} style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={xrayMirror.layers[k]}
                  onChange={(e) => onXRayLayer(k, e.target.checked)}
                />
                <span>{label}</span>
              </label>
            ))}
          </div>

          {/* Mixed Reality + Head Fit Sliders */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
              gap: "6px 12px",
              fontSize: "11px",
            }}
          >
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Width {xrayMirror.fit.width}%</span>
              <input
                type="range"
                min={70}
                max={130}
                value={xrayMirror.fit.width}
                onChange={(e) => onXRayFit({ width: Number(e.target.value) })}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Height {xrayMirror.fit.height}%</span>
              <input
                type="range"
                min={70}
                max={130}
                value={xrayMirror.fit.height}
                onChange={(e) => onXRayFit({ height: Number(e.target.value) })}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Depth {xrayMirror.fit.depth}%</span>
              <input
                type="range"
                min={65}
                max={145}
                value={xrayMirror.fit.depth}
                onChange={(e) => onXRayFit({ depth: Number(e.target.value) })}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>X {xrayMirror.fit.x}%</span>
              <input
                type="range"
                min={-30}
                max={30}
                value={xrayMirror.fit.x}
                onChange={(e) => onXRayFit({ x: Number(e.target.value) })}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Y {xrayMirror.fit.y}%</span>
              <input
                type="range"
                min={-30}
                max={30}
                value={xrayMirror.fit.y}
                onChange={(e) => onXRayFit({ y: Number(e.target.value) })}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Bright {xrayMirror.brightness}%</span>
              <input
                type="range"
                min={60}
                max={160}
                value={xrayMirror.brightness}
                onChange={(e) => onXRayBrightness(Number(e.target.value))}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Real me {xrayMirror.realThrough}%</span>
              <input
                type="range"
                min={0}
                max={100}
                value={xrayMirror.realThrough}
                onChange={(e) => onXRayRealThrough(Number(e.target.value))}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Feather {xrayMirror.edgeFeather}%</span>
              <input
                type="range"
                min={4}
                max={45}
                value={xrayMirror.edgeFeather}
                onChange={(e) => onXRayEdgeFeather(Number(e.target.value))}
                style={{ width: 85 }}
              />
            </label>
            <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span>Reveal</span>
              <select
                value={xrayMirror.revealMode}
                onChange={(e) => onXRayRevealMode(e.target.value as XRayRevealMode)}
              >
                <option value="whole">Whole head</option>
                <option value="head">Tracked head</option>
                <option value="face">Face detail</option>
              </select>
            </label>
          </div>
        </div>
      )}
    </div>
  );
}
