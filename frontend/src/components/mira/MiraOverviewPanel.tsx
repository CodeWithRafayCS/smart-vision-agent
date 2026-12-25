// Top-left glowing violet filament overview panel: live clock, date, greeting, and JARVIS status.
import { useEffect, useState } from "react";
import type { ReasoningMode } from "../../api/client";

const ACCENT = "#a78bfa";
const FILAMENT = "#ddd6fe";

interface MiraOverviewPanelProps {
  backendOnline: boolean;
  geminiAvailable: boolean;
  geminiModel?: string;
  objectModelName?: string;
  ultralyticsVersion?: string | null;
  isStreaming: boolean;
  voiceEnabled: boolean;
  reasoningMode: ReasoningMode;
  onChangeReasoningMode: (mode: ReasoningMode) => void;
  onToggleVoice: () => void;
  onToggleCamera: () => void;
  onOpenVisionDrawer: () => void;
  onOpenSettings: () => void;
  lastEngineUsed: "local" | "gemini";
  cloudConsent: boolean;
  onToggleCloudConsent: () => void;
}

export function MiraOverviewPanel({
  backendOnline,
  geminiAvailable,
  geminiModel,
  objectModelName,
  ultralyticsVersion,
  isStreaming,
  voiceEnabled,
  reasoningMode,
  onChangeReasoningMode,
  onToggleVoice,
  onToggleCamera,
  onOpenVisionDrawer,
  onOpenSettings,
  lastEngineUsed,
  cloudConsent,
  onToggleCloudConsent,
}: MiraOverviewPanelProps) {
  const [open, setOpen] = useState(false);
  const [now, setNow] = useState<Date>(() => new Date());

  useEffect(() => {
    const id = window.setInterval(() => setNow(new Date()), 30000);
    return () => window.clearInterval(id);
  }, []);

  const FIL = open ? 410 : 310;
  const FIL_CAP = "calc(100vw - 180px)";
  const time = now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  const date = now.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });
  const hr = now.getHours();
  const greet =
    hr < 5 ? "Good night" : hr < 12 ? "Good morning" : hr < 18 ? "Good afternoon" : "Good evening";

  return (
    <div className="mira-overview" style={{ pointerEvents: "none" }}>
      <div
        style={{
          position: "absolute",
          top: 14,
          left: 8,
          width: "min(460px, 90vw)",
          height: 210,
          pointerEvents: "none",
          background: `radial-gradient(ellipse 48% 70% at 44% 0%, ${ACCENT}${open ? "44" : "22"}, ${ACCENT}0a 46%, transparent 72%)`,
          filter: "blur(10px)",
          transition: "all .5s ease",
        }}
      />

      <div
        onClick={() => setOpen((o) => !o)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setOpen((o) => !o);
          }
        }}
        role="button"
        tabIndex={0}
        aria-label="Toggle JARVIS overview panel"
        aria-expanded={open}
        style={{ position: "relative", height: 38, cursor: "pointer", pointerEvents: "auto", userSelect: "none" }}
      >
        <div
          style={{
            position: "absolute",
            top: 14,
            left: 8,
            width: `min(${FIL}px, ${FIL_CAP})`,
            height: 2,
            borderRadius: 2,
            background: FILAMENT,
            boxShadow: `0 0 10px ${ACCENT}, 0 0 26px ${ACCENT}${open ? ", 0 0 54px " + ACCENT : ""}`,
            transition: "all .5s ease",
          }}
        />
        <div
          style={{
            position: "absolute",
            top: 11,
            left: open ? `min(${FIL}px, ${FIL_CAP})` : 6,
            width: 8,
            height: 8,
            borderRadius: "50%",
            background: "#f5f3ff",
            boxShadow: `0 0 10px ${ACCENT}, 0 0 18px ${ACCENT}`,
            transition: "left .5s ease",
            pointerEvents: "none",
          }}
        />
        <span
          style={{
            position: "absolute",
            top: 20,
            left: 10,
            fontFamily: "var(--font-mono)",
            fontSize: 9,
            letterSpacing: "0.34em",
            color: `rgba(221,214,254,${open ? 0.92 : 0.6})`,
            transition: "color .4s",
          }}
        >
          JARVIS · OVERVIEW
        </span>
      </div>

      <div style={{ paddingLeft: 14, paddingTop: 4, width: "fit-content", maxWidth: "calc(100vw - 28px)", pointerEvents: "auto" }}>
        <div style={{ display: "flex", alignItems: "flex-end", gap: 22, flexWrap: "wrap" }}>
          <div>
            <div className="mira-clock-time">{time}</div>
            <div className="mira-clock-date">{date}</div>
          </div>
          <div className="mira-overview-meta">
            <span className={`mira-mini-dot ${backendOnline ? "ok" : "err"}`}>
              {backendOnline ? "ONLINE" : "OFFLINE"}
            </span>
            <span className={`mira-mini-dot ${isStreaming ? "ok" : ""}`}>
              {isStreaming ? "CAM LIVE" : "CAM STANDBY"}
            </span>
            <span className={`mira-mini-dot ${lastEngineUsed === "gemini" ? "gem" : ""}`}>
              {geminiAvailable ? (geminiModel || "GEMINI READY").toUpperCase() : "LOCAL CORE"}
            </span>
            {objectModelName && (
              <span className="mira-mini-dot ok">
                {(objectModelName.split(/[/\\]/).pop() || objectModelName).replace(/\.pt$/i, "").toUpperCase()}
                {ultralyticsVersion ? ` · UL v${ultralyticsVersion}` : ""}
              </span>
            )}
          </div>
        </div>

        <div className="mira-clock-greet">{greet.toUpperCase()}</div>

        {open && (
          <div className="mira-overview-drawer">
            <button type="button" className="mira-tile-btn" onClick={onToggleCamera}>
              <span>{isStreaming ? "Close Camera" : "Open Camera"}</span>
              <span className="mira-tile-tag">{isStreaming ? "LIVE" : "OFF"}</span>
            </button>
            <button type="button" className="mira-tile-btn" onClick={onOpenVisionDrawer}>
              <span>AR Filters · Objects · OCR</span>
              <span className="mira-tile-tag">STUDIO</span>
            </button>
            <button type="button" className="mira-tile-btn" onClick={onToggleVoice}>
              <span>Voice Output</span>
              <span className="mira-tile-tag">{voiceEnabled ? "ON" : "MUTED"}</span>
            </button>
            <div className="mira-mode-tile">
              <span className="mira-tile-sub">BRAIN</span>
              <div className="mira-brain-pills" role="group" aria-label="Select reasoning engine">
                {(["local", "auto", "gemini"] as ReasoningMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`mira-brain-btn ${reasoningMode === m ? "active" : ""}`}
                    aria-pressed={reasoningMode === m}
                    onClick={() => onChangeReasoningMode(m)}
                  >
                    {m.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
            {reasoningMode !== "local" && (
              <label className="mira-consent-row">
                <input
                  type="checkbox"
                  checked={cloudConsent}
                  onChange={onToggleCloudConsent}
                  aria-label="Consent to share minimal visual context with Gemini"
                />
                <span>Share minimal visual labels with Gemini</span>
              </label>
            )}
            <button type="button" className="mira-tile-btn" onClick={onOpenSettings}>
              <span>System Settings</span>
              <span className="mira-tile-tag">⚙</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
