// Bottom HUD status bar with live equalizer, animated thinking indicator,
// and streaming word-by-word subtitle reveal so JARVIS feels alive.
import { useEffect, useState } from "react";
import { LiveWaveform } from "./LiveWaveform";
import type { HudState } from "./MiraField";

const VIO = "#c084fc";
const VIO_BRIGHT = "#ede9fe";

interface MiraStatusBarProps {
  state: HudState;
  subtitle?: string | null;
  hint?: string;
  compact?: boolean;
}

export function MiraStatusBar({
  state = "idle",
  subtitle,
  hint = "TAP THE ORB & SPEAK — SAY \"OPEN CAMERA\" ANYTIME",
  compact = false,
}: MiraStatusBarProps) {
  const [revealed, setRevealed] = useState<string>(subtitle || "");

  // Smooth word-by-word reveal when JARVIS speaks so captions feel alive and spoken
  useEffect(() => {
    const full = subtitle || "";
    if (!full) {
      setRevealed("");
      return;
    }
    if (state !== "speaking") {
      setRevealed(full);
      return;
    }
    const words = full.split(/\s+/);
    if (words.length <= 2) {
      setRevealed(full);
      return;
    }
    let idx = 1;
    setRevealed(words[0]);
    const id = window.setInterval(() => {
      idx += 1;
      setRevealed(words.slice(0, idx).join(" "));
      if (idx >= words.length) {
        window.clearInterval(id);
      }
    }, 95);
    return () => window.clearInterval(id);
  }, [state, subtitle]);

  const W = 420;
  const H = 122;
  const cx = W / 2;
  const cy = 44;
  const isActive = state !== "idle";
  const label =
    state === "listening"
      ? "LISTENING"
      : state === "speaking"
      ? "SPEAKING"
      : state === "thinking"
      ? "THINKING"
      : "STANDBY";

  const showSubtitle = state === "thinking" || Boolean(revealed);

  return (
    <div className={`mira-status ${compact ? "compact" : ""}`}>
      {showSubtitle && (
        <div
          className={`mira-subtitle-pill ${state === "thinking" ? "is-thinking" : ""} ${state === "speaking" ? "is-speaking" : ""}`}
          role="status"
          aria-live="polite"
        >
          {state === "thinking" ? (
            <span className="mira-thinking-row">
              <span className="mira-think-dot" />
              <span className="mira-think-dot" />
              <span className="mira-think-dot" />
              <span>{subtitle || "Thinking…"}</span>
            </span>
          ) : (
            revealed
          )}
        </div>
      )}
      <svg
        className="orb-status-bar"
        width={compact ? 260 : W}
        height={compact ? 74 : H}
        viewBox={`0 0 ${W} ${H}`}
        fill="none"
      >
        <defs>
          <filter id="sbBlur" x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur stdDeviation="4" result="b" />
            <feMerge>
              <feMergeNode in="b" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <line
          x1={cx - 150}
          y1={cy}
          x2={cx - 28}
          y2={cy}
          stroke={VIO}
          strokeWidth="1"
          opacity={isActive ? 0.5 : 0.18}
          strokeDasharray="4 3"
        />
        <line
          x1={cx + 28}
          y1={cy}
          x2={cx + 150}
          y2={cy}
          stroke={VIO}
          strokeWidth="1"
          opacity={isActive ? 0.5 : 0.18}
          strokeDasharray="4 3"
        />

        <LiveWaveform state={state} cx={cx} cy={cy} width={170} color={VIO} />

        <circle
          cx={cx}
          cy={cy}
          r={20}
          stroke={VIO}
          strokeWidth="1.5"
          strokeOpacity="0.7"
          fill="#030200"
          filter="url(#sbBlur)"
          className="orb-center-ring"
        />
        <circle
          cx={cx}
          cy={cy}
          r={6}
          fill={VIO_BRIGHT}
          opacity="0.95"
          className="orb-center"
          style={{ filter: `drop-shadow(0 0 10px ${VIO})` }}
        />

        <text
          x={cx}
          y={cy + 44}
          textAnchor="middle"
          fill={VIO}
          fontSize="13"
          fontFamily="'Share Tech Mono', monospace"
          letterSpacing="0.4em"
          opacity="0.82"
        >
          {label}
        </text>

        {[0, 1, 2].map((i) => (
          <circle
            key={i}
            cx={cx + (i - 1) * 12}
            cy={cy + 60}
            r={2.5}
            fill={VIO}
            className={`orb-dot-blink blink-${i}`}
          />
        ))}

        {!isActive && !compact && (
          <text
            x={cx}
            y={cy + 76}
            textAnchor="middle"
            fill={VIO}
            fontSize="9"
            fontFamily="'Share Tech Mono', monospace"
            letterSpacing="0.14em"
            opacity="0.42"
          >
            {hint}
          </text>
        )}
      </svg>
    </div>
  );
}
