import { useState, useEffect } from "react";
import { HealthResponse } from "../api/client";
import { speechService } from "../vision/speechService";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  devMode: boolean;
  onToggleDevMode: () => void;
  health: HealthResponse | null;
  resolution: { width: number; height: number } | null;
  onChangeResolution: (width: number, height: number) => void;
  mirrorCamera: boolean;
  onToggleMirror: () => void;
  voiceResponses: boolean;
  onToggleVoiceResponses: () => void;
}

export function SettingsModal({
  isOpen,
  onClose,
  devMode,
  onToggleDevMode,
  health,
  resolution,
  onChangeResolution,
  mirrorCamera,
  onToggleMirror,
  voiceResponses,
  onToggleVoiceResponses,
}: SettingsModalProps) {
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoice, setSelectedVoice] = useState<string>("");
  const [handsFree, setHandsFree] = useState<boolean>(false);
  const [speechRate, setSpeechRate] = useState<number>(1.02);

  useEffect(() => {
    if (!isOpen) return;
    setVoices(speechService.getAvailableVoices());
    setSelectedVoice(speechService.getSelectedVoiceURI());
    setHandsFree(speechService.isHandsFree());
    setSpeechRate(speechService.getRate());

    const unsub = speechService.onVoicesChanged((newVoices) => {
      setVoices(newVoices);
    });
    return unsub;
  }, [isOpen]);

  if (!isOpen) return null;

  const handleVoiceChange = (uri: string) => {
    setSelectedVoice(uri);
    speechService.setSelectedVoiceURI(uri);
  };

  const handleHandsFreeToggle = () => {
    const next = !handsFree;
    setHandsFree(next);
    speechService.setHandsFree(next);
  };

  const handleRateChange = (r: number) => {
    setSpeechRate(r);
    speechService.setRate(r);
  };

  const handlePreviewVoice = () => {
    speechService.unlockAudio();
    speechService.speak(
      "Hello! I am Jarvis, your real-time Vision AI assistant. All filters and voice systems are operating normally."
    );
  };

  // Filter voices: show English first, then others
  const englishVoices = voices.filter((v) => v.lang.startsWith("en"));
  const otherVoices = voices.filter((v) => !v.lang.startsWith("en"));

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="settings-modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>⚙️ Application Settings</h3>
          <button type="button" className="close-btn" onClick={onClose}>
            ✕
          </button>
        </div>

        <div className="modal-body">
          {/* Section: Voice & Assistant Controls */}
          <div className="settings-group">
            <h4>Jarvis Voice & Speech Synthesis</h4>

            <div className="setting-row">
              <div>
                <label className="setting-label">Spoken Voice Responses</label>
                <p className="setting-desc">Jarvis speaks replies and filter confirmations aloud</p>
              </div>
              <label className="toggle-switch">
                <input
                  type="checkbox"
                  className="toggle-input"
                  checked={voiceResponses}
                  onChange={onToggleVoiceResponses}
                />
                <span className="toggle-slider" />
              </label>
            </div>

            <div className="setting-row">
              <div>
                <label className="setting-label">Hands-Free Conversation Mode</label>
                <p className="setting-desc">
                  Automatically listens for your voice after Jarvis finishes speaking
                </p>
              </div>
              <label className="toggle-switch">
                <input
                  type="checkbox"
                  className="toggle-input"
                  checked={handsFree}
                  onChange={handleHandsFreeToggle}
                />
                <span className="toggle-slider" />
              </label>
            </div>

            {/* Voice Dropdown */}
            <div className="setting-control-col">
              <label className="setting-label">Voice Selection</label>
              <div className="voice-select-row">
                <select
                  className="jarvis-voice-select"
                  value={selectedVoice}
                  onChange={(e) => handleVoiceChange(e.target.value)}
                >
                  <option value="">Default (Natural AI Choice)</option>
                  {englishVoices.length > 0 && (
                    <optgroup label="English Voices">
                      {englishVoices.map((v) => (
                        <option key={v.voiceURI} value={v.voiceURI}>
                          {v.name} ({v.lang})
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {otherVoices.length > 0 && (
                    <optgroup label="Other Voices">
                      {otherVoices.map((v) => (
                        <option key={v.voiceURI} value={v.voiceURI}>
                          {v.name} ({v.lang})
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                <button
                  type="button"
                  className="btn-preview-voice"
                  onClick={handlePreviewVoice}
                  title="Test selected voice"
                >
                  🔊 Test
                </button>
              </div>
            </div>

            {/* Speech Rate Slider */}
            <div className="setting-control-col">
              <div className="slider-label-row">
                <label className="setting-label">Speech Speed</label>
                <span className="slider-val">{speechRate.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min="0.8"
                max="1.3"
                step="0.05"
                value={speechRate}
                onChange={(e) => handleRateChange(parseFloat(e.target.value))}
                className="setting-range-slider"
              />
            </div>
          </div>

          {/* Section: Display & Experience */}
          <div className="settings-group">
            <h4>Display & Experience</h4>
            <div className="setting-row">
              <div>
                <label className="setting-label">Developer Diagnostics Mode</label>
                <p className="setting-desc">
                  Enables deep technical telemetry drawer (Euler angles, matrices, raw action tools)
                </p>
              </div>
              <label className="toggle-switch">
                <input
                  type="checkbox"
                  className="toggle-input"
                  checked={devMode}
                  onChange={onToggleDevMode}
                />
                <span className="toggle-slider" />
              </label>
            </div>

            <div className="setting-row">
              <div>
                <label className="setting-label">Mirror Camera Feed</label>
                <p className="setting-desc">Flip horizontal for natural selfie reflection</p>
              </div>
              <label className="toggle-switch">
                <input
                  type="checkbox"
                  className="toggle-input"
                  checked={mirrorCamera}
                  onChange={onToggleMirror}
                />
                <span className="toggle-slider" />
              </label>
            </div>
          </div>

          {/* Section: Camera Configuration */}
          <div className="settings-group">
            <h4>Camera Capture Resolution</h4>
            <div className="resolution-select-grid">
              <button
                type="button"
                className={`res-btn ${resolution?.width === 1920 || !resolution ? "active" : ""}`}
                onClick={() => onChangeResolution(1920, 1080)}
              >
                Full HD (1920 × 1080)
              </button>
              <button
                type="button"
                className={`res-btn ${resolution?.width === 1280 ? "active" : ""}`}
                onClick={() => onChangeResolution(1280, 720)}
              >
                HD (1280 × 720)
              </button>
              <button
                type="button"
                className={`res-btn ${resolution?.width === 640 ? "active" : ""}`}
                onClick={() => onChangeResolution(640, 480)}
              >
                Standard (640 × 480)
              </button>
            </div>
          </div>

          {/* Section: Backend & AI Engine Status */}
          <div className="settings-group">
            <h4>Vision AI Engine Status</h4>
            <div className="status-grid">
              <div className="status-card">
                <span className="status-title">Backend API:</span>
                <span className={`status-val ${health?.status === "ok" ? "ok" : "err"}`}>
                  {health?.status === "ok" ? "ONLINE (FastAPI)" : "OFFLINE"}
                </span>
              </div>
              <div className="status-card">
                <span className="status-title">YOLO Object Model:</span>
                <span className={`status-val ${health?.object_model_ready ? "ok" : "err"}`}>
                  {health?.object_model_ready
                    ? `READY (${(health.object_model_name || "yolov8n.pt").split(/[/\\]/).pop()})`
                    : "INITIALIZING"}
                </span>
              </div>
              <div className="status-card">
                <span className="status-title">Cloud Multimodal AI:</span>
                <span className="status-val">
                  {health?.allow_cloud_vision ? "ENABLED (Gemini)" : "LOCAL ONLY"}
                </span>
              </div>
              <div className="status-card">
                <span className="status-title">Privacy Protection:</span>
                <span className="status-val ok">HARD RULE (RAM Only)</span>
              </div>
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-primary" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
