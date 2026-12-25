import { useState, useRef, useEffect } from "react";
import { speechService } from "../vision/speechService";
import { ApplicationActionPayload, ReasoningMode } from "../api/client";
import type { VisualInsightState } from "../hooks/useJarvisAssistant";

export interface ChatMessageItem {
  id: string;
  sender: "user" | "jarvis";
  text: string;
  timestamp: string;
  action?: ApplicationActionPayload | null;
}

export type JarvisState =
  | "idle"
  | "listening"
  | "transcribing"
  | "thinking"
  | "executing"
  | "speaking"
  | "error";

interface JarvisPanelProps {
  onSendCommand: (text: string) => Promise<string | void>;
  onIdentifyObject: () => Promise<void>;
  onReadText?: () => Promise<void>;
  onAnalyzeScene?: () => Promise<void>;
  onCancel?: () => void;
  visualInsight?: VisualInsightState;
  onDismissVisualInsight?: () => void;
  isProcessing: boolean;
  voiceEnabled: boolean;
  onToggleVoice: () => void;
  messages: ChatMessageItem[];
  executingStatus?: string | null;
  onOpenSettings?: () => void;
  reasoningMode?: ReasoningMode;
  onChangeReasoningMode?: (mode: ReasoningMode) => void;
  cloudConsent?: boolean;
  onToggleCloudConsent?: () => void;
  geminiAvailable?: boolean;
  lastEngineUsed?: "local" | "gemini";
  cloudNotice?: string | null;
}

export function JarvisPanel({
  onSendCommand,
  onIdentifyObject,
  onReadText,
  onAnalyzeScene,
  onCancel,
  visualInsight,
  onDismissVisualInsight,
  isProcessing,
  voiceEnabled,
  onToggleVoice,
  messages,
  executingStatus,
  onOpenSettings,
  reasoningMode = "local",
  onChangeReasoningMode,
  cloudConsent = false,
  onToggleCloudConsent,
  geminiAvailable = false,
  lastEngineUsed = "local",
  cloudNotice = null,
}: JarvisPanelProps) {
  const [inputText, setInputText] = useState("");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [jarvisState, setJarvisState] = useState<JarvisState>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const errorTimeoutRef = useRef<number | null>(null);
  const handsFreeTimerRef = useRef<number | null>(null);

  // Auto-scroll conversation to bottom
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, liveTranscript, executingStatus]);

  // Sync external processing / executing state into state machine
  useEffect(() => {
    if (executingStatus) {
      setJarvisState("executing");
    } else if (isProcessing) {
      setJarvisState("thinking");
    } else if (jarvisState === "thinking" || jarvisState === "executing") {
      setJarvisState("idle");
    }
  }, [isProcessing, executingStatus]);

  // Subscribe to speechService speaking changes with safe timer cleanup
  useEffect(() => {
    const unsub = speechService.addSpeakingListener((isSpeaking) => {
      if (isSpeaking) {
        if (handsFreeTimerRef.current !== null) {
          clearTimeout(handsFreeTimerRef.current);
          handsFreeTimerRef.current = null;
        }
        setJarvisState("speaking");
      } else {
        setJarvisState((prev) => (prev === "speaking" ? "idle" : prev));
        if (speechService.isHandsFree() && voiceEnabled) {
          if (handsFreeTimerRef.current !== null) {
            clearTimeout(handsFreeTimerRef.current);
          }
          handsFreeTimerRef.current = window.setTimeout(() => {
            handsFreeTimerRef.current = null;
            handleStartListening();
          }, 150);
        }
      }
    });
    return () => {
      unsub();
      if (handsFreeTimerRef.current !== null) {
        clearTimeout(handsFreeTimerRef.current);
        handsFreeTimerRef.current = null;
      }
      if (errorTimeoutRef.current !== null) {
        clearTimeout(errorTimeoutRef.current);
        errorTimeoutRef.current = null;
      }
    };
  }, [voiceEnabled]);

  const triggerError = (msg: string) => {
    setErrorMessage(msg);
    setJarvisState("error");
    if (errorTimeoutRef.current) clearTimeout(errorTimeoutRef.current);
    errorTimeoutRef.current = window.setTimeout(() => {
      setErrorMessage(null);
      setJarvisState("idle");
    }, 4000);
  };

  const handleSend = async (textToSend?: string) => {
    speechService.unlockAudio();
    const text = (textToSend || inputText).trim();
    if (!text || isProcessing) return;

    setInputText("");
    setLiveTranscript("");
    setJarvisState("thinking");

    try {
      await onSendCommand(text);
    } catch (err: any) {
      triggerError(err?.message || "Failed to contact Jarvis");
    }
  };

  const handleStartListening = () => {
    setErrorMessage(null);
    setLiveTranscript("");

    const ok = speechService.startListening({
      onStateChange: (st) => {
        if (st === "listening") {
          setJarvisState("listening");
        } else if (st === "transcribing") {
          setJarvisState("transcribing");
        } else if (st === "idle") {
          setJarvisState((prev) => (prev === "listening" || prev === "transcribing" ? "idle" : prev));
        }
      },
      onResult: (transcript, isFinal) => {
        if (isFinal) {
          setLiveTranscript(transcript);
          setJarvisState("thinking");
          void handleSend(transcript);
          speechService.stopListening();
        } else {
          setLiveTranscript(transcript);
          setJarvisState("transcribing");
        }
      },
      onError: (err) => {
        triggerError(err);
      },
    });

    if (!ok) {
      triggerError("Microphone not available");
    }
  };

  const handleMicClick = () => {
    if (jarvisState === "listening" || jarvisState === "transcribing") {
      speechService.stopListening();
      setJarvisState("idle");
      setLiveTranscript("");
    } else if (jarvisState === "speaking") {
      // User clicked mic while speaking: interrupt speech immediately
      speechService.stopSpeaking();
      setJarvisState("idle");
    } else {
      handleStartListening();
    }
  };

  // State label mapping
  const getStateLabel = () => {
    switch (jarvisState) {
      case "listening":
        return "Listening to you...";
      case "transcribing":
        return liveTranscript ? `Hearing: "${liveTranscript}"` : "Transcribing...";
      case "thinking":
        return "Thinking...";
      case "executing":
        return executingStatus || "Applying change...";
      case "speaking":
        return "Speaking response...";
      case "error":
        return errorMessage || "Notice";
      case "idle":
      default:
        return "Ready";
    }
  };

  return (
    <div className="jarvis-assistant-panel" aria-label="Jarvis AI Assistant">
      {/* Sleek Minimalist Header */}
      <div className="jarvis-header">
        <div className="jarvis-title-group">
          {/* Core Orb with State Glow */}
          <div className={`jarvis-core-orb ${jarvisState}`}>
            <span className="core-dot" />
          </div>
          <div>
            <div className="jarvis-name-row">
              <h3 className="jarvis-name">JARVIS</h3>
              {speechService.isHandsFree() && (
                <span className="badge-hands-free" title="Hands-free conversation mode is active">
                  HANDS-FREE
                </span>
              )}
            </div>
            <span className="jarvis-status-sub">{getStateLabel()}</span>
          </div>
        </div>

        {/* Action Controls */}
        <div className="jarvis-header-actions">
          {/* Cancel in-flight request / multi-step workflow */}
          {onCancel && (jarvisState === "thinking" || jarvisState === "executing") && (
            <button
              type="button"
              className="btn-interrupt"
              onClick={() => {
                onCancel();
                setJarvisState("idle");
              }}
              title="Cancel current request"
            >
              ✕ Cancel
            </button>
          )}

          {/* Stop Speaking / Interrupt button when speaking */}
          {jarvisState === "speaking" && (
            <button
              type="button"
              className="btn-interrupt"
              onClick={() => {
                if (handsFreeTimerRef.current !== null) {
                  clearTimeout(handsFreeTimerRef.current);
                  handsFreeTimerRef.current = null;
                }
                speechService.stopSpeaking();
              }}
              title="Interrupt speech"
            >
              ⏹ Stop
            </button>
          )}

          {/* Voice Output Toggle */}
          <button
            type="button"
            className={`btn-icon-toggle ${voiceEnabled ? "active" : ""}`}
            onClick={onToggleVoice}
            title={voiceEnabled ? "Spoken responses: ON" : "Spoken responses: MUTED"}
          >
            {voiceEnabled ? "🔊" : "🔇"}
          </button>

          {/* Settings Shortcut */}
          {onOpenSettings && (
            <button
              type="button"
              className="btn-icon-toggle"
              onClick={onOpenSettings}
              title="Assistant & Voice Settings"
            >
              ⚙
            </button>
          )}
        </div>
      </div>

      {/* Compact Hybrid Reasoning Mode & Privacy Bar */}
      {onChangeReasoningMode && (
        <div className="jarvis-mode-bar" role="region" aria-label="JARVIS Reasoning Mode">
          <div className="reasoning-mode-group" role="group" aria-label="Select reasoning engine">
            {(["local", "auto", "gemini"] as ReasoningMode[]).map((mode) => (
              <button
                key={mode}
                type="button"
                className={`reasoning-mode-btn ${reasoningMode === mode ? "active" : ""}`}
                aria-pressed={reasoningMode === mode}
                onClick={() => onChangeReasoningMode(mode)}
              >
                {mode === "local" ? "Local" : mode === "auto" ? "Auto" : "Gemini"}
              </button>
            ))}
          </div>

          <span
            className={`engine-status-pill ${lastEngineUsed === "gemini" ? "engine-gemini" : "engine-local"}`}
            aria-label="Active processing engine"
          >
            {lastEngineUsed === "gemini"
              ? "GEMINI"
              : reasoningMode === "local"
              ? "LOCAL ONLY"
              : geminiAvailable
              ? "LOCAL / HYBRID"
              : "LOCAL (CLOUD OFF)"}
          </span>

          {reasoningMode !== "local" && onToggleCloudConsent && (
            <label
              className="cloud-consent-toggle"
              title="Text-only by default. Enable to share minimal object or document labels with Gemini. Camera frames are never uploaded."
            >
              <input
                type="checkbox"
                checked={cloudConsent}
                onChange={onToggleCloudConsent}
                aria-label="Consent to share minimal visual context with Gemini"
              />
              <span>Share context</span>
            </label>
          )}
        </div>
      )}

      {cloudNotice && (
        <div className="jarvis-cloud-notice" role="status" aria-live="polite">
          {cloudNotice}
        </div>
      )}

      {/* Voice Waveform Activity Indicator */}
      {(jarvisState === "listening" || jarvisState === "transcribing" || jarvisState === "speaking") && (
        <div className={`voice-activity-bar ${jarvisState}`}>
          <div className="voice-waveform">
            <span className="bar bar-1" />
            <span className="bar bar-2" />
            <span className="bar bar-3" />
            <span className="bar bar-4" />
            <span className="bar bar-5" />
          </div>
          <span className="waveform-caption">
            {jarvisState === "speaking" ? "Speaking response" : liveTranscript || "Listening..."}
          </span>
        </div>
      )}

      {/* Quick Conversational Prompts */}
      <div className="jarvis-quick-chips">
        <button
          type="button"
          className="quick-chip highlight"
          onClick={() => void onIdentifyObject()}
          disabled={isProcessing}
        >
          🔍 Identify Object
        </button>
        {onReadText && (
          <button
            type="button"
            className="quick-chip highlight"
            onClick={() => void onReadText()}
            disabled={isProcessing}
          >
            📝 Read Text
          </button>
        )}
        {onAnalyzeScene && (
          <button
            type="button"
            className="quick-chip highlight"
            onClick={() => void onAnalyzeScene()}
            disabled={isProcessing}
          >
            🧠 Scene
          </button>
        )}
        <button
          type="button"
          className="quick-chip"
          onClick={() => void handleSend("Glasses")}
          disabled={isProcessing}
        >
          🕶️ Glasses
        </button>
        <button
          type="button"
          className="quick-chip"
          onClick={() => void handleSend("Cowboy hat")}
          disabled={isProcessing}
        >
          🤠 Hat
        </button>
        <button
          type="button"
          className="quick-chip"
          onClick={() => void handleSend("Mustache")}
          disabled={isProcessing}
        >
          👨 Mustache
        </button>
        <button
          type="button"
          className="quick-chip"
          onClick={() => void handleSend("Wings")}
          disabled={isProcessing}
        >
          🪽 Wings
        </button>
        <button
          type="button"
          className="quick-chip clear"
          onClick={() => void handleSend("Take it off")}
          disabled={isProcessing}
        >
          ✕ Remove
        </button>
      </div>

      {/* Structured Visual Intelligence Card (OCR / Scene / Object Results) */}
      {visualInsight && visualInsight.status !== "idle" && (
        <div
          className={`visual-insight-card status-${visualInsight.status}`}
          role="region"
          aria-label="Visual Intelligence Result"
        >
          <div className="visual-insight-header">
            <span className="visual-insight-title">{visualInsight.title}</span>
            <div className="visual-insight-meta">
              {typeof visualInsight.latencyMs === "number" && (
                <span className="visual-insight-latency">{visualInsight.latencyMs}ms</span>
              )}
              <span className={`visual-insight-badge badge-${visualInsight.status}`}>
                {visualInsight.status.toUpperCase()}
              </span>
              {onDismissVisualInsight && (
                <button
                  type="button"
                  className="visual-insight-close"
                  onClick={onDismissVisualInsight}
                  aria-label="Dismiss visual insight"
                >
                  ✕
                </button>
              )}
            </div>
          </div>

          <p className="visual-insight-summary">{visualInsight.summary}</p>

          {visualInsight.documentInfo && visualInsight.documentInfo.status === "ok" && (
            <div className="scene-section" aria-label="Document Intelligence Details">
              <span className="scene-section-label">
                Document Type <span className="inferred-tag">INFERRED</span>
              </span>
              <div className="visual-insight-relations">
                <span className="visual-relation-pill fact-pill">
                  {visualInsight.documentInfo.classification.display_name} ({visualInsight.documentInfo.classification.confidence})
                </span>
                {visualInsight.documentInfo.key_info.total_amount && (
                  <span className="visual-relation-pill">
                    Total: {visualInsight.documentInfo.key_info.total_amount}
                  </span>
                )}
                {visualInsight.documentInfo.key_info.dates.slice(0, 3).map((dt, idx) => (
                  <span key={`dt-${idx}`} className="visual-relation-pill">
                    Date: {dt}
                  </span>
                ))}
                {visualInsight.documentInfo.key_info.emails.slice(0, 2).map((em, idx) => (
                  <span key={`em-${idx}`} className="visual-relation-pill">
                    {em}
                  </span>
                ))}
                {visualInsight.documentInfo.key_info.phones.slice(0, 2).map((ph, idx) => (
                  <span key={`ph-${idx}`} className="visual-relation-pill">
                    {ph}
                  </span>
                ))}
              </div>
              {visualInsight.documentInfo.key_info.key_values.length > 0 && (
                <div className="doc-kv-list">
                  {visualInsight.documentInfo.key_info.key_values.slice(0, 5).map((kv, idx) => (
                    <span key={`kv-${idx}`} className="doc-kv-row">
                      <strong>{kv.label}:</strong> {kv.value}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {visualInsight.extractedText && (
            <>
              <pre className="visual-insight-ocr-text">{visualInsight.extractedText}</pre>
              {visualInsight.confidenceSupported &&
              visualInsight.ocrBlocks &&
              visualInsight.ocrBlocks.some((b) => typeof b.confidence === "number") ? (
                <div className="ocr-confidence-row" aria-label="Word confidence scores">
                  {typeof visualInsight.averageConfidence === "number" && (
                    <span className="ocr-conf-chip avg">
                      Avg {Math.round(visualInsight.averageConfidence * 100)}%
                    </span>
                  )}
                  {visualInsight.ocrBlocks
                    .filter((b) => typeof b.confidence === "number")
                    .slice(0, 6)
                    .map((b, idx) => (
                      <span key={`${b.text}-${idx}`} className="ocr-conf-chip">
                        {b.text} {Math.round((b.confidence as number) * 100)}%
                      </span>
                    ))}
                </div>
              ) : visualInsight.confidenceSupported === false ? (
                <span className="ocr-conf-note">
                  Word confidence unavailable for {visualInsight.ocrEngine || "this OCR engine"}
                </span>
              ) : null}
            </>
          )}

          {visualInsight.intelligenceItems && visualInsight.intelligenceItems.length > 0 && (
            <div className="object-intelligence-list" aria-label="Object Knowledge Facts">
              {visualInsight.intelligenceItems.slice(0, 3).map((item, idx) => (
                <div key={`${item.label}-${idx}`} className="object-intelligence-item">
                  <div className="object-intel-head">
                    <strong>{item.display_name}</strong>
                    <span className={`visual-relation-pill certainty-${item.visual_observation.certainty}`}>
                      {item.visual_observation.region || "in view"}
                      {item.visual_observation.confidence !== null
                        ? ` • ${Math.round(item.visual_observation.confidence * 100)}% (${item.visual_observation.certainty})`
                        : ""}
                    </span>
                  </div>
                  <p className="object-intel-purpose">{item.known_facts.purpose}</p>
                  {item.known_facts.characteristics.length > 0 && (
                    <p className="object-intel-traits">
                      Traits: {item.known_facts.characteristics.join(", ")}
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}

          {visualInsight.observedFacts && visualInsight.observedFacts.length > 0 && (
            <div className="scene-section" aria-label="Observed Scene Facts">
              <span className="scene-section-label">Observed Facts</span>
              <div className="visual-insight-relations">
                {visualInsight.observedFacts.map((fact, idx) => (
                  <span key={idx} className="visual-relation-pill fact-pill">
                    {fact}
                  </span>
                ))}
              </div>
            </div>
          )}

          {visualInsight.activityInference && (
            <div className="scene-section" aria-label="Inferred Activity">
              <span className="scene-section-label">
                Interpretation <span className="inferred-tag">INFERRED</span>
              </span>
              <p className="object-intel-purpose">{visualInsight.activityInference.hypothesis}</p>
            </div>
          )}

          {visualInsight.temporalChanges && (
            <div className="scene-section" aria-label="Temporal Scene Changes">
              <span className="scene-section-label">Temporal Changes</span>
              <p className="object-intel-purpose">{visualInsight.temporalChanges.summary}</p>
            </div>
          )}

          {visualInsight.spatialRelations && visualInsight.spatialRelations.length > 0 && (
            <div className="visual-insight-relations">
              {visualInsight.spatialRelations.slice(0, 3).map((rel, idx) => (
                <span key={idx} className="visual-relation-pill">
                  {rel}
                </span>
              ))}
            </div>
          )}

          {visualInsight.warnings && visualInsight.warnings.length > 0 && (
            <p className="visual-insight-warning">{visualInsight.warnings.join(" ")}</p>
          )}
        </div>
      )}

      {/* Natural Conversation Stream */}
      <div className="jarvis-chat-stream">
        {messages.map((m) => (
          <div key={m.id} className={`chat-bubble-wrap ${m.sender}`}>
            <div className="chat-sender-label">
              {m.sender === "jarvis" ? "JARVIS" : "YOU"}
            </div>
            <div className="chat-bubble">
              <p className="bubble-text">{m.text}</p>
            </div>
          </div>
        ))}

        {/* Live Transcribing Bubble */}
        {jarvisState === "transcribing" && liveTranscript && (
          <div className="chat-bubble-wrap user transcribing">
            <div className="chat-sender-label">YOU (Speaking...)</div>
            <div className="chat-bubble">
              <p className="bubble-text italic">{liveTranscript}...</p>
            </div>
          </div>
        )}

        {/* Thinking / Multi-Step Progress Indicator */}
        {(jarvisState === "thinking" || jarvisState === "executing") && (
          <div className="chat-bubble-wrap jarvis">
            <div className="chat-sender-label">JARVIS</div>
            <div className="chat-bubble thinking">
              <span className="dot dot-1" />
              <span className="dot dot-2" />
              <span className="dot dot-3" />
              {executingStatus && (
                <span className="workflow-progress-caption">{executingStatus}</span>
              )}
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Error Banner */}
      {errorMessage && (
        <div className="jarvis-error-banner" role="alert">
          {errorMessage}
        </div>
      )}

      {/* Minimalist Input Bar */}
      <form
        className="jarvis-input-bar"
        onSubmit={(e) => {
          e.preventDefault();
          void handleSend();
        }}
      >
        <button
          type="button"
          className={`mic-button ${
            jarvisState === "listening" || jarvisState === "transcribing"
              ? "listening"
              : jarvisState === "speaking"
              ? "speaking"
              : ""
          }`}
          onClick={handleMicClick}
          title={
            jarvisState === "listening" || jarvisState === "transcribing"
              ? "Stop listening"
              : jarvisState === "speaking"
              ? "Click to interrupt speech"
              : "Click to speak with Jarvis"
          }
        >
          {jarvisState === "speaking" ? "⏹" : "🎙"}
        </button>

        <input
          type="text"
          className="jarvis-text-input"
          placeholder={
            jarvisState === "listening"
              ? "Listening to you speak..."
              : jarvisState === "speaking"
              ? "Jarvis is speaking..."
              : "Ask Jarvis or give a voice command..."
          }
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          disabled={isProcessing}
        />

        <button
          type="submit"
          className="send-button"
          disabled={!inputText.trim() || isProcessing}
          title="Send command"
        >
          ➤
        </button>
      </form>
    </div>
  );
}
