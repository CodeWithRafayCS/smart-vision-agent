import { useState, useRef, useEffect } from "react";
import { speechService } from "../vision/speechService";
import { ApplicationActionPayload } from "../api/client";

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
  isProcessing: boolean;
  voiceEnabled: boolean;
  onToggleVoice: () => void;
  messages: ChatMessageItem[];
  executingStatus?: string | null;
  onOpenSettings?: () => void;
}

export function JarvisPanel({
  onSendCommand,
  onIdentifyObject,
  isProcessing,
  voiceEnabled,
  onToggleVoice,
  messages,
  executingStatus,
  onOpenSettings,
}: JarvisPanelProps) {
  const [inputText, setInputText] = useState("");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [jarvisState, setJarvisState] = useState<JarvisState>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const errorTimeoutRef = useRef<number | null>(null);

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

  // Subscribe to speechService speaking changes
  useEffect(() => {
    const unsub = speechService.addSpeakingListener((isSpeaking) => {
      if (isSpeaking) {
        setJarvisState("speaking");
      } else {
        setJarvisState((prev) => (prev === "speaking" ? "idle" : prev));
        // If hands-free is enabled and we just finished speaking, resume listening!
        if (speechService.isHandsFree() && voiceEnabled) {
          window.setTimeout(() => {
            handleStartListening();
          }, 150);
        }
      }
    });
    return unsub;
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
          {/* Stop Speaking / Interrupt button when speaking */}
          {jarvisState === "speaking" && (
            <button
              type="button"
              className="btn-interrupt"
              onClick={() => speechService.stopSpeaking()}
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

        {/* Thinking Indicator */}
        {(jarvisState === "thinking" || jarvisState === "executing") && (
          <div className="chat-bubble-wrap jarvis">
            <div className="chat-sender-label">JARVIS</div>
            <div className="chat-bubble thinking">
              <span className="dot dot-1" />
              <span className="dot dot-2" />
              <span className="dot dot-3" />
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
