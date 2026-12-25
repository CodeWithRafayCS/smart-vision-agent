/**
 * Speech Recognition and Text-to-Speech (TTS) Service for Jarvis.
 * Uses native Web Speech API (preferring reliable local OS voices) with an
 * automatic backend WAV TTS fallback (/agent/tts) so Jarvis voice is always audible.
 */

import { isBackendAvailable, synthesizeJarvisVoice } from "../api/client";

export interface SpeechRecognitionHandlers {
  onResult: (transcript: string, isFinal: boolean) => void;
  onError: (error: string) => void;
  onStateChange: (state: "idle" | "listening" | "transcribing" | "speaking") => void;
}

export class SpeechService {
  private recognition: any = null;
  private isListening = false;
  private synth: SpeechSynthesis | null = null;
  private currentUtterance: SpeechSynthesisUtterance | null = null;
  private currentAudio: HTMLAudioElement | null = null;
  private currentAudioUrl: string | null = null;
  private speakTimer: number | null = null;
  private watchdogTimer: number | null = null;
  private speakSeq = 0;
  private pendingBackendTTS = false;

  private speakingListeners: ((speaking: boolean) => void)[] = [];
  private voicesChangedListeners: ((voices: SpeechSynthesisVoice[]) => void)[] = [];

  private availableVoices: SpeechSynthesisVoice[] = [];
  private selectedVoiceURI: string = "";
  private handsFree: boolean = false;
  private volume: number = 1.0;
  private rate: number = 1.02;
  private pitch: number = 1.0;

  private lastDispatchedText: string = "";
  private lastDispatchedTime: number = 0;
  private lastSpokenText: string = "";
  private lastSpokenTime: number = 0;
  private keepaliveTimer: number | null = null;
  private audioUnlocked = false;

  /**
   * Produces a concise spoken summary while keeping full text readable in the chat panel.
   */
  public toSpokenSummary(text: string, maxChars: number = 160): string {
    const cleaned = text.replace(/\s+/g, " ").trim();
    if (cleaned.length <= maxChars) return cleaned;
    const clipped = cleaned.slice(0, maxChars);
    const lastPeriod = Math.max(clipped.lastIndexOf(". "), clipped.lastIndexOf("! "), clipped.lastIndexOf("? "));
    if (lastPeriod >= Math.floor(maxChars * 0.45)) {
      return clipped.slice(0, lastPeriod + 1).trim();
    }
    const lastSpace = clipped.lastIndexOf(" ");
    return `${(lastSpace > 40 ? clipped.slice(0, lastSpace) : clipped).trim()}…`;
  }

  constructor() {
    if (typeof window !== "undefined") {
      try {
        this.selectedVoiceURI = localStorage.getItem("jarvis_voice_uri") || "";
        this.handsFree = localStorage.getItem("jarvis_hands_free") === "true";
        const savedRate = localStorage.getItem("jarvis_voice_rate");
        if (savedRate) this.rate = parseFloat(savedRate);
      } catch {
        // Storage unavailable
      }

      const SpeechRecognition =
        (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

      if (SpeechRecognition) {
        this.recognition = new SpeechRecognition();
        this.recognition.continuous = false;
        this.recognition.interimResults = true;
        this.recognition.lang = "en-US";
        this.recognition.maxAlternatives = 3;
      }

      if ("speechSynthesis" in window) {
        this.synth = window.speechSynthesis;

        const populateVoices = () => {
          if (!this.synth) return;
          const voices = this.synth.getVoices();
          if (voices.length > 0) {
            this.availableVoices = voices;
            this.notifyVoicesChanged(voices);
          }
        };

        populateVoices();
        if (typeof this.synth.onvoiceschanged !== "undefined") {
          this.synth.onvoiceschanged = populateVoices;
        }
      }
    }
  }

  /**
   * Warm up Web Audio context during a user click/keypress so audio playback is unlocked.
   */
  public unlockAudio(): void {
    if (this.audioUnlocked || typeof window === "undefined") return;
    try {
      const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
      if (AudioCtx) {
        const ctx = new AudioCtx();
        if (ctx.state === "suspended") {
          void ctx.resume();
        }
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        gain.gain.value = 0;
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(0);
        osc.stop(0.01);
        this.audioUnlocked = true;
      }
    } catch {
      // Ignore
    }
  }

  public isRecognitionSupported(): boolean {
    return this.recognition !== null;
  }

  public isSynthesisSupported(): boolean {
    return this.synth !== null;
  }

  public getAvailableVoices(): SpeechSynthesisVoice[] {
    if (this.synth) {
      const fresh = this.synth.getVoices();
      if (fresh.length > 0) {
        this.availableVoices = fresh;
      }
    }
    return this.availableVoices;
  }

  public getSelectedVoiceURI(): string {
    return this.selectedVoiceURI;
  }

  public setSelectedVoiceURI(uri: string): void {
    this.selectedVoiceURI = uri;
    try {
      localStorage.setItem("jarvis_voice_uri", uri);
    } catch {
      // Ignore
    }
  }

  public isHandsFree(): boolean {
    return this.handsFree;
  }

  public setHandsFree(enabled: boolean): void {
    this.handsFree = enabled;
    try {
      localStorage.setItem("jarvis_hands_free", enabled ? "true" : "false");
    } catch {
      // Ignore
    }
  }

  public setRate(rate: number): void {
    this.rate = Math.max(0.7, Math.min(1.5, rate));
    try {
      localStorage.setItem("jarvis_voice_rate", String(this.rate));
    } catch {
      // Ignore
    }
  }

  public getRate(): number {
    return this.rate;
  }

  public onVoicesChanged(callback: (voices: SpeechSynthesisVoice[]) => void): () => void {
    this.voicesChangedListeners.push(callback);
    const current = this.getAvailableVoices();
    if (current.length > 0) {
      callback(current);
    }
    return () => {
      this.voicesChangedListeners = this.voicesChangedListeners.filter((l) => l !== callback);
    };
  }

  private notifyVoicesChanged(voices: SpeechSynthesisVoice[]): void {
    for (const l of this.voicesChangedListeners) {
      try {
        l(voices);
      } catch {
        // Ignore
      }
    }
  }

  public startListening(handlers: SpeechRecognitionHandlers): boolean {
    this.unlockAudio();

    if (!this.recognition) {
      handlers.onError("Speech recognition is not supported in this browser. Please type your message.");
      return false;
    }

    this.stopSpeaking();

    if (this.isListening) {
      this.stopListening();
    }

    this.recognition.onstart = () => {
      this.isListening = true;
      handlers.onStateChange("listening");
    };

    this.recognition.onresult = (event: any) => {
      let interimTranscript = "";
      let finalTranscript = "";

      for (let i = event.resultIndex; i < event.results.length; ++i) {
        const item = event.results[i];
        // Pick the highest-confidence alternative returned by Web Speech
        let best = item[0];
        for (let j = 1; j < item.length; j++) {
          if ((item[j].confidence ?? 0) > (best.confidence ?? 0)) {
            best = item[j];
          }
        }
        if (item.isFinal) {
          finalTranscript += best.transcript;
        } else {
          interimTranscript += best.transcript;
        }
      }

      const normalizeTranscript = (raw: string): string =>
        raw
          .trim()
          .replace(/\bknee\s*on\s+skeleton\b/gi, "neon skeleton")
          .replace(/\bneon\s+skel\w*\b/gi, "neon skeleton")
          .replace(/\bmotion\s+cents\b/gi, "motion sense")
          .replace(/\b(?:hair|ear)\s+draw(?:ing)?\b/gi, "air drawing")
          .replace(/\bopen\s+cam\s*era\b/gi, "open camera")
          .replace(/\bblur\s+back\s*ground\b/gi, "blur background")
          .replace(/\bjar\s*vis\b/gi, "jarvis");

      if (finalTranscript.trim()) {
        const cleaned = normalizeTranscript(finalTranscript);
        const now = Date.now();
        if (cleaned === this.lastDispatchedText && now - this.lastDispatchedTime < 1500) {
          return;
        }
        this.lastDispatchedText = cleaned;
        this.lastDispatchedTime = now;
        handlers.onResult(cleaned, true);
      } else if (interimTranscript.trim()) {
        handlers.onStateChange("transcribing");
        handlers.onResult(interimTranscript.trim(), false);
      }
    };

    this.recognition.onerror = (event: any) => {
      this.isListening = false;
      const err = event.error || "Speech recognition error";
      if (err === "no-speech") {
        handlers.onStateChange("idle");
        return;
      }
      if (err === "not-allowed") {
        handlers.onStateChange("idle");
        handlers.onError("Microphone permission denied. Please allow microphone access in your browser.");
        return;
      }
      handlers.onStateChange("idle");
      handlers.onError(`Speech error: ${err}`);
    };

    this.recognition.onend = () => {
      this.isListening = false;
      handlers.onStateChange("idle");
    };

    try {
      this.recognition.start();
      return true;
    } catch (err: any) {
      handlers.onError(err?.message || "Failed to start microphone");
      return false;
    }
  }

  public stopListening(): void {
    if (this.recognition && this.isListening) {
      try {
        this.recognition.stop();
      } catch {
        // Ignore
      }
      this.isListening = false;
    }
  }

  private pickVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
    if (this.selectedVoiceURI) {
      const exact = voices.find((v) => v.voiceURI === this.selectedVoiceURI);
      if (exact) return exact;
    }

    // Prefer reliable local OS voices first (remote Google voices often fail silently on Windows/offline)
    return (
      voices.find(
        (v) =>
          v.localService &&
          v.lang.startsWith("en") &&
          (v.name.includes("Natural") || v.name.includes("Daniel") || v.name.includes("Mark") || v.name.includes("David"))
      ) ||
      voices.find((v) => v.localService && v.lang.startsWith("en")) ||
      voices.find((v) => v.lang.startsWith("en")) ||
      voices[0] ||
      null
    );
  }

  private async playBackendTTS(
    text: string,
    seq: number,
    onStart?: () => void,
    onEnd?: () => void,
    onError?: (err: string) => void
  ): Promise<void> {
    this.pendingBackendTTS = true;
    try {
      const res = await synthesizeJarvisVoice(text, this.rate);
      if (seq !== this.speakSeq || !res.audio_base64) {
        if (seq === this.speakSeq) {
          this.pendingBackendTTS = false;
          onError?.("Backend TTS returned empty audio");
          onEnd?.();
        }
        return;
      }

      const bin = atob(res.audio_base64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: res.mime_type || "audio/wav" });
      const url = URL.createObjectURL(blob);

      if (seq !== this.speakSeq) {
        URL.revokeObjectURL(url);
        return;
      }

      const audio = new Audio(url);
      audio.volume = this.volume;
      this.currentAudio = audio;
      this.currentAudioUrl = url;

      const finish = () => {
        if (seq === this.speakSeq) {
          this.pendingBackendTTS = false;
        }
        if (this.currentAudio === audio) {
          this.currentAudio = null;
        }
        if (this.currentAudioUrl === url) {
          URL.revokeObjectURL(url);
          this.currentAudioUrl = null;
        }
        this.notifySpeaking(false);
        onEnd?.();
      };

      audio.onplay = () => {
        if (seq === this.speakSeq) {
          this.pendingBackendTTS = false;
        }
        this.notifySpeaking(true);
        onStart?.();
      };
      audio.onended = finish;
      audio.onerror = () => {
        finish();
        onError?.("Audio playback failed");
      };

      await audio.play();
    } catch (err: any) {
      if (seq === this.speakSeq) {
        this.pendingBackendTTS = false;
        this.notifySpeaking(false);
        onError?.(err?.message || "TTS fallback failed");
        onEnd?.();
      }
    }
  }

  /**
   * Speaks the response aloud using reliable local browser voice or backend WAV fallback.
   */
  public speak(
    text: string,
    onStart?: () => void,
    onEnd?: () => void,
    onError?: (err: string) => void,
    options?: { force?: boolean; concise?: boolean }
  ): boolean {
    const normalized = text.replace(/\s+/g, " ").trim();
    if (!normalized) {
      onEnd?.();
      return false;
    }

    const useConcise = options?.concise !== false;
    const spokenText = useConcise ? this.toSpokenSummary(normalized) : normalized;
    const now = Date.now();
    // Prevent rapid duplicate spoken playback of identical responses
    if (
      !options?.force &&
      spokenText === this.lastSpokenText &&
      now - this.lastSpokenTime < 1200 &&
      this.isSpeaking()
    ) {
      onEnd?.();
      return false;
    }
    this.lastSpokenText = spokenText;
    this.lastSpokenTime = now;

    this.stopListening();
    const hadActiveSynth = Boolean(this.synth && (this.currentUtterance !== null || this.synth.speaking || this.synth.pending));
    this.stopSpeaking();

    const seq = ++this.speakSeq;

    // Prefer realistic backend ElevenLabs British male voice only when backend is online
    if (isBackendAvailable() && !this.selectedVoiceURI && typeof window !== "undefined") {
      void this.playBackendTTS(spokenText, seq, onStart, onEnd, (err) => {
        if (seq !== this.speakSeq || !this.synth) return;
        console.warn("[SpeechService] Backend TTS unavailable, falling back to browser voice:", err);
        launchNative();
      });
      return true;
    }

    if (!this.synth) {
      if (isBackendAvailable()) {
        void this.playBackendTTS(spokenText, seq, onStart, onEnd, onError);
        return true;
      }
      onEnd?.();
      return false;
    }

    const voices = this.getAvailableVoices();
    const pickedVoice = this.pickVoice(voices);

    // If no local browser voice is available at all and backend is online, use backend TTS
    if (
      isBackendAvailable() &&
      voices.length > 0 &&
      pickedVoice &&
      !pickedVoice.localService &&
      !this.selectedVoiceURI
    ) {
      void this.playBackendTTS(spokenText, seq, onStart, onEnd, onError);
      return true;
    }

    const launchNative = () => {
      if (seq !== this.speakSeq || !this.synth) return;

      try {
        if (this.synth.paused) {
          this.synth.resume();
        }
      } catch {
        // Ignore
      }

      const utterance = new SpeechSynthesisUtterance(spokenText);
      utterance.lang = "en-US";
      utterance.rate = this.rate;
      utterance.pitch = this.pitch;
      utterance.volume = this.volume;

      if (pickedVoice) {
        utterance.voice = pickedVoice;
      }

      let started = false;

      // Watchdog: if Chromium speechSynthesis silently stalls, fall back to backend WAV audio if online
      this.watchdogTimer = window.setTimeout(() => {
        if (!started && seq === this.speakSeq) {
          try {
            this.synth?.cancel();
          } catch {
            // Ignore
          }
          this.currentUtterance = null;
          if (isBackendAvailable()) {
            void this.playBackendTTS(spokenText, seq, onStart, onEnd, onError);
          } else {
            this.notifySpeaking(false);
            onEnd?.();
          }
        }
      }, 750);

      utterance.onstart = () => {
        started = true;
        if (this.watchdogTimer) {
          clearTimeout(this.watchdogTimer);
          this.watchdogTimer = null;
        }
        this.notifySpeaking(true);
        onStart?.();

        if (this.keepaliveTimer) clearInterval(this.keepaliveTimer);
        this.keepaliveTimer = window.setInterval(() => {
          if (this.synth && this.currentUtterance) {
            this.synth.pause();
            this.synth.resume();
          }
        }, 10000);
      };

      const cleanup = () => {
        if (this.watchdogTimer) {
          clearTimeout(this.watchdogTimer);
          this.watchdogTimer = null;
        }
        if (this.keepaliveTimer) {
          clearInterval(this.keepaliveTimer);
          this.keepaliveTimer = null;
        }
        this.currentUtterance = null;
        this.notifySpeaking(false);
      };

      utterance.onend = () => {
        cleanup();
        onEnd?.();
      };

      utterance.onerror = (e) => {
        cleanup();
        if (e.error !== "interrupted" && e.error !== "canceled" && seq === this.speakSeq && isBackendAvailable()) {
          void this.playBackendTTS(text, seq, onStart, onEnd, onError);
        } else {
          onEnd?.();
        }
      };

      this.currentUtterance = utterance;

      try {
        this.synth.speak(utterance);
      } catch {
        cleanup();
        if (isBackendAvailable()) {
          void this.playBackendTTS(text, seq, onStart, onEnd, onError);
        } else {
          onEnd?.();
        }
      }
    };

    // Defer slightly if cancel() was just called so Chromium does not drop the new utterance
    if (hadActiveSynth) {
      this.speakTimer = window.setTimeout(launchNative, 50);
    } else {
      launchNative();
    }

    return true;
  }

  public isSpeaking(): boolean {
    return (
      this.pendingBackendTTS ||
      this.currentAudio !== null ||
      this.currentUtterance !== null ||
      (this.synth !== null && this.synth.speaking)
    );
  }

  public isPendingSpeech(): boolean {
    return this.pendingBackendTTS;
  }

  public addSpeakingListener(listener: (speaking: boolean) => void): () => void {
    this.speakingListeners.push(listener);
    return () => {
      this.speakingListeners = this.speakingListeners.filter((l) => l !== listener);
    };
  }

  private notifySpeaking(isSpeaking: boolean): void {
    for (const listener of this.speakingListeners) {
      try {
        listener(isSpeaking);
      } catch {
        // Ignore
      }
    }
  }

  public stopSpeaking(): void {
    this.speakSeq++;
    this.pendingBackendTTS = false;
    if (this.speakTimer) {
      clearTimeout(this.speakTimer);
      this.speakTimer = null;
    }
    if (this.watchdogTimer) {
      clearTimeout(this.watchdogTimer);
      this.watchdogTimer = null;
    }
    if (this.keepaliveTimer) {
      clearInterval(this.keepaliveTimer);
      this.keepaliveTimer = null;
    }

    let stoppedSomething = false;

    if (this.currentAudio) {
      try {
        this.currentAudio.pause();
        this.currentAudio.currentTime = 0;
      } catch {
        // Ignore
      }
      this.currentAudio = null;
      stoppedSomething = true;
    }
    if (this.currentAudioUrl) {
      URL.revokeObjectURL(this.currentAudioUrl);
      this.currentAudioUrl = null;
    }

    if (this.synth) {
      const wasActive = this.currentUtterance !== null || this.synth.speaking || this.synth.pending;
      if (wasActive) {
        try {
          this.synth.cancel();
        } catch {
          // Ignore
        }
        this.currentUtterance = null;
        stoppedSomething = true;
      }
    }

    if (stoppedSomething) {
      this.notifySpeaking(false);
    }
  }
}

export const speechService = new SpeechService();
