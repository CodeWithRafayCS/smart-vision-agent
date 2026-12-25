import { describe, expect, it, vi } from "vitest";
import { SpeechService } from "../vision/speechService";

describe("SpeechService Phase 16 voice coordination", () => {
  it("shortens long responses cleanly for concise spoken output", () => {
    const svc = new SpeechService();
    const longText =
      "First sentence summarizes the visible scene clearly. " +
      "Second sentence adds useful context about the layout and lighting. " +
      "Third sentence goes way past the spoken length budget with extra OCR boilerplate text that should stay in chat only and not ramble aloud for twenty seconds.";
    const summary = svc.toSpokenSummary(longText, 120);
    expect(summary.length).toBeLessThanOrEqual(121);
    expect(summary.endsWith(".") || summary.endsWith("…")).toBe(true);
    expect(svc.toSpokenSummary("Short reply.", 120)).toBe("Short reply.");
  });

  it("deduplicates rapid identical utterances while speaking and interrupts cleanly", () => {
    const speakSpy = vi.fn();
    const cancelSpy = vi.fn();
    const fakeSynth = {
      speaking: true,
      pending: false,
      paused: false,
      getVoices: () => [{ voiceURI: "local-en", name: "David", lang: "en-US", localService: true }],
      speak: speakSpy,
      cancel: cancelSpy,
      pause: vi.fn(),
      resume: vi.fn(),
      onvoiceschanged: null,
    };
    const origSynth = Object.getOwnPropertyDescriptor(window, "speechSynthesis");
    const origUtterance = (window as unknown as Record<string, unknown>).SpeechSynthesisUtterance;
    Object.defineProperty(window, "speechSynthesis", { value: fakeSynth, configurable: true });
    (window as unknown as Record<string, unknown>).SpeechSynthesisUtterance = class {
      text: string;
      constructor(t: string) {
        this.text = t;
      }
    };

    try {
      const svc = new SpeechService();
      const first = svc.speak("Hello Jarvis");
      expect(first).toBe(true);

      // Immediate duplicate while speaking is skipped
      const dup = svc.speak("Hello Jarvis");
      expect(dup).toBe(false);

      svc.stopSpeaking();
      expect(cancelSpy).toHaveBeenCalled();
    } finally {
      if (origSynth) {
        Object.defineProperty(window, "speechSynthesis", origSynth);
      }
      (window as unknown as Record<string, unknown>).SpeechSynthesisUtterance = origUtterance;
    }
  });
});
