import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { JarvisPanel } from "../components/JarvisPanel";

vi.mock("../vision/speechService", () => ({
  speechService: {
    unlockAudio: vi.fn(),
    speak: vi.fn(),
    stopSpeaking: vi.fn(),
    startListening: vi.fn().mockReturnValue(true),
    stopListening: vi.fn(),
    isHandsFree: vi.fn().mockReturnValue(false),
    addSpeakingListener: vi.fn().mockReturnValue(() => {}),
  },
}));

describe("JarvisPanel Visual Intelligence Controls", () => {
  it("renders OCR and Scene actions and displays structured OCR/Scene card states", () => {
    const onIdentify = vi.fn().mockResolvedValue(undefined);
    const onReadText = vi.fn().mockResolvedValue(undefined);
    const onAnalyzeScene = vi.fn().mockResolvedValue(undefined);
    const onDismiss = vi.fn();

    render(
      <JarvisPanel
        onSendCommand={vi.fn().mockResolvedValue(undefined)}
        onIdentifyObject={onIdentify}
        onReadText={onReadText}
        onAnalyzeScene={onAnalyzeScene}
        visualInsight={{
          kind: "scene",
          status: "ok",
          title: "Scene Context (2 items)",
          summary: "Detected Bottle and Laptop.",
          extractedText: "SMART VISION",
          spatialRelations: ["Bottle is to the left of Laptop."],
          warnings: ["Lighting is slightly dim."],
          latencyMs: 38,
        }}
        onDismissVisualInsight={onDismiss}
        isProcessing={false}
        voiceEnabled={true}
        onToggleVoice={vi.fn()}
        messages={[]}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: /Read Text/i }));
    fireEvent.click(screen.getByRole("button", { name: /Scene/i }));
    expect(onReadText).toHaveBeenCalledTimes(1);
    expect(onAnalyzeScene).toHaveBeenCalledTimes(1);

    const region = screen.getByRole("region", { name: /Visual Intelligence Result/i });
    expect(region).toHaveTextContent("Scene Context (2 items)");
    expect(region).toHaveTextContent("Detected Bottle and Laptop.");
    expect(region).toHaveTextContent("SMART VISION");
    expect(region).toHaveTextContent("Bottle is to the left of Laptop.");
    expect(region).toHaveTextContent("38ms");

    fireEvent.click(screen.getByRole("button", { name: /Dismiss visual insight/i }));
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it("displays numeric word confidences only when supported and stays honest when unsupported", () => {
    const baseProps = {
      onSendCommand: vi.fn().mockResolvedValue(undefined),
      onIdentifyObject: vi.fn().mockResolvedValue(undefined),
      isProcessing: false,
      voiceEnabled: true,
      onToggleVoice: vi.fn(),
      messages: [],
    };

    const { rerender } = render(
      <JarvisPanel
        {...baseProps}
        visualInsight={{
          kind: "ocr",
          status: "ok",
          title: "Local OCR (tesseract)",
          summary: "Extracted text (tesseract): \"SMART VISION\"",
          extractedText: "SMART VISION",
          ocrEngine: "tesseract",
          confidenceSupported: true,
          averageConfidence: 0.9,
          ocrBlocks: [
            {
              text: "SMART",
              confidence: 0.94,
              box: { x1: 0, y1: 0, x2: 0.5, y2: 0.5, pixel_x1: 0, pixel_y1: 0, pixel_x2: 50, pixel_y2: 20 },
            },
            {
              text: "VISION",
              confidence: 0.86,
              box: { x1: 0.5, y1: 0, x2: 1, y2: 0.5, pixel_x1: 50, pixel_y1: 0, pixel_x2: 100, pixel_y2: 20 },
            },
          ],
        }}
      />
    );

    const confRow = screen.getByLabelText("Word confidence scores");
    expect(confRow).toHaveTextContent("Avg 90%");
    expect(confRow).toHaveTextContent("SMART 94%");
    expect(confRow).toHaveTextContent("VISION 86%");

    rerender(
      <JarvisPanel
        {...baseProps}
        visualInsight={{
          kind: "ocr",
          status: "ok",
          title: "Local OCR (windows_winrt_ocr)",
          summary: "Extracted text: \"SMART VISION\"",
          extractedText: "SMART VISION",
          ocrEngine: "windows_winrt_ocr",
          confidenceSupported: false,
          averageConfidence: null,
          ocrBlocks: [
            {
              text: "SMART",
              confidence: null,
              box: { x1: 0, y1: 0, x2: 0.5, y2: 0.5, pixel_x1: 0, pixel_y1: 0, pixel_x2: 50, pixel_y2: 20 },
            },
          ],
        }}
      />
    );

    expect(screen.queryByLabelText("Word confidence scores")).toBeNull();
    expect(screen.getByText(/Word confidence unavailable for windows_winrt_ocr/i)).toBeInTheDocument();
  });

  it("renders curated Object Intelligence facts with certainty tiers inside the insight card", () => {
    render(
      <JarvisPanel
        onSendCommand={vi.fn().mockResolvedValue(undefined)}
        onIdentifyObject={vi.fn().mockResolvedValue(undefined)}
        isProcessing={false}
        voiceEnabled={true}
        onToggleVoice={vi.fn()}
        messages={[]}
        visualInsight={{
          kind: "object",
          status: "ok",
          title: "Object Intelligence",
          summary: "Detected a Bottle in middle-center (91% confidence).",
          intelligenceItems: [
            {
              label: "bottle",
              display_name: "Bottle",
              category: "drinkware",
              knowledge_known: true,
              known_facts: {
                description: "A narrow-necked container designed to hold liquids.",
                purpose: "Commonly used for storing, carrying, and pouring liquids.",
                characteristics: ["cylindrical body with tapered neck or cap"],
              },
              visual_observation: {
                confidence: 0.91,
                certainty: "high",
                region: "middle-center",
                track_id: 1,
              },
            },
          ],
        }}
      />
    );

    const facts = screen.getByLabelText("Object Knowledge Facts");
    expect(facts).toHaveTextContent("Bottle");
    expect(facts).toHaveTextContent("91% (high)");
    expect(facts).toHaveTextContent("storing, carrying, and pouring liquids");
    expect(facts).toHaveTextContent("cylindrical body with tapered neck or cap");
  });

  it("separates Observed Facts, Inferred Activity, and Temporal Changes cleanly", () => {
    render(
      <JarvisPanel
        onSendCommand={vi.fn().mockResolvedValue(undefined)}
        onIdentifyObject={vi.fn().mockResolvedValue(undefined)}
        isProcessing={false}
        voiceEnabled={true}
        onToggleVoice={vi.fn()}
        messages={[]}
        visualInsight={{
          kind: "scene",
          status: "ok",
          title: "Scene Context (2 items)",
          summary: "Detected Laptop and Keyboard.",
          observedFacts: ["2 object(s) detected • Lighting: normal", "Laptop ×1, Keyboard ×1"],
          activityInference: {
            label: "computer_workstation",
            hypothesis: "Desk or computer work is suggested.",
            evidence_classes: ["laptop", "keyboard"],
            certainty: "inferred_moderate",
            is_inferred: true,
          },
          temporalChanges: {
            has_previous: true,
            changed: true,
            newly_detected: [],
            missing: [],
            repositioned: [],
            unchanged_count: 1,
            uncertain_due_to_camera_motion: false,
            uncertain_count: 0,
            summary: "Newly detected: Bottle (middle-left).",
          },
        }}
      />
    );

    expect(screen.getByLabelText("Observed Scene Facts")).toHaveTextContent("Lighting: normal");
    const inferred = screen.getByLabelText("Inferred Activity");
    expect(inferred).toHaveTextContent("INFERRED");
    expect(inferred).toHaveTextContent("Desk or computer work is suggested.");
    expect(screen.getByLabelText("Temporal Scene Changes")).toHaveTextContent("Newly detected: Bottle");
  });

  it("renders structured Document Intelligence classification, key info, and extracted text cleanly", () => {
    render(
      <JarvisPanel
        onSendCommand={vi.fn().mockResolvedValue(undefined)}
        onIdentifyObject={vi.fn().mockResolvedValue(undefined)}
        isProcessing={false}
        voiceEnabled={true}
        onToggleVoice={vi.fn()}
        messages={[]}
        visualInsight={{
          kind: "ocr",
          status: "ok",
          title: "Document: Receipt / Invoice",
          summary: "Appears to be a Receipt / Invoice.",
          extractedText: "STORE RECEIPT\nTotal: $44.00",
          documentInfo: {
            status: "ok",
            raw_text: "STORE RECEIPT\nTotal: $44.00",
            normalized_text: "STORE RECEIPT\n\nTotal: $44.00",
            lines: [],
            paragraphs: [],
            classification: {
              type: "receipt",
              display_name: "Receipt / Invoice",
              confidence: "high",
              indicators: ["total_amount_present"],
            },
            key_info: {
              headings: ["STORE RECEIPT"],
              dates: ["12/23/2026"],
              amounts: ["$44.00"],
              total_amount: "$44.00",
              emails: [],
              phones: [],
              key_values: [{ label: "Total", value: "$44.00" }],
            },
            summary: "Appears to be a Receipt / Invoice.",
            unreadable_notes: [],
            interpretation_is_inferred: true,
          },
        }}
      />
    );

    const docSection = screen.getByLabelText("Document Intelligence Details");
    expect(docSection).toHaveTextContent("Receipt / Invoice (high)");
    expect(docSection).toHaveTextContent("Total: $44.00");
    expect(docSection).toHaveTextContent("Date: 12/23/2026");
    expect(docSection).toHaveTextContent("Total:");
  });

  it("shows cancel button and multi-step workflow progress caption while executing", () => {
    const onCancel = vi.fn();
    render(
      <JarvisPanel
        onSendCommand={vi.fn().mockResolvedValue(undefined)}
        onIdentifyObject={vi.fn().mockResolvedValue(undefined)}
        onCancel={onCancel}
        isProcessing={true}
        executingStatus="Step 1/2: describe scene..."
        voiceEnabled={true}
        onToggleVoice={vi.fn()}
        messages={[]}
      />
    );

    expect(screen.getAllByText("Step 1/2: describe scene...").length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getByRole("button", { name: /Cancel/i }));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("renders Local/Auto/Gemini selector, privacy consent toggle, active badge, and fallback notice", () => {
    const onChangeReasoningMode = vi.fn();
    const onToggleCloudConsent = vi.fn();

    render(
      <JarvisPanel
        onSendCommand={vi.fn().mockResolvedValue(undefined)}
        onIdentifyObject={vi.fn().mockResolvedValue(undefined)}
        isProcessing={false}
        voiceEnabled={true}
        onToggleVoice={vi.fn()}
        messages={[]}
        reasoningMode="auto"
        onChangeReasoningMode={onChangeReasoningMode}
        cloudConsent={false}
        onToggleCloudConsent={onToggleCloudConsent}
        geminiAvailable={true}
        lastEngineUsed="local"
        cloudNotice="Gemini rate limit reached; fell back to local JARVIS."
      />
    );

    expect(screen.getByLabelText("Active processing engine")).toHaveTextContent("LOCAL / HYBRID");
    expect(screen.getByText(/fell back to local JARVIS/i)).toBeInTheDocument();

    const consentCheckbox = screen.getByLabelText(
      "Consent to share minimal visual context with Gemini"
    ) as HTMLInputElement;
    expect(consentCheckbox.checked).toBe(false);
    fireEvent.click(consentCheckbox);
    expect(onToggleCloudConsent).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Local" }));
    expect(onChangeReasoningMode).toHaveBeenCalledWith("local");
    fireEvent.click(screen.getByRole("button", { name: "Gemini" }));
    expect(onChangeReasoningMode).toHaveBeenCalledWith("gemini");
  });
});
