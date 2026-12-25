import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TelemetryPanel } from "../components/TelemetryPanel";
import { AVAILABLE_3D_MODELS } from "../vision/filterCatalog";
import { GESTURE_OK } from "../vision/gestureRules";

describe("TelemetryPanel", () => {
  const baseScores = {
    smile: 0.72,
    mouthOpen: 0.14,
    blinkLeft: 0.05,
    blinkRight: 0.04,
    browRaise: 0.33,
    cheekPuff: 0,
    pucker: 0,
  };

  const baseStates = {
    isSmiling: true,
    isMouthOpen: false,
    isBlinking: false,
    isWinkingLeft: false,
    isWinkingRight: false,
    isBrowRaised: false,
    isCheekPuff: false,
    primaryExpression: "smiling" as const,
  };

  it("renders filters pose telemetry, expression scores, backend health, and tool traces", () => {
    const cowboy = AVAILABLE_3D_MODELS.find((m) => m.id === "cowboy_hat");
    const onRecheck = vi.fn();

    render(
      <TelemetryPanel
        currentMode="filters"
        fps={29.4}
        resolution={{ width: 1920, height: 1080 }}
        landmarksCount={478}
        activeFilter="cowboy_hat"
        active3DModel={cowboy}
        poseTelemetry={{
          isTracking: true,
          pitchDeg: 2,
          yawDeg: -4,
          rollDeg: 1,
          scale: 210,
          fps: 29.4,
          modelReady: true,
          modelLoading: false,
          activeModelId: "cowboy_hat",
          activeModelName: "Cowboy Hat",
          activeAnchor: "head_top",
          trackingSource: "matrix",
        }}
        expressionScores={baseScores}
        expressionStates={baseStates}
        bodyTelemetry={null}
        detectedGesture="None"
        gestureConfidence={0}
        stableGesture="None"
        cooldownProgress={1}
        detectedObjects={[]}
        health={{
          status: "ok",
          service: "Smart Vision Agent API",
          version: "0.1.0",
          object_model_ready: true,
          allow_cloud_vision: false,
        }}
        chatMessages={[
          {
            id: "m1",
            sender: "jarvis",
            text: "Applied.",
            timestamp: "12:00",
            action: {
              tool: "set_filter",
              parameters: { filter_id: "cowboy_hat" },
              confirmed_speech: "Applied.",
            },
          },
        ]}
        backendError={null}
        checking={false}
        onRecheckBackend={onRecheck}
      />
    );

    expect(screen.getByText("29.4")).toBeInTheDocument();
    expect(screen.getByText("1920x1080")).toBeInTheDocument();
    expect(screen.getByText("478 Points")).toBeInTheDocument();
    expect(screen.getByText("LOCKED (Landmarks)")).toBeInTheDocument();
    expect(screen.getByText("72%")).toBeInTheDocument();
    expect(screen.getByText("YOLO Objects:")).toBeInTheDocument();
    expect(screen.getByText("READY (yolov8n.pt)")).toBeInTheDocument();
    expect(screen.getByText("⚡ set_filter")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Recheck Backend/i }));
    expect(onRecheck).toHaveBeenCalledTimes(1);
  });

  it("renders gestures telemetry and backend warning state cleanly", () => {
    render(
      <TelemetryPanel
        currentMode="gestures"
        fps={0}
        resolution={null}
        landmarksCount={21}
        activeFilter="none"
        poseTelemetry={null}
        expressionScores={baseScores}
        expressionStates={baseStates}
        bodyTelemetry={null}
        detectedGesture={GESTURE_OK}
        gestureConfidence={0.93}
        stableGesture={GESTURE_OK}
        cooldownProgress={0.5}
        detectedObjects={[]}
        health={null}
        chatMessages={[]}
        backendError="Connection refused"
        checking={true}
        onRecheckBackend={vi.fn()}
      />
    );

    expect(screen.getByText("OK (Custom Pinch)")).toBeInTheDocument();
    expect(screen.getByText("50%")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Connection refused");
    expect(screen.getByRole("button", { name: /Checking/i })).toBeDisabled();
  });
});
