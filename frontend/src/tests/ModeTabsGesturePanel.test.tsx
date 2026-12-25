import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ModeTabs } from "../components/ModeTabs";
import { DEFAULT_GESTURE_MAPPINGS, GESTURE_PEACE, SAFE_GESTURE_ACTIONS } from "../vision/gestureRules";

describe("ModeTabs Gesture Control Panel", () => {
  it("renders toggle, live status, ignored feedback, allowlisted mappings, and reset control", () => {
    const onToggleGestureControl = vi.fn();
    const onChangeGestureMapping = vi.fn();
    const onResetGestureMappings = vi.fn();
    const onChangeGestureMinConfidence = vi.fn();

    render(
      <ModeTabs
        currentMode="gestures"
        onSelectMode={vi.fn()}
        activeFilter="none"
        onSelectFilter={vi.fn()}
        gestureControlEnabled={false}
        onToggleGestureControl={onToggleGestureControl}
        detectedGesture={GESTURE_PEACE}
        gestureConfidence={0.52}
        detectedHandedness="Left"
        stableGesture="None"
        lastTriggeredAction="Switch Next Filter"
        gestureIgnoredReason="low_confidence"
        gestureIgnoredMessage="Ignored: confidence 52% below 65% threshold."
        gestureMappings={DEFAULT_GESTURE_MAPPINGS}
        onChangeGestureMapping={onChangeGestureMapping}
        onResetGestureMappings={onResetGestureMappings}
        gestureMinConfidence={0.65}
        onChangeGestureMinConfidence={onChangeGestureMinConfidence}
      />
    );

    const panel = screen.getByRole("region", { name: "Gesture Control Panel" });
    expect(panel).toBeInTheDocument();
    expect(screen.getByText("DISABLED")).toBeInTheDocument();
    expect(screen.getByText("Ignored: confidence 52% below 65% threshold.")).toBeInTheDocument();
    expect(screen.getByText("Left")).toBeInTheDocument();
    expect(screen.getByText("52%")).toBeInTheDocument();
    expect(screen.getByText(/Last Action:/i).closest(".gesture-metric-chip")).toHaveTextContent(
      "Last Action: Switch Next Filter"
    );

    fireEvent.click(screen.getByRole("button", { name: /Gesture Control: OFF/i }));
    expect(onToggleGestureControl).toHaveBeenCalledTimes(1);

    const peaceSelect = screen.getByLabelText("Action for Peace") as HTMLSelectElement;
    expect(peaceSelect.options).toHaveLength(SAFE_GESTURE_ACTIONS.length);
    fireEvent.change(peaceSelect, { target: { value: "scroll_down" } });
    expect(onChangeGestureMapping).toHaveBeenCalledWith(GESTURE_PEACE, "scroll_down");

    fireEvent.click(screen.getByRole("button", { name: /Reset Mappings/i }));
    expect(onResetGestureMappings).toHaveBeenCalledTimes(1);
  });
});
