"""Unit tests for Phase 2 FPS moving-average calculation and webcam processor."""

import importlib.util
from pathlib import Path
import numpy as np
from backend.app.utils.timing import ModuleResult, MovingAverageFPS


def _load_webcam_prototype():
    """Dynamically load prototypes/02_webcam.py since filename starts with digits."""
    proto_path = (
        Path(__file__).resolve().parent.parent.parent / "prototypes" / "02_webcam.py"
    )
    spec = importlib.util.spec_from_file_location("webcam_proto", proto_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_moving_average_fps_calculates_expected_rate() -> None:
    """Verify sliding window FPS averages frame intervals accurately."""
    tracker = MovingAverageFPS(window_size=5)

    # First tick has no delta yet, so FPS is 0.0
    assert tracker.tick(now=1.00) == 0.0

    # Simulate 25 FPS (0.04s per frame) across 4 intervals
    assert round(tracker.tick(now=1.04), 1) == 25.0
    assert round(tracker.tick(now=1.08), 1) == 25.0
    assert round(tracker.tick(now=1.12), 1) == 25.0
    assert round(tracker.tick(now=1.16), 1) == 25.0


def test_webcam_preview_processor_mirrors_and_returns_contract() -> None:
    """Verify processor mirrors pixels horizontally and returns ModuleResult."""
    webcam_proto = _load_webcam_prototype()
    processor = webcam_proto.WebcamPreviewProcessor(fps_window=10, mirror=True)
    processor.start()

    # Create a synthetic 480x640 BGR frame with a bright pixel at bottom-left (y=400, x=10)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[400, 10] = [255, 0, 0]

    out_frame, result = processor.process(frame, frame_id=1, timestamp_s=10.0)

    assert isinstance(result, ModuleResult)
    assert result.frame_id == 1
    assert result.module == "webcam_preview"

    # After horizontal flip, x=10 moves to x=(640 - 1 - 10) = 629
    assert int(out_frame[400, 629, 0]) == 255

    processor.stop()
    assert processor.is_running is False
