"""Unit tests for Phase 4 AR filters, alpha blending, edge clipping, and smoothing."""

import numpy as np
import pytest

from backend.app.vision.ar_filters.blending import (
    alpha_blend_overlay,
    rotate_and_scale_overlay,
)
from backend.app.vision.ar_filters.geometry import (
    ANCHOR_LEFT_EYE_OUTER,
    ANCHOR_RIGHT_EYE_OUTER,
    EMAFilter,
    OverlayTransformFilter,
    compute_glasses_placement,
)


def test_alpha_blend_overlay_compositing() -> None:
    """Verify 50% opacity alpha blend math matches Section A.3 formula."""
    base = np.zeros((100, 100, 3), dtype=np.uint8)

    # 20x20 overlay: white color [255, 255, 255], 50% alpha (128)
    overlay = np.zeros((20, 20, 4), dtype=np.uint8)
    overlay[:, :, :3] = [255, 255, 255]
    overlay[:, :, 3] = 128

    blended = alpha_blend_overlay(base, overlay, top_left_x=40, top_left_y=40)

    # Center of overlay should be ~128
    assert abs(int(blended[50, 50, 0]) - 128) <= 2
    # Outside overlay remains untouched black (0)
    assert int(blended[10, 10, 0]) == 0


def test_alpha_blend_clips_negative_coordinates_safely() -> None:
    """Verify overlay overlapping top-left frame edge (-10, -10) clips safely with no crash."""
    base = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay = np.full((30, 30, 4), 255, dtype=np.uint8)

    # Top-left is outside frame
    blended = alpha_blend_overlay(base, overlay, top_left_x=-10, top_left_y=-10)

    # Pixels inside [0..20, 0..20] should be blended
    assert blended[5, 5, 0] == 255
    # Pixels beyond 20 are black
    assert blended[25, 25, 0] == 0


def test_alpha_blend_clips_overflow_coordinates_safely() -> None:
    """Verify overlay overlapping bottom-right frame edge clips safely with no crash."""
    base = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay = np.zeros((30, 30, 4), dtype=np.uint8)
    overlay[:, :, :3] = 200
    overlay[:, :, 3] = 255  # Fully opaque

    # Overflows bottom-right (90 + 30 = 120 > 100)
    blended = alpha_blend_overlay(base, overlay, top_left_x=90, top_left_y=90)

    # Bottom-right corner pixel within bounds is blended
    assert blended[95, 95, 0] == 200
    # Top-left corner is unchanged
    assert blended[0, 0, 0] == 0



def test_alpha_blend_completely_out_of_bounds() -> None:
    """Verify overlay completely off-screen returns frame with zero modification and zero errors."""
    base = np.zeros((50, 50, 3), dtype=np.uint8)
    overlay = np.full((20, 20, 4), 255, dtype=np.uint8)

    # Off screen to the right
    blended = alpha_blend_overlay(base, overlay, top_left_x=200, top_left_y=200)
    assert np.all(blended == 0)

    # Off screen to the top-left
    blended = alpha_blend_overlay(base, overlay, top_left_x=-100, top_left_y=-100)
    assert np.all(blended == 0)


def test_rotate_and_scale_overlay_preserves_alpha() -> None:
    """Verify rotate_and_scale_overlay maintains 4-channel BGRA and target dimensions."""
    overlay = np.zeros((50, 100, 4), dtype=np.uint8)
    overlay[:, :, 3] = 255  # fully opaque

    scaled = rotate_and_scale_overlay(overlay, target_width=150, angle_degrees=15.0)
    assert scaled.shape[2] == 4
    assert scaled.shape[1] >= 140  # bounding box accommodated rotation


def test_ema_filter_reduces_jitter() -> None:
    """Verify EMAFilter smooths values according to exponential moving average."""
    filt = EMAFilter(alpha=0.5)
    # First value initializes filter
    assert filt.update(10.0) == 10.0
    # Next value: 0.5 * 20.0 + 0.5 * 10.0 = 15.0
    assert filt.update(20.0) == 15.0
    # Next value: 0.5 * 20.0 + 0.5 * 15.0 = 17.5
    assert filt.update(20.0) == 17.5


def test_compute_glasses_placement() -> None:
    """Verify glasses placement calculates centered position and horizontal angle."""
    landmarks = [[0.5, 0.5] for _ in range(478)]

    # Left eye at x=0.35, y=0.40; Right eye at x=0.65, y=0.40 on 640x480 frame
    landmarks[ANCHOR_LEFT_EYE_OUTER] = [0.35, 0.40]
    landmarks[ANCHOR_RIGHT_EYE_OUTER] = [0.65, 0.40]

    cx, cy, target_w, angle = compute_glasses_placement(
        landmarks, frame_w=640, frame_h=480, scale_multiplier=2.0
    )

    # Center x is midway: 0.50 * 640 = 320
    assert round(cx, 1) == 320.0
    # Center y is 0.40 * 480 = 192
    assert round(cy, 1) == 192.0
    # Eye distance is (0.65 - 0.35) * 640 = 192; scale 2.0 -> target_w = 384
    assert round(target_w, 1) == 384.0
    # Both eyes have same y, so angle is 0 degrees
    assert round(angle, 1) == 0.0


@pytest.mark.integration
def test_face_filter_processor_contract() -> None:
    """Verify FaceFilterProcessor satisfies Section 5.4 start / process / stop contract."""
    import importlib.util
    from pathlib import Path
    from backend.app.utils.timing import ModuleResult

    proto_path = Path(__file__).resolve().parent.parent.parent / "prototypes" / "04_face_filters.py"
    spec = importlib.util.spec_from_file_location("face_proto", proto_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    processor = module.FaceFilterProcessor(active_filter="glasses", fps_window=10, mirror=True)
    assert processor.start() is True

    # Check that assets were loaded
    assert "glasses" in processor.assets
    assert processor.assets["glasses"].shape[2] == 4

    # Process a synthetic blank frame
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_frame, result = processor.process(dummy_frame, frame_id=1, timestamp_s=1.0)

    assert isinstance(result, ModuleResult)
    assert result.frame_id == 1
    assert result.module == "face_ar_filter"
    assert out_frame.shape == (480, 640, 3)

    processor.stop()
    assert processor.is_running is False

