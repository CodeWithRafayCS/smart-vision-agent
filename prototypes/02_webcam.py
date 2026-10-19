"""
Phase 2 Prototype — Webcam Capture (prototypes/02_webcam.py)

Goal:
- Open webcam at index 0 (configurable via CLI flags), read frames in a loop,
  and keep camera acquisition separate from frame processing.
- Mirror frames horizontally for a natural selfie view.
- Measure and draw moving-average FPS + an explicit CAMERA ACTIVE indicator.
- Exit cleanly when 'q' or 'Q' is pressed, releasing the camera and closing windows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Tuple

import cv2
import numpy as np

# Add project root to sys.path so prototypes can import shared utils from backend/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.utils.timing import ModuleResult, MovingAverageFPS


class WebcamStream:
    """
    Handles camera acquisition only (start / read / stop).
    Keeping camera I/O separate from vision processing makes it easy to swap
    between a live webcam, a test video, or synthetic frames.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    def start(self) -> bool:
        """Open the webcam and request the target resolution."""
        # On Windows (win32), CAP_DSHOW starts the webcam much faster than default MSMF
        # and prevents frozen background camera processes on exit.
        if sys.platform == "win32":
            self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.camera_index)
        else:
            self._cap = cv2.VideoCapture(self.camera_index)

        if not self._cap or not self._cap.isOpened():
            return False

        # Request 640x480 by default for fast CPU real-time processing (Section 1.2 & 8)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        return True

    def read(self) -> Tuple[bool, np.ndarray | None]:
        """Read a single BGR frame from the open camera."""
        if self._cap is None or not self._cap.isOpened():
            return False, None
        success, frame = self._cap.read()
        if not success or frame is None:
            return False, None
        return True, frame

    def stop(self) -> None:
        """Release the camera hardware so the webcam indicator light turns off."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class WebcamPreviewProcessor:
    """
    Follows the Section 5.4 replaceable module contract (start / process / stop).
    In Phase 2, it mirrors the frame, updates the moving-average FPS, and draws
    the HUD overlay without storing any frames to disk.
    """

    MODULE_NAME = "webcam_preview"

    def __init__(self, fps_window: int = 30, mirror: bool = True) -> None:
        self.mirror = mirror
        self.fps_tracker = MovingAverageFPS(window_size=fps_window)
        self.is_running = False

    def start(self) -> None:
        """Initialize or reset module state before the frame loop begins."""
        self.fps_tracker.reset()
        self.is_running = True

    def process(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        timestamp_s: float,
    ) -> Tuple[np.ndarray, ModuleResult]:
        """
        Process one frame:
        1. Mirror horizontally once for a natural selfie view (Section 5.3).
        2. Update moving-average FPS.
        3. Draw clean HUD status overlays.
        """
        t0 = time.perf_counter()

        # 1. Mirror horizontally (flipCode=1 flips left-to-right)
        output = cv2.flip(frame_bgr, 1) if self.mirror else frame_bgr.copy()

        # 2. Update moving-average FPS using the frame timestamp
        current_fps = self.fps_tracker.tick(now=timestamp_s)

        # 3. Draw dark top banner (#111827 -> BGR (39, 24, 17)) for readable text
        h, w = output.shape[:2]
        cv2.rectangle(output, (0, 0), (w, 42), (39, 24, 17), thickness=-1)

        # Green active dot + explicit privacy/stop indicator (Hard Rule)
        cv2.circle(output, (20, 21), 6, (74, 163, 22), thickness=-1)
        cv2.putText(
            output,
            "CAMERA: ACTIVE (No frames stored) | Press 'Q' to Stop",
            (36, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (251, 250, 249),
            1,
            cv2.LINE_AA,
        )

        # Unobtrusive FPS counter in top-right corner
        fps_text = f"FPS: {current_fps:4.1f}"
        cv2.putText(
            output,
            fps_text,
            (max(w - 115, 10), 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (248, 189, 56),
            2,
            cv2.LINE_AA,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = ModuleResult(
            frame_id=frame_id,
            module=self.MODULE_NAME,
            detections=[{"fps": round(current_fps, 1), "resolution": f"{w}x{h}"}],
            latency_ms=latency_ms,
        )
        return output, result

    def stop(self) -> None:
        """Reset state on shutdown."""
        self.is_running = False
        self.fps_tracker.reset()


def parse_args() -> argparse.Namespace:
    """Parse command-line options for camera index and resolution."""
    parser = argparse.ArgumentParser(
        description="Phase 2 Prototype: Webcam capture with moving-average FPS."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0; try 1 if external USB camera).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Requested capture width in pixels (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Requested capture height in pixels (default: 480).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie mirroring.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the live webcam loop and exit cleanly when Q is pressed."""
    args = parse_args()
    window_title = "Smart Vision Agent - Phase 2 Webcam (Press Q to Stop)"

    stream = WebcamStream(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
    )
    processor = WebcamPreviewProcessor(fps_window=30, mirror=not args.no_mirror)

    print(
        f"[Phase 2] Opening camera index {args.camera_index} "
        f"at {args.width}x{args.height}..."
    )
    if not stream.start():
        print(
            f"[ERROR] Could not open camera at index {args.camera_index}. "
            "Close Zoom/Teams or try --camera-index 1.",
            file=sys.stderr,
        )
        return 1

    processor.start()
    frame_id = 0
    print("[Phase 2] Camera active. Press 'q' or 'Q' inside the video window to exit.")

    try:
        while True:
            ok, frame_bgr = stream.read()
            if not ok or frame_bgr is None:
                print("[WARNING] Frame read failed or stream ended. Exiting loop.")
                break

            frame_id += 1
            timestamp_s = time.perf_counter()

            # Process frame (mirror + moving-average FPS + HUD overlay)
            display_frame, _ = processor.process(
                frame_bgr=frame_bgr,
                frame_id=frame_id,
                timestamp_s=timestamp_s,
            )

            cv2.imshow(window_title, display_frame)

            # Wait 1 ms for key press; mask with 0xFF for cross-platform key codes
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q', 'Q', or ESC
                print("[Phase 2] Stop requested by user. Releasing camera...")
                break
    finally:
        # Always release camera and close GUI windows even if an exception occurs
        processor.stop()
        stream.stop()
        cv2.destroyAllWindows()
        print("[Phase 2] Camera released and all windows closed cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
