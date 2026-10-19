"""
Phase 3 Prototype — Hand Tracking and Five Gestures (prototypes/03_hands_gestures.py)

Goal & Milestone:
- Use MediaPipe Tasks Hand Landmarker / Gesture Recognizer in video mode with strictly increasing timestamps.
- Recognize 5 canonical gestures: Thumbs Up, Open Palm, Peace (Victory), OK (custom rule), Fist.
- The custom OK rule computes thumb-to-index distance normalized by palm width (< 0.12)
  and checks that middle, ring, and pinky fingertips sit above their PIP middle joints.
- Enforce 5-of-7 frames stability and 500-800ms action cooldown.
- Trigger visible actions on gesture transitions.
- Exit cleanly when 'q' or 'Q' is pressed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Add project root to sys.path so prototypes can import backend modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options

from backend.app.utils.timing import ModuleResult, MovingAverageFPS
from backend.app.vision.gestures.rules import (
    ALL_GESTURES,
    GESTURE_ACTIONS,
    GESTURE_FIST,
    GESTURE_NONE,
    GESTURE_OK,
    GESTURE_OPEN_PALM,
    GESTURE_PEACE,
    GESTURE_THUMBS_UP,
    INDEX_MCP,
    INDEX_TIP,
    PINKY_MCP,
    THUMB_TIP,
    classify_geometric_gesture,
    dist_2d,
    evaluate_custom_ok,
)
from backend.app.vision.gestures.stability import (
    GestureActionTrigger,
    GestureStabilityTracker,
)

# Standard MediaPipe 21 Hand Connections
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm knuckles
    (5, 9), (9, 13), (13, 17),
]

# Mapping built-in MediaPipe categories to canonical names
BUILTIN_MAP = {
    "Thumb_Up": GESTURE_THUMBS_UP,
    "Victory": GESTURE_PEACE,
    "Open_Palm": GESTURE_OPEN_PALM,
    "Closed_Fist": GESTURE_FIST,
}


class HandSkeletonDrawer:
    """Renders 21 landmarks, skeleton lines, and OK gesture indicators."""

    @staticmethod
    def draw(
        img: np.ndarray,
        landmarks: List[Any],
        is_ok: bool = False,
        circle_ratio: Optional[float] = None,
    ) -> None:
        h, w = img.shape[:2]
        pixel_points = []
        for lm in landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            pixel_points.append((px, py))

        # 1. Draw skeleton connection bones
        for start_idx, end_idx in HAND_CONNECTIONS:
            pt1 = pixel_points[start_idx]
            pt2 = pixel_points[end_idx]
            cv2.line(img, pt1, pt2, (40, 200, 100), 2, cv2.LINE_AA)

        # 2. Draw landmarks
        for i, (px, py) in enumerate(pixel_points):
            if i in (4, 8, 12, 16, 20):  # Fingertips
                cv2.circle(img, (px, py), 6, (0, 215, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 7, (0, 120, 255), 1, cv2.LINE_AA)
            elif i in (5, 17):  # Knuckles used for palm width
                cv2.circle(img, (px, py), 5, (255, 100, 0), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)

        # 3. Highlight OK circle between thumb tip (4) and index tip (8)
        p_thumb = pixel_points[THUMB_TIP]
        p_index = pixel_points[INDEX_TIP]
        mid_x = (p_thumb[0] + p_index[0]) // 2
        mid_y = (p_thumb[1] + p_index[1]) // 2

        if is_ok:
            cv2.line(img, p_thumb, p_index, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.circle(img, (mid_x, mid_y), 14, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(
                img,
                "OK PINCH",
                (mid_x + 16, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        elif circle_ratio is not None and circle_ratio < 0.25:
            # Show circle proximity even when preparing OK
            cv2.line(img, p_thumb, p_index, (0, 215, 255), 1, cv2.LINE_AA)


class HandGestureProcessor:
    """
    Follows Section 5.4 module contract (start / process / stop).
    Encapsulates MediaPipe Tasks GestureRecognizer + custom OK rule
    + 5-of-7 frames stability + action transition cooldown.
    """

    MODULE_NAME = "hand_gesture_detector"

    def __init__(
        self,
        model_path: Optional[Path] = None,
        ok_threshold: float = 0.12,
        fps_window: int = 30,
        mirror: bool = True,
    ) -> None:
        self.ok_threshold = ok_threshold
        self.mirror = mirror
        self.fps_tracker = MovingAverageFPS(window_size=fps_window)
        self.stability_tracker = GestureStabilityTracker(window_size=7, min_hits=5)
        self.action_trigger = GestureActionTrigger(cooldown_seconds=0.65)

        self.model_path = model_path or (PROJECT_ROOT / "models" / "gesture_recognizer.task")
        self.recognizer: Optional[vision.GestureRecognizer] = None
        self.is_running = False
        self.active_action_toast: str = ""
        self.toast_until: float = 0.0

    def start(self) -> bool:
        """Initialize MediaPipe GestureRecognizer task."""
        self.fps_tracker.reset()
        self.stability_tracker.reset()
        self.action_trigger.reset()

        if self.model_path.exists():
            try:
                options = vision.GestureRecognizerOptions(
                    base_options=base_options.BaseOptions(
                        model_asset_path=str(self.model_path.resolve())
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.recognizer = vision.GestureRecognizer.create_from_options(options)
                print(f"[Phase 3] MediaPipe Tasks GestureRecognizer loaded from {self.model_path.name}")
            except Exception as e:
                print(f"[WARNING] Failed to initialize MediaPipe task: {e}. Falling back to geometric rules.")
                self.recognizer = None
        else:
            print(f"[INFO] Task model not found at {self.model_path}. Using pure geometric rules.")
            self.recognizer = None

        self.is_running = True
        return True

    def process(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        timestamp_s: float,
    ) -> Tuple[np.ndarray, ModuleResult]:
        """
        Process single frame:
        1. Mirror horizontally once.
        2. Detect hand landmarks via MediaPipe Tasks.
        3. Classify with custom OK rule + built-in categories / geometric fallback.
        4. Stabilize over 5 of last 7 frames.
        5. Trigger actions on transitions with 650ms cooldown.
        6. Render landmarks, HUD, and action banner.
        """
        t0 = time.perf_counter()

        # 1. Mirror horizontally (flipCode=1)
        output = cv2.flip(frame_bgr, 1) if self.mirror else frame_bgr.copy()
        h, w = output.shape[:2]

        current_fps = self.fps_tracker.tick(now=timestamp_s)

        raw_gesture = GESTURE_NONE
        raw_confidence = 0.0
        detected_hands = 0
        landmarks_list: List[Any] = []
        is_custom_ok = False
        circle_ratio: Optional[float] = None

        # 2. Run MediaPipe Gesture Recognizer in VIDEO mode
        if self.recognizer is not None:
            rgb_frame = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(1, int(timestamp_s * 1000))

            try:
                recognition_result = self.recognizer.recognize_for_video(mp_image, timestamp_ms)
                detected_hands = len(recognition_result.hand_landmarks)

                if detected_hands > 0:
                    landmarks_list = recognition_result.hand_landmarks[0]
                    # Evaluate custom OK rule first (Hard Rule: OK is custom rule, not built-in)
                    is_ok, ok_conf, ok_debug = evaluate_custom_ok(
                        landmarks_list, ok_threshold=self.ok_threshold
                    )
                    circle_ratio = ok_debug.get("circle_ratio")

                    if is_ok:
                        raw_gesture = GESTURE_OK
                        raw_confidence = ok_conf
                        is_custom_ok = True
                    else:
                        # Check built-in categories
                        if recognition_result.gestures and recognition_result.gestures[0]:
                            top_cat = recognition_result.gestures[0][0]
                            mapped_name = BUILTIN_MAP.get(top_cat.category_name)
                            if mapped_name:
                                raw_gesture = mapped_name
                                raw_confidence = top_cat.score
                            else:
                                # Fall back to pure geometric classification
                                raw_gesture, raw_confidence = classify_geometric_gesture(
                                    landmarks_list, ok_threshold=self.ok_threshold
                                )
                        else:
                            raw_gesture, raw_confidence = classify_geometric_gesture(
                                landmarks_list, ok_threshold=self.ok_threshold
                            )
            except Exception as e:
                print(f"[WARNING] Recognition error on frame {frame_id}: {e}")

        # 3. Draw landmarks if detected
        if landmarks_list:
            HandSkeletonDrawer.draw(
                output,
                landmarks_list,
                is_ok=is_custom_ok,
                circle_ratio=circle_ratio,
            )

        # 4. Stability filtering: Confident in 5 of last 7 frames
        stable_gesture = self.stability_tracker.update(raw_gesture)

        # 5. Action trigger on transition with cooldown
        triggered_action, cooldown_progress = self.action_trigger.process_gesture(
            stable_gesture, now=timestamp_s
        )

        if triggered_action:
            self.active_action_toast = f"ACTION: {triggered_action}"
            self.toast_until = timestamp_s + 1.2

        # 6. Draw HUD overlays
        # Top banner (#111827)
        cv2.rectangle(output, (0, 0), (w, 42), (39, 24, 17), thickness=-1)
        cv2.circle(output, (20, 21), 6, (74, 163, 22), thickness=-1)
        cv2.putText(
            output,
            "CAMERA: ACTIVE (No frames stored) | Press 'Q' to Stop",
            (36, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (251, 250, 249),
            1,
            cv2.LINE_AA,
        )

        # FPS counter top right
        fps_text = f"FPS: {current_fps:4.1f}"
        cv2.putText(
            output,
            fps_text,
            (max(w - 115, 10), 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (248, 189, 56),
            2,
            cv2.LINE_AA,
        )

        # Left Gesture Info Box
        card_y = 52
        cv2.rectangle(output, (10, card_y), (250, card_y + 68), (39, 24, 17), thickness=-1)
        cv2.rectangle(output, (10, card_y), (250, card_y + 68), (75, 85, 99), thickness=1)

        gesture_color = (74, 163, 22) if stable_gesture != GESTURE_NONE else (156, 163, 175)
        display_name = stable_gesture if stable_gesture != GESTURE_NONE else "No Gesture"
        if stable_gesture == GESTURE_OK:
            display_name = "OK (Custom Rule)"

        cv2.putText(
            output,
            f"Gesture: {display_name}",
            (20, card_y + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            gesture_color,
            2,
            cv2.LINE_AA,
        )

        # Confidence bar
        conf_pct = int(raw_confidence * 100)
        cv2.putText(
            output,
            f"Stability: {'LOCKED' if stable_gesture != GESTURE_NONE else 'SEARCHING'} ({conf_pct}%)",
            (20, card_y + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (209, 213, 219),
            1,
            cv2.LINE_AA,
        )

        # Action banner at bottom
        bar_y = h - 45
        cv2.rectangle(output, (0, bar_y), (w, h), (39, 24, 17), thickness=-1)

        # Cooldown progress indicator line
        cooldown_w = int(w * cooldown_progress)
        cooldown_color = (74, 163, 22) if cooldown_progress >= 1.0 else (59, 130, 246)
        cv2.rectangle(output, (0, bar_y), (cooldown_w, bar_y + 3), cooldown_color, thickness=-1)

        action_text = (
            self.active_action_toast
            if (timestamp_s < self.toast_until and self.active_action_toast)
            else f"Ready | Show: Palm, Peace, Fist, Thumbs Up, OK"
        )
        action_text_color = (255, 255, 255) if "ACTION" not in action_text else (0, 255, 128)

        cv2.putText(
            output,
            action_text,
            (20, bar_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            action_text_color,
            1,
            cv2.LINE_AA,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        detections = []
        if stable_gesture != GESTURE_NONE:
            detections.append({
                "gesture": stable_gesture,
                "confidence": round(raw_confidence, 2),
                "action": GESTURE_ACTIONS.get(stable_gesture, "None"),
            })

        result = ModuleResult(
            frame_id=frame_id,
            module=self.MODULE_NAME,
            detections=detections,
            latency_ms=latency_ms,
        )

        return output, result

    def stop(self) -> None:
        """Release MediaPipe resources cleanly."""
        self.is_running = False
        if self.recognizer is not None:
            try:
                self.recognizer.close()
            except Exception:
                pass
            self.recognizer = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3 Prototype: MediaPipe Hand Tracking and 5 Gestures with Custom OK Rule."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Capture width (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Capture height (default: 480).",
    )
    parser.add_argument(
        "--ok-threshold",
        type=float,
        default=0.12,
        help="Custom OK circle threshold normalized by palm width (default: 0.12).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie mirroring.",
    )
    return parser.parse_args()


def _load_webcam_stream():
    import importlib.util
    proto_path = PROJECT_ROOT / "prototypes" / "02_webcam.py"
    spec = importlib.util.spec_from_file_location("webcam_proto", proto_path)
    if spec and spec.loader:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.WebcamStream
    raise ImportError("Could not load WebcamStream from prototypes/02_webcam.py")


def main() -> int:
    args = parse_args()
    WebcamStream = _load_webcam_stream()

    window_title = "Smart Vision Agent - Phase 3 Hand Gestures (Press Q to Stop)"


    stream = WebcamStream(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
    )
    processor = HandGestureProcessor(
        ok_threshold=args.ok_threshold,
        fps_window=30,
        mirror=not args.no_mirror,
    )

    print(f"[Phase 3] Opening camera index {args.camera_index} at {args.width}x{args.height}...")
    if not stream.start():
        print(
            f"[ERROR] Could not open camera {args.camera_index}. Close other camera apps.",
            file=sys.stderr,
        )
        return 1

    processor.start()
    frame_id = 0
    print("[Phase 3] Camera active. Show your hand. Press 'q' or 'Q' to exit.")

    try:
        while True:
            ok, frame_bgr = stream.read()
            if not ok or frame_bgr is None:
                print("[WARNING] Frame read failed or stream disconnected. Exiting loop.")
                break

            frame_id += 1
            timestamp_s = time.perf_counter()

            display_frame, _ = processor.process(
                frame_bgr=frame_bgr,
                frame_id=frame_id,
                timestamp_s=timestamp_s,
            )

            cv2.imshow(window_title, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("[Phase 3] Stop requested by user. Cleaning up...")
                break
    finally:
        processor.stop()
        stream.stop()
        cv2.destroyAllWindows()
        print("[Phase 3] Camera and MediaPipe resources released cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
