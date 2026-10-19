"""
Phase 4 Prototype — Face Tracking and AR Filters (prototypes/04_face_filters.py)

Goal & Milestone:
- Use MediaPipe Tasks Face Landmarker in video mode to extract dense 478 landmarks.
- Render AR overlays (sunglasses, hat, mustache) using Section A.3 alpha blending.
- Follow head scale (inter-ocular distance) and rotation (eye baseline tilt).
- Apply Exponential Moving Average (EMA) smoothing to eliminate jitter.
- Clip overlapping pixels so the filter never crashes at frame edges.
- Switch filters via keyboard keys [1, 2, 3, C] or clear.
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
from backend.app.vision.ar_filters.blending import (
    alpha_blend_overlay,
    rotate_and_scale_overlay,
)
from backend.app.vision.ar_filters.geometry import (
    ANCHOR_CHIN,
    ANCHOR_FOREHEAD_TOP,
    ANCHOR_LEFT_EYE_CENTER,
    ANCHOR_LEFT_EYE_OUTER,
    ANCHOR_NOSE_TIP,
    ANCHOR_PHILTRUM,
    ANCHOR_RIGHT_EYE_CENTER,
    ANCHOR_RIGHT_EYE_OUTER,
    OverlayTransformFilter,
    compute_glasses_placement,
    compute_hat_placement,
    compute_mustache_placement,
    get_pt,
)

FILTER_NONE = "none"
FILTER_GLASSES = "glasses"
FILTER_HAT = "hat"
FILTER_MUSTACHE = "mustache"

KEY_ANCHORS = [
    ANCHOR_NOSE_TIP,
    ANCHOR_FOREHEAD_TOP,
    ANCHOR_CHIN,
    ANCHOR_PHILTRUM,
    ANCHOR_LEFT_EYE_OUTER,
    ANCHOR_LEFT_EYE_CENTER,
    ANCHOR_RIGHT_EYE_OUTER,
    ANCHOR_RIGHT_EYE_CENTER,
]


class FaceFilterProcessor:
    """
    Follows the Section 5.4 module contract (start / process / stop).
    Runs MediaPipe Tasks Face Landmarker, computes geometry, applies EMA smoothing,
    and alpha-blends the active transparent AR accessory.
    """

    MODULE_NAME = "face_ar_filter"

    def __init__(
        self,
        model_path: Optional[Path] = None,
        active_filter: str = FILTER_GLASSES,
        fps_window: int = 30,
        mirror: bool = True,
        show_mesh: bool = False,
    ) -> None:
        self.mirror = mirror
        self.show_mesh = show_mesh
        self.active_filter = active_filter

        self.fps_tracker = MovingAverageFPS(window_size=fps_window)
        self.transform_filter = OverlayTransformFilter(alpha=0.45)

        self.model_path = model_path or (PROJECT_ROOT / "models" / "face_landmarker.task")
        self.landmarker: Optional[vision.FaceLandmarker] = None
        self.is_running = False

        # Cache transparent overlay assets once (Section 4 Rule 2)
        self.assets: Dict[str, np.ndarray] = {}

    def _load_assets(self) -> None:
        """Load transparent PNG filter assets from assets/filters/."""
        filters_dir = PROJECT_ROOT / "assets" / "filters"

        for filter_name in (FILTER_GLASSES, FILTER_HAT, FILTER_MUSTACHE):
            file_path = filters_dir / f"{filter_name}.png"
            if file_path.exists():
                img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
                if img is not None and img.shape[2] == 4:
                    self.assets[filter_name] = img
                    print(f"[Phase 4] Loaded AR asset: {file_path.name} {img.shape[:2]}")
                else:
                    print(f"[WARNING] Asset {file_path.name} is missing an alpha channel.")
            else:
                print(f"[WARNING] Asset {file_path} not found.")

    def start(self) -> bool:
        """Initialize Face Landmarker and load cached assets."""
        self.fps_tracker.reset()
        self.transform_filter.reset()
        self._load_assets()

        if self.model_path.exists():
            try:
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options.BaseOptions(
                        model_asset_path=str(self.model_path.resolve())
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.landmarker = vision.FaceLandmarker.create_from_options(options)
                print(f"[Phase 4] MediaPipe FaceLandmarker loaded from {self.model_path.name}")
            except Exception as e:
                print(f"[ERROR] Failed to initialize FaceLandmarker: {e}", file=sys.stderr)
                return False
        else:
            print(f"[ERROR] Model file not found at {self.model_path}", file=sys.stderr)
            return False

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
        2. Detect 478 face landmarks.
        3. Compute placement, smooth coordinates, rotate/scale PNG, and alpha blend.
        4. Render HUD overlay.
        """
        t0 = time.perf_counter()

        # 1. Mirror horizontally once (Section 5.3)
        output = cv2.flip(frame_bgr, 1) if self.mirror else frame_bgr.copy()
        h, w = output.shape[:2]

        current_fps = self.fps_tracker.tick(now=timestamp_s)
        face_detected = False
        landmarks_count = 0
        detections = []

        if self.landmarker is not None:
            rgb_frame = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(1, int(timestamp_s * 1000))

            try:
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
                if result.face_landmarks and len(result.face_landmarks) > 0:
                    face_detected = True
                    lms = result.face_landmarks[0]
                    landmarks_count = len(lms)

                    # Draw key anchor points if mesh toggle is on
                    if self.show_mesh:
                        for anchor_idx in KEY_ANCHORS:
                            px, py = get_pt(lms[anchor_idx], w, h)
                            cv2.circle(output, (int(px), int(py)), 3, (0, 255, 255), -1, cv2.LINE_AA)

                    # Compute overlay placement based on active filter
                    if self.active_filter != FILTER_NONE and self.active_filter in self.assets:
                        raw_asset = self.assets[self.active_filter]

                        if self.active_filter == FILTER_GLASSES:
                            cx, cy, target_w, angle = compute_glasses_placement(lms, w, h)
                        elif self.active_filter == FILTER_HAT:
                            cx, cy, target_w, angle = compute_hat_placement(lms, w, h)
                        elif self.active_filter == FILTER_MUSTACHE:
                            cx, cy, target_w, angle = compute_mustache_placement(lms, w, h)
                        else:
                            cx, cy, target_w, angle = 0, 0, 0, 0

                        if target_w > 10:
                            # Smooth coordinates with EMA filter to eliminate jitter (Step 8)
                            s_cx, s_cy, s_w, s_angle = self.transform_filter.smooth(
                                cx, cy, target_w, angle
                            )

                            # Scale and rotate asset while preserving alpha channel
                            transformed_overlay = rotate_and_scale_overlay(
                                raw_asset, target_width=s_w, angle_degrees=s_angle
                            )

                            # Compute top-left corner
                            ov_h, ov_w = transformed_overlay.shape[:2]
                            top_left_x = s_cx - (ov_w // 2)
                            top_left_y = s_cy - (ov_h // 2)

                            # Robust alpha blending with frame edge clipping (Step 6 & 7)
                            output = alpha_blend_overlay(
                                output, transformed_overlay, top_left_x, top_left_y
                            )

                            detections.append({
                                "filter": self.active_filter,
                                "center": [s_cx, s_cy],
                                "width": s_w,
                                "angle": round(s_angle, 1),
                            })
                else:
                    # Face lost -> reset transform filter to avoid stale jump when face reappears
                    self.transform_filter.reset()
            except Exception as e:
                print(f"[WARNING] Face detection error on frame {frame_id}: {e}")

        # 3. Draw HUD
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

        # FPS counter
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

        # Left Filter Card
        card_y = 52
        cv2.rectangle(output, (10, card_y), (310, card_y + 64), (39, 24, 17), thickness=-1)
        cv2.rectangle(output, (10, card_y), (310, card_y + 64), (75, 85, 99), thickness=1)

        face_status = "FACE: LOCKED (478 pts)" if face_detected else "FACE: SEARCHING..."
        status_color = (74, 163, 22) if face_detected else (156, 163, 175)

        cv2.putText(
            output,
            face_status,
            (20, card_y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_color,
            2,
            cv2.LINE_AA,
        )

        filter_display = self.active_filter.upper() if self.active_filter != FILTER_NONE else "OFF"
        cv2.putText(
            output,
            f"Active Filter: {filter_display} | Mesh: {'ON' if self.show_mesh else 'OFF'}",
            (20, card_y + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (209, 213, 219),
            1,
            cv2.LINE_AA,
        )

        # Bottom controls helper bar
        bar_y = h - 38
        cv2.rectangle(output, (0, bar_y), (w, h), (39, 24, 17), thickness=-1)
        cv2.putText(
            output,
            "Keys: [1] Sunglasses | [2] Fedora Hat | [3] Mustache | [M] Mesh | [C] Clear | [Q] Stop",
            (20, bar_y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (229, 231, 235),
            1,
            cv2.LINE_AA,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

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
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None


def _load_webcam_stream():
    """Load WebcamStream dynamically from prototypes/02_webcam.py."""
    import importlib.util
    proto_path = PROJECT_ROOT / "prototypes" / "02_webcam.py"
    spec = importlib.util.spec_from_file_location("webcam_proto", proto_path)
    if spec and spec.loader:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.WebcamStream
    raise ImportError("Could not load WebcamStream from prototypes/02_webcam.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4 Prototype: Face tracking and AR accessory filters."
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
        "--filter",
        choices=[FILTER_GLASSES, FILTER_HAT, FILTER_MUSTACHE, FILTER_NONE],
        default=FILTER_GLASSES,
        help="Initial active AR filter (default: glasses).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie mirroring.",
    )
    parser.add_argument(
        "--show-mesh",
        action="store_true",
        help="Show face landmark mesh points.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    WebcamStream = _load_webcam_stream()

    window_title = "Smart Vision Agent - Phase 4 AR Filters (Press Q to Stop)"

    stream = WebcamStream(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
    )
    processor = FaceFilterProcessor(
        active_filter=args.filter,
        fps_window=30,
        mirror=not args.no_mirror,
        show_mesh=args.show_mesh,
    )

    print(f"[Phase 4] Opening camera index {args.camera_index} at {args.width}x{args.height}...")
    if not stream.start():
        print(
            f"[ERROR] Could not open camera {args.camera_index}. Close other camera apps.",
            file=sys.stderr,
        )
        return 1

    if not processor.start():
        print("[ERROR] Failed to start FaceFilterProcessor.", file=sys.stderr)
        stream.stop()
        return 1

    frame_id = 0
    print("[Phase 4] Camera active. Face camera. Keys: [1] Glasses, [2] Hat, [3] Mustache, [M] Mesh, [C] Clear.")

    try:
        while True:
            ok, frame_bgr = stream.read()
            if not ok or frame_bgr is None:
                print("[WARNING] Frame read failed or stream ended. Exiting loop.")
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
                print("[Phase 4] Stop requested by user. Cleaning up...")
                break
            elif key == ord("1"):
                processor.active_filter = FILTER_GLASSES
                print("[Phase 4] Switched filter to: Sunglasses")
            elif key == ord("2"):
                processor.active_filter = FILTER_HAT
                print("[Phase 4] Switched filter to: Fedora Hat")
            elif key == ord("3"):
                processor.active_filter = FILTER_MUSTACHE
                print("[Phase 4] Switched filter to: Mustache")
            elif key in (ord("c"), ord("C")):
                processor.active_filter = FILTER_NONE
                print("[Phase 4] AR filters cleared.")
            elif key in (ord("m"), ord("M")):
                processor.show_mesh = not processor.show_mesh
                print(f"[Phase 4] Face mesh visualization: {processor.show_mesh}")
    finally:
        processor.stop()
        stream.stop()
        cv2.destroyAllWindows()
        print("[Phase 4] Camera and FaceLandmarker resources released cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
