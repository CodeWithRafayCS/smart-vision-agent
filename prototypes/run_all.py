"""
Interactive multi-mode prototype launcher for Smart Vision Agent.
Allows switching seamlessly between:
1. Phase 2 — Webcam Capture with Moving-Average FPS
2. Phase 3 — Hand Tracking & 5 Gestures with Custom OK Rule
3. Phase 4 — Face Tracking & AR Accessory Filters
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable


def launch_prototype(script_name: str, extra_args: list[str]) -> int:
    script_path = PROJECT_ROOT / "prototypes" / script_name
    if not script_path.exists():
        print(f"[ERROR] Script {script_name} does not exist in prototypes/", file=sys.stderr)
        return 1

    cmd = [PYTHON_EXE, str(script_path)] + extra_args
    print(f"\n[Launcher] Starting: {' '.join(cmd)}")
    return subprocess.run(cmd).returncode


def interactive_menu() -> None:
    while True:
        print("\n" + "=" * 55)
        print("   SMART VISION AGENT — PROTOTYPE LAUNCHER")
        print("=" * 55)
        print("  [1] Phase 2 — Webcam Capture & Moving-Average FPS")
        print("  [2] Phase 3 — Hand Tracking & 5 Gestures (Custom OK)")
        print("  [3] Phase 4 — Face Tracking & AR Filters (Glasses, Hat, Mustache)")
        print("  [Q] Exit")
        print("=" * 55)

        choice = input("Select an option (1-3, or Q to quit): ").strip().lower()

        if choice == "1":
            launch_prototype("02_webcam.py", [])
        elif choice == "2":
            launch_prototype("03_hands_gestures.py", [])
        elif choice == "3":
            launch_prototype("04_face_filters.py", [])
        elif choice in ("q", "quit", "exit"):
            print("Exiting launcher. Goodbye!")
            break
        else:
            print("[!] Invalid option. Please choose 1, 2, 3, or Q.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smart Vision Agent unified prototype launcher."
    )
    parser.add_argument(
        "--mode",
        choices=["webcam", "gestures", "filters"],
        help="Directly launch a specific prototype without the interactive menu.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    args, unknown = parser.parse_known_args()

    extra = ["--camera-index", str(args.camera_index)] + unknown

    if args.mode == "webcam":
        return launch_prototype("02_webcam.py", extra)
    elif args.mode == "gestures":
        return launch_prototype("03_hands_gestures.py", extra)
    elif args.mode == "filters":
        return launch_prototype("04_face_filters.py", extra)

    interactive_menu()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
