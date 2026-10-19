"""
Model download script for Smart Vision Agent.
Downloads verified pretrained model weights into models/ directory.
Models are excluded from Git commits via .gitignore.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODELS = {
    "gesture_recognizer": {
        "filename": "gesture_recognizer.task",
        "url": "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
        "description": "MediaPipe Gesture Recognizer & Hand Landmarker task bundle (float16)",
        "license": "Apache-2.0",
    },
    "face_landmarker": {
        "filename": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "description": "MediaPipe Face Landmarker dense 478-point mesh model (float16)",
        "license": "Apache-2.0",
    },
    "pose_landmarker": {
        "filename": "pose_landmarker_heavy.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
        "description": "MediaPipe Pose Landmarker 33-point body model (heavy/float16)",
        "license": "Apache-2.0",
    },
}


def download_file(url: str, dest_path: Path) -> None:
    """Download a file with progress reporting."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp")

    print(f"Downloading {dest_path.name} from {url}...")

    def reporthook(count: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            percent = int(count * block_size * 100 / total_size)
            downloaded_mb = (count * block_size) / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            sys.stdout.write(
                f"\r  Progress: {percent}% [{downloaded_mb:.1f} MB / {total_mb:.1f} MB]"
            )
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=reporthook)
        print()
        tmp_path.replace(dest_path)
        print(f"Successfully saved to {dest_path}")
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Download failed for {url}: {e}") from e


def main() -> int:
    parser = argparse.ArgumentParser(description="Download model weights for Smart Vision Agent.")
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="gesture_recognizer",
        help="Specify which model to download (default: gesture_recognizer)",
    )
    args = parser.parse_args()

    targets = list(MODELS.keys()) if args.model == "all" else [args.model]

    for key in targets:
        info = MODELS[key]
        dest = MODELS_DIR / info["filename"]
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Model {info['filename']} already exists in {MODELS_DIR}. Skipping.")
        else:
            print(f"Fetching {key} ({info['description']}, Licence: {info['license']})")
            download_file(info["url"], dest)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
