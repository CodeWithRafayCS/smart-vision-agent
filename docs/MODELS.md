# Model & Runtime Asset Provisioning Guide

The single source of truth for local ML weights, MediaPipe WASM binaries, and optional 3D assets is [`models/manifest.json`](../models/manifest.json). Binary model weights are never committed to Git (`.gitignore` preserves `models/.gitkeep` and `models/manifest.json` while ignoring `*.task`, `*.pt`, `*.glb`, `models/*`, `frontend/public/models/`, and `frontend/public/wasm/`).

## Required Assets

| ID | Canonical Path | Web Path | License | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `mediapipe_wasm` | `frontend/node_modules/@mediapipe/tasks-vision/wasm` | `/wasm/*` | Apache-2.0 | Installed via `npm install` in `frontend/`; served locally in Vite dev and copied to `dist/wasm/` during `vite build`. |
| `gesture_recognizer` | `models/gesture_recognizer.task` | `/models/gesture_recognizer.task` | Apache-2.0 | MediaPipe Gesture & Hand Landmarker bundle. |
| `face_landmarker` | `models/face_landmarker.task` | `/models/face_landmarker.task` | Apache-2.0 | MediaPipe 478-point Face Landmarker + blendshapes/matrices. |
| `pose_landmarker` | `models/pose_landmarker_full.task` | `/models/pose_landmarker_full.task` | Apache-2.0 | MediaPipe 33-point full Pose Landmarker (standardized from earlier `pose_landmarker.task` / `pose_landmarker_heavy.task` mismatch). |
| `yolov8n` | `models/yolov8n.pt` (or legacy root `yolov8n.pt`) | *(Backend only)* | AGPL-3.0 | Configured via `YOLO_MODEL_PATH` in `.env`; backend resolves local files only and returns HTTP `503` if missing. |

## Optional 3D AR Assets

22 optional `.glb` face/body accessories listed in `models/manifest.json` (`optional_3d_assets.expected_filenames`) are stored locally in `models/`. They are not required for backend API tests, object detection, or 2D AR overlays.

## Commands

```bash
# Check what is already provisioned locally (read-only)
python scripts/download_models.py --verify

# Download any missing required weights into models/
python scripts/download_models.py --model all
```

## Dev vs Production Serving

`frontend/vite.config.ts` serves `/models/*` from `../models/` and `/wasm/*` from `frontend/node_modules/@mediapipe/tasks-vision/wasm` during `vite dev`, and copies the same canonical directories into `frontend/dist/models/` and `frontend/dist/wasm/` during `vite build`. Manual copies in `frontend/public/models/` are no longer required.
