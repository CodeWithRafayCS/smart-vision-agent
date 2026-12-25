# MediaPipe Integration Guide

Smart Vision Agent integrates [`google-ai-edge/mediapipe`](https://github.com/google-ai-edge/mediapipe) (**v1.1.1** in both Python and `@mediapipe/tasks-vision`) with a **local-first** layout and zero automatic runtime downloads on the backend.

## 1. Folder Structure

```text
smart-vision-agent/
├── vendor/
│   └── mediapipe/                                       # Shallow clone of upstream repo (gitignored)
├── models/
│   ├── manifest.json                                    # Single source of truth (tracked)
│   ├── gesture_recognizer.task                          # Hands + built-in gestures (7.99 MB)
│   ├── face_landmarker.task                             # 478-pt face mesh + blendshapes (3.58 MB)
│   ├── pose_landmarker_full.task                        # 33-pt full-body pose (8.96 MB)
│   └── mediapipe/
│       ├── image_segmenter/
│       │   └── selfie_segmenter_landscape.tflite        # Real-time person/bg cutout (244.3 KB)
│       └── face_detector/
│           └── blaze_face_short_range.tflite            # Fast multi-face detector (224.4 KB)
└── backend/app/vision/mediapipe_hub/
    ├── __init__.py
    ├── registry.py                                      # Local model resolver & version metadata
    └── service.py                                       # Lazy, thread-safe Python FaceDetector
```

## 2. Provisioning & Verification

```bash
python scripts/download_models.py --suite mediapipe
python scripts/download_models.py --verify
```

All `.task`, `.tflite`, and `vendor/` files are excluded from Git via `.gitignore`. Vite (`frontend/vite.config.ts`) serves and bundles `.task`, `.tflite`, and WASM assets identically in dev and production builds.

## 3. Capabilities & Endpoints

| Surface | Path / Control | Model | Purpose |
| --- | --- | --- | --- |
| Frontend AR / Vision | `mediaPipeLoader.ts` | `face_landmarker.task`, `gesture_recognizer.task`, `pose_landmarker_full.task` | 3D AR face filters, hand gestures, full-body accessories |
| Frontend Lab | `VISION / AR` → `MediaPipe Lab` | `selfie_segmenter_landscape.tflite` | Live `Studio Blur` & `Violet Backdrop` real-time cutout |
| Backend REST | `GET /vision/mediapipe/status` | All 5 models | Version, paths, availability, and sizes |
| Backend REST | `POST /vision/mediapipe/face-detect` | `blaze_face_short_range.tflite` | Fast local multi-face detection with keypoints |
