# MotionSense Integration Guide

Smart Vision Agent integrates the architecture and neon skeleton HUD from [`lizey19/motionsense`](https://github.com/lizey19/motionsense) (MIT License), modernized from deprecated `mp.solutions.*` onto **MediaPipe Tasks 1.1.1** (`PoseLandmarker` + `GestureRecognizer`) and **YOLO26n** — reusing existing local models with **zero extra downloads**.

## 1. Folder Structure

- `vendor/motionsense/` — shallow reference clone (gitignored).
- `backend/app/vision/motionsense/`:
  - `math_utils.py` — vector angle (`calculate_angle`), `is_point_above`, and coordinate conversion.
  - `motion_gestures.py` — `MotionGestureDetector` supporting **both** left & right arm `"Wave Detected"` and `"Hand Raised"` plus elbow flexion angles.
  - `service.py` — unified status endpoint (`GET /vision/motionsense/status`).
- `frontend/src/vision/motionsenseDrawer.ts` — real-time neon cyan (`#00ffff`) bone glow + neon pink (`#ff00c8`) joint glow renderer for 33-point full-body pose + 21-point hand skeletons, plus `ClientMotionGestureTracker`.

## 2. Voice & UI Controls

Works with the drawer **completely closed**:
- Say **"motion sense"**, **"neon skeleton"**, or **"show neon skeleton"** to activate.
- Say **"stop motion sense"** or **"hide skeleton"** to turn off.
- Or click **`VISION / AR`** → **`MotionSense`**.

When active, raising your hand or waving triggers a live `"Hand Raised"` / `"Wave Detected"` pill overlay automatically.
