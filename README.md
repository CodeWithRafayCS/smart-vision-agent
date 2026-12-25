# Smart Vision Agent

Real-time camera, spatial AR filter studio, interactive Mystic & Creative Studios, and push-to-talk JARVIS MIRA-HUD assistant built with React + Vite + TypeScript, MediaPipe Tasks, Three.js, OpenCV, Ultralytics YOLO (`YOLOv8n` / `YOLO26`), and FastAPI.

## Local Model & Asset Provisioning
All model weights, MediaPipe WASM files, and optional 3D GLB accessories are tracked via the canonical manifest in [models/manifest.json](models/manifest.json) and excluded from Git commits via `.gitignore`.

- Verify local models and MediaPipe WASM runtime without downloading:
  ```bash
  python scripts/download_models.py --verify
  ```
- Provision required local ML weights (`gesture_recognizer.task`, `face_landmarker.task`, `pose_landmarker_full.task`, `yolov8n.pt`):
  ```bash
  python scripts/download_models.py --model all
  ```

See [docs/MODELS.md](docs/MODELS.md) for full asset paths, licenses, and dev/production serving behavior.

## Environment Configuration
- Backend settings load from `.env` (see [.env.example](.env.example)), including `YOLO_MODEL_PATH`, `MAX_IMAGE_MB`, `ALLOWED_ORIGINS`, `ALLOW_CLOUD_VISION`, and `VISION_API_KEY` (sent via `x-goog-api-key` header, never query strings).
- Frontend API target uses `VITE_API_BASE_URL` (see [frontend/.env.example](frontend/.env.example)): defaults to `http://localhost:8000` in `vite dev` and `window.location.origin` in production builds when unset.

## Testing
- **Backend Fast Unit & API Tests** (mocked YOLO & TTS; no model downloads or Windows COM required):
  ```bash
  pytest -q
  ```
- **Backend Integration Tests** (exercises local `yolov8n.pt`, Windows SAPI TTS when on `win32`, and prototype contracts):
  ```bash
  pytest -m integration -q
  ```
- **Frontend Unit, Hook & Component Tests** (`vitest` + React Testing Library):
  ```bash
  cd frontend && npm run test:run
  ```
- **TypeScript & Production Build**:
  ```bash
  cd frontend && npm run build
  ```
- **Browser E2E Workflow Verification** (Playwright using local Microsoft Edge with mocked camera/API):
  ```bash
  cd frontend && npm run build && npm run test:e2e
  ```

## GitHub & Vercel Deployment
- Repository excludes `.env`, `.venv/`, `node_modules/`, `dist/`, and binary weights/models via `.gitignore`.
- Root [`vercel.json`](vercel.json) configures Vercel to run `node scripts/provision_web_models.mjs` (fetches only compact Apache-2.0 MediaPipe `.task`/`.tflite` web runtime files listed in `models/manifest.json`), then builds `frontend/` into `frontend/dist` (~48.8 MB) and validates assets.
- Keep Vercel **Root Directory** at the repository root (`.`) so `vercel.json`, `scripts/`, `shared/`, and `models/manifest.json` resolve cleanly.
- Optional Vercel environment variables:
  - `VITE_API_BASE_URL`: URL of your separately hosted FastAPI backend (and add your Vercel domain to the backend's `ALLOWED_ORIGINS`). Browser-only features (MIRA-HUD, camera, 2D filters, MediaPipe Vision, Mystic VFX, Creative Studios, Gesture UI) work even without a backend.
  - `VITE_MODELS_BASE_URL`: Optional CDN/object-storage URL hosting optional 3D `.glb` face/body accessories.
