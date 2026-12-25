# Phase 0 — Architectural & Technical Audit

**Project:** Smart Vision Agent (`smart-vision-agent`)  
**Audit Date:** 2026-12-15  
**Scope:** Targeted read-only architectural audit of critical frontend, backend, model-loading, configuration, and test files (no source code modifications or package/model downloads performed).

---

## 1. Audited Scope & Verification Snapshot

### 1.1 Files Inspected
- **Frontend & Config:** `frontend/src/App.tsx` (1,276 lines), `frontend/src/api/client.ts` (154 lines), `frontend/src/hooks/useCamera.ts` (155 lines), `frontend/src/vision/mediaPipeLoader.ts` (150 lines), `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`
- **Backend & Config:** `backend/app/main.py` (200 lines), `backend/app/core/config.py` (40 lines), `backend/app/vision/object_detection/detector.py` (185 lines), `backend/app/vision/understanding/visual_ai.py` (435 lines), `backend/app/agent/jarvis.py` (881 lines), `backend/app/agent/tools.py` (132 lines), `requirements.txt`, `pytest.ini`, `.env.example`
- **Scripts & Tests:** `scripts/download_models.py` (92 lines), `backend/tests/test_agent_api.py` (232 lines), `backend/tests/test_vision_api.py` (75 lines), `backend/tests/test_health.py` (36 lines), `backend/tests/test_ar_filters.py` (154 lines), `backend/tests/test_gestures.py` (278 lines, lines 1–200 inspected), `backend/tests/test_timing.py` (55 lines)
- **Out-of-Scope Modules (Not Read in Phase 0):** Internal implementations of `glasses3DManager.ts`, `body3DManager.ts`, `expressionEngine.ts`, `speechService.ts`, `arGeometry.ts`, `canvasDrawer.ts`, `gestureRules.ts`, `useFPS.ts`, `CameraView.tsx`, `ModeTabs.tsx`, `JarvisPanel.tsx`, `SettingsModal.tsx`, `backend/app/voice/tts.py`, `backend/app/vision/ar_filters/*`, `backend/app/vision/gestures/*`, and `prototypes/*`. Notes about these modules are strictly limited to their interfaces and call sites observed within audited files.

### 1.2 Baseline Check Execution
- **Backend Tests (`.\.venv\Scripts\python.exe -m pytest -q`):** `45 passed, 1 warning in 25.29s` (`StarletteDeprecationWarning` from `fastapi/testclient.py` regarding `httpx`).
- **Frontend Typecheck (`frontend\node_modules\.bin\tsc.cmd --noEmit`):** Exited `0` (clean typecheck). Note: `npx tsc --noEmit` failed under PowerShell execution policy (`npx.ps1` blocked).

---

## 2. System Architecture & Dependencies

### 2.1 High-Level Architecture Map

```text
+-----------------------------------------------------------------------------------+
| Browser Client (React 19 + TypeScript 5.7 + Vite 8.3.4 on http://localhost:5173)  |
|                                                                                   |
|  useCamera.ts (getUserMedia 1920x1080 + updateLoop RAF + useFPS)                  |
|       |                                                                           |
|       v                                                                           |
|  App.tsx (renderLoop RAF -> Canvas2D + Three.js Face/Body WebGL + State)          |
|    |-- mode=filters  --> mediaPipeLoader (FaceLandmarker) --> 3D/2D Face Filters  |
|    |-- mode=body     --> mediaPipeLoader (PoseLandmarker) --> Body3DManager       |
|    |-- mode=gestures --> mediaPipeLoader (GestureRecognizer) -> Client OK/Stability|
|    |-- mode=objects  --> captureVideoFrameBase64(512px JPEG) ----------------+    |
|    |-- JarvisPanel   --> sendJarvisCommand / runVisualIdentification --------+    |
|    '-- speechService --> synthesizeJarvisVoice() ----------------------------+    |
+------------------------------------------------------------------------------|----+
                                                                               | HTTP JSON (CORS: http://localhost:5173)
                                                                               v
+-----------------------------------------------------------------------------------+
| FastAPI Backend (Python 3.11 + Uvicorn on http://localhost:8000)                  |
|                                                                                   |
|  GET  /health          -> ObjectDetectionService.get_instance().is_ready()        |
|  GET  /camera/status   -> static camera guidance (recommended 640x480, ideal 1080p|
|  POST /detect/gesture  -> classify_geometric_gesture (UNUSED by frontend)         |
|  POST /detect/objects  -> ObjectDetectionService (YOLO yolov8n.pt)                |
|  POST /vision/describe -> VisualUnderstandingService (2-pass YOLO + OpenCV / Gemini)|
|  POST /agent/command   -> jarvis_instance.process_command() + ToolValidator       |
|  POST /agent/tts       -> LocalTTSService.synthesize_wav_base64()                 |
+-----------------------------------------------------------------------------------+
```

### 2.2 Dependency Inventory

#### Frontend (`frontend/package.json`)
| Package | Declared Version | Role | Audit Note |
| :--- | :--- | :--- | :--- |
| `react` / `react-dom` | `^19.0.0` | UI runtime | Modern React 19 |
| `@mediapipe/tasks-vision` | `1.1.1` (exact) | Client Face/Pose/Gesture WASM inference | WASM binaries fetched at runtime from `cdn.jsdelivr.net` (`mediaPipeLoader.ts:14`) |
| `three` / `@types/three` | `^0.186.1` / `^0.186.0` | WebGL 3D overlay rendering | Used by `Glasses3DManager` & `Body3DManager` |
| `typescript` | `~5.7.2` | Strict TS (`strict`, `noUnusedLocals`, `noUnusedParameters`) | Passes `tsc --noEmit` |
| `vite` / `@vitejs/plugin-react` | `^8.3.4` / `^4.3.4` | Dev server (port `5173` strictPort) & bundler | Includes custom dev-only `/models/` middleware |
| *(Test runner)* | **None** | Frontend unit/component/E2E testing | **Missing** (`frontend/package.json` has no `test` script) |

#### Backend (`requirements.txt`)
| Package | Declared Version | Role | Audit Note |
| :--- | :--- | :--- | :--- |
| `fastapi` | `0.143.2` | HTTP API framework | `TestClient` emits Starlette `httpx` deprecation warning |
| `uvicorn[standard]` | `0.54.0` | ASGI server | Single-process event loop blocked by sync inference in `async def` routes |
| `pydantic-settings` | `2.16.0` | Typed `.env` config (`Settings`) | Loads `.env`, `extra="ignore"` |
| `python-multipart` | `0.0.32` | Multipart form/file parsing | **Unused**; image endpoints accept base64 JSON payloads |
| `opencv-python` | `5.0.0.93` | Image color/luma heuristics, BGR conversion | Used in `detector.py` & `visual_ai.py` |
| `mediapipe` | `1.1.1` | Server/prototype MediaPipe support | Web app runs MediaPipe client-side instead |
| `numpy` | `>=2.1.0,<2.5.0` | Array math (`Python 3.11` constraint noted) | Range constraint while other packages are `==` pinned |
| `pillow` | `12.3.0` | Base64 JPEG/PNG decoding | `PIL.Image.open` -> `cv2.cvtColor` |
| `ultralytics` | `8.4.177` | Object detection (`YOLO`) | AGPL-3.0 noted; pulls PyTorch; loads `yolov8n.pt` |
| `httpx` | `0.28.1` | Async Gemini client & `TestClient` dep | Used in `visual_ai.py` |
| `pytest` | `9.1.1` | Backend test runner | Configured via `pytest.ini` (`testpaths = backend/tests`) |

---

## 3. End-to-End Pipeline Trace

### 3.1 Camera → Frame Processing → AI Inference → UI
1. **Camera Acquisition (`useCamera.ts:61-137`, `App.tsx:937`):**  
   `onStart` invokes `startCamera(1920, 1080)` requesting `ideal: 1920x1080`, `min: 640x480`, `ideal: 30fps`, `facingMode: "user"`. Once `video.play()` resolves, `useCamera` starts an internal `requestAnimationFrame(updateLoop)` (`useCamera.ts:103-122`) calling `tick()` from `useFPS` and checking `video.videoWidth/videoHeight`.
2. **Main Render & Vision Loop (`App.tsx:504-822`):**  
   A **second** independent `requestAnimationFrame(renderLoop)` starts when `isStreaming` becomes `true`, bound to `[isStreaming, currentMode, activeFilter, mirrorCamera]`. On each tick:
   - Resizes `canvasRef` to full video resolution (`1920×1080` when active) and clears the 2D canvas (`App.tsx:518-525`).
   - Enters an `isProcessing` lock (`App.tsx:527-810`) and branches strictly by `currentMode`:
     - **`gestures` (`App.tsx:535-595`):** Awaits `visionManager.getGestureRecognizer()`, calls `recognizeForVideo(video, nowMs)`, discards built-in `result.gestures` and second hand (`landmarks[1]`), classifies `landmarks[0]` with `classifyGesture(lms, 0.12)`, draws 2D skeleton, passes through `ClientGestureStabilityTracker(7, 5)` and `ClientGestureActionTrigger(0.65)`, and cycles `FILTER_CYCLE` or clears filters.
     - **`body` or `activeFilter` in `["wings", "military_armor"]` (`App.tsx:600-637`):** Awaits `visionManager.getPoseLandmarker()`, runs `detectForVideo(video, nowMs)` on full video, draws 2D pose skeleton, calls `body3DManagerRef.current.setAccessory(...)`, `.updateTracking(...)`, `.render()`.
     - **`filters` (`App.tsx:642-754`):** Awaits `visionManager.getFaceLandmarker()`, runs `detectForVideo(video, nowMs)` (with transformation matrix + blendshapes), updates `FacialExpressionEngine`, and either updates `Glasses3DManager` (3D) or computes 2D placement (`arGeometry.ts`) + `ClientOverlaySmoother` + `CanvasDrawer.drawAROverlay`.
     - **`objects` (`App.tsx:759-793`):** Throttled every `350ms` via `lastScanTimestampRef` and `isScanningObjectsRef`. Calls `captureVideoFrameBase64(video, 512, 0.78)` -> `detectObjectsInFrame(base64, 0.28)` -> `POST /detect/objects` -> `ObjectDetectionService.detect_base64()` (`yolov8n.pt`) -> draws boxes from `detectedObjectsRef.current` with `mirrorCamera`.
     - **`preview` (`App.tsx:798-804`):** Hides 3D managers and zeroes telemetry.

### 3.2 JARVIS Command → Tool Execution → Speech & Visual Understanding
1. **Natural Language Command (`App.tsx:384-501`):**  
   `handleSendCommand(text)` sends `{ text, current_filter, current_scale, current_mode, current_style }` to `POST /agent/command`.
2. **Backend Intent Routing (`jarvis.py:207-878`):**  
   `jarvis_instance.process_command()` normalizes input via `clean_input()` and evaluates an ordered cascade of `has_any()` / regex word-boundary checks:
   1. Stop speech -> 2. Remove/clear filter -> 3. Category/inventory Q&A -> 4. Visual identification keywords -> 5. Scale up/down -> 6. Position up/down -> 7. Mode switches -> 8. Explicit unavailable filters -> 9. Filter selection (glasses, hats, mustaches, beards, masks/helmets, ears/headphones, body, generic "different") -> 10. Small talk / fallback.
3. **Frontend Action Dispatch (`App.tsx:408-485`):**  
   Executes `set_filter`, `set_glasses_style`, `remove_filter`, `change_filter_scale`, `change_filter_position`, `set_mode`, `stop_speech`, or `identify_object`.
4. **Visual Identification (`App.tsx:318-374`, `visual_ai.py:221-435`, `detector.py:117-174`):**  
   Captures a `640px`-wide JPEG (`quality: 0.88`) and posts to `POST /vision/describe`. Backend runs `detect_for_understanding` (pass 1 full image at `conf=0.24`; if no non-`person` detection is found, pass 2 crops center 65% at `conf=0.18`). If `settings.allow_cloud_vision && settings.vision_api_key`, calls Gemini `gemini-1.5-flash`; otherwise runs `_generate_local_explanation()` using the 29-entry `OBJECT_DESCRIPTIONS` dictionary, median HSV dominant color, bounding-box position, and center-luma brightness warning.
5. **TTS (`App.tsx:292-294`, `main.py:188-200`, `client.ts:123-136`):**  
   `speakAndDisplay` calls `speechService.speak(speechText)`, backed by `POST /agent/tts` -> `LocalTTSService.synthesize_wav_base64()`.

---

## 4. Model & Asset Inventory

| Asset / Model | Declared / Used Path | Expected Source / Downloader | Status & Confirmed Issues |
| :--- | :--- | :--- | :--- |
| **MediaPipe WASM** | `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.1/wasm` (`mediaPipeLoader.ts:14`) | jsDelivr CDN at runtime | **Confirmed Defect:** Hard external CDN dependency; breaks offline startup even when `.task` files exist locally. |
| **Gesture Recognizer** | Local: `/models/gesture_recognizer.task`<br>Remote fallback: Google Storage (`mediaPipeLoader.ts:16-18`) | `scripts/download_models.py:18-23` -> `models/gesture_recognizer.task` | Served in dev via `vite.config.ts` middleware; production requires manual copy in `frontend/public/models/`. |
| **Face Landmarker** | Local: `/models/face_landmarker.task`<br>Remote fallback: Google Storage (`mediaPipeLoader.ts:20-22`) | `scripts/download_models.py:24-29` -> `models/face_landmarker.task` | Same dual-location dev vs `frontend/public/models/` split. |
| **Pose Landmarker** | Loader local: `/models/pose_landmarker.task`<br>Loader remote: `pose_landmarker_full.task` (`mediaPipeLoader.ts:24-26`)<br>Script output: `pose_landmarker_heavy.task` (`scripts/download_models.py:30-35`) | `scripts/download_models.py` | **Confirmed Defect (3-Way Mismatch):** `download_models.py` downloads `pose_landmarker_heavy.task`, loader requests `/models/pose_landmarker.task` locally, and remote fallback fetches `pose_landmarker_full.task`. |
| **YOLO Object Detector** | `ObjectDetectionService(model_name="yolov8n.pt")` (`detector.py:23`) | Implicit Ultralytics auto-download at runtime (not in `scripts/download_models.py`) | **Confirmed Defect:** `README.md:3` states `YOLO11n`, while code & UI (`App.tsx:757, 1196`) use `yolov8n.pt`. Relative path depends on CWD; missing from `download_models.py`. |
| **Gemini Cloud VLM** | `gemini-1.5-flash` via `v1beta` (`visual_ai.py:397`) | Optional Google API (`VISION_API_KEY`, `ALLOW_CLOUD_VISION=false`) | API key passed in URL `?key=`; no UI control to configure/toggle in `SettingsModal`. |
| **3D AR Accessories (`.glb`)** | 22+ models across `FILTER_CATALOG` / `VALID_FILTER_IDS` (`.gitignore` excludes `models/*`, `frontend/public/models/`, `glasses/`) | None in `scripts/download_models.py` | **Confirmed Gap:** Fresh clones have no scripted provisioning for `.glb` assets (`models/` & `frontend/public/models/` are gitignored without a download/sync script). |
| **2D Filter PNGs** | `/filters/glasses.png`, `/filters/hat.png`, `/filters/mustache.png` (`App.tsx:249-252`) | Tracked in `frontend/public/filters/` & `assets/filters/` | Duplicated across `assets/filters/` (prototypes) and `frontend/public/filters/` (frontend). |

---

## 5. Critical Findings (Classified P0–P3)

Each finding states whether it is a **Confirmed Defect** (directly observed in inspected code/output) or **Suspected Issue** (behavioral risk inferred from code structure without runtime repro in this phase).

### P0 — Critical (Concurrency, Availability, Offline Contract)

1. **[Confirmed Defect] FastAPI Async Event Loop Blocked by Synchronous AI/TTS Execution**  
   - **Location:** `backend/app/main.py:40-49, 117-130, 142-148, 188-200`, `backend/app/vision/object_detection/detector.py:37-48, 79-80`, `backend/app/vision/understanding/visual_ai.py:229-230`  
   - **Detail:** `health_check()`, `detect_objects()`, `describe_visual()`, and `agent_tts()` are all declared `async def`, yet execute blocking synchronous work directly on the Uvicorn event loop (`YOLO("yolov8n.pt")` + warmup on cold `/health`, PIL/OpenCV decode, `self._infer_lock` PyTorch inference, 2-pass `detect_for_understanding`, and COM/SAPI TTS synthesis). Under concurrent requests (e.g., `/detect/objects` polling every 350ms alongside `/agent/command` or `/agent/tts`), the entire backend event loop stalls.

2. **[Confirmed Defect] Global Mutable `JarvisAgent` Singleton Corrupts Cross-Session State**  
   - **Location:** `backend/app/agent/jarvis.py:139-151, 881`, `backend/app/main.py:164`  
   - **Detail:** `jarvis_instance = JarvisAgent()` is shared across all HTTP requests with unsynchronized mutable `self.history`, `self.last_category`, and `self.last_by_category`. Multiple clients/tabs overwrite each other's category history, and `self.history` is write-only (never read by `process_command()`), accumulating unbounded shared state in multi-user scenarios. Even `backend/tests/test_agent_api.py` shares this mutated singleton across tests.

3. **[Confirmed Defect] MediaPipe WASM Hardcoded to External CDN (`cdn.jsdelivr.net`)**  
   - **Location:** `frontend/src/vision/mediaPipeLoader.ts:14`  
   - **Detail:** `WASM_URL` points exclusively to `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.1.1/wasm` with no local `/wasm/` fallback. Even when `.task` models exist locally, the vision pipeline fails in offline or restricted networks.

4. **[Confirmed Defect] Pose Landmarker 3-Way Filename Mismatch & Unprovisioned Model Assets**  
   - **Location:** `scripts/download_models.py:30-35`, `frontend/src/vision/mediaPipeLoader.ts:24-26`, `backend/app/vision/object_detection/detector.py:23`, `frontend/vite.config.ts:11-28`  
   - **Detail:** `download_models.py` saves `pose_landmarker_heavy.task`, `mediaPipeLoader.ts` requests `/models/pose_landmarker.task` (or `pose_landmarker_full.task` remotely), `yolov8n.pt` is omitted from `download_models.py` (relying on CWD + runtime Ultralytics download), and Vite only serves `../models/` in dev (`configureServer`), breaking `vite preview`/production unless assets are manually duplicated into `frontend/public/models/`.

---

### P1 — High (Performance Bottlenecks, Broken Integrations, Silent Failures)

5. **[Confirmed Defect] Unhandled Model Failure Masks Broken Object Detector as "Empty Frame"**  
   - **Location:** `backend/app/vision/object_detection/detector.py:37-50, 72-73, 182-185`, `backend/app/main.py:117-130`  
   - **Detail:** `_load_model()` catches all exceptions, prints to stdout, and sets `self.model = None`. Subsequent calls to `/detect/objects` and `/vision/describe` return HTTP `200` with `detections: []` instead of HTTP `503 Service Unavailable`, making a missing/corrupt model indistinguishable from no visible objects.

6. **[Confirmed Defect] Extensive Silent Error Swallowing in Frontend Vision & Network Calls**  
   - **Location:** `frontend/src/App.tsx:206, 443, 776, 805-807`, `frontend/src/vision/mediaPipeLoader.ts:54, 90, 121`  
   - **Detail:**  
     - `App.tsx:776`: `/detect/objects` failures inside the `350ms` polling loop execute `.catch(() => {})` with no backoff, retry cap, or user warning—continuing to encode and post `512px` JPEG frames indefinitely when the backend is down.  
     - `App.tsx:206, 443`: 3D model loading failures (`.glb` missing/corrupt) are silently dropped via `.catch(() => {})`.  
     - `App.tsx:805-807`: `catch (err) { // Frame dropped safely }` hides fatal WebGL/MediaPipe errors in `renderLoop`.

7. **[Confirmed Defect] 1080p Full-Frame MediaPipe/Canvas Thrashing & Dual `requestAnimationFrame` Loops**  
   - **Location:** `frontend/src/hooks/useCamera.ts:103-122`, `frontend/src/App.tsx:164-172, 504-822`  
   - **Detail:**  
     - `useCamera.ts` runs `updateLoop` RAF solely for `useFPS` and resolution polling, while `App.tsx` runs a second `renderLoop` RAF for MediaPipe/Three.js. Thus the displayed FPS measures browser `updateLoop` cadence rather than actual vision inference throughput (while also triggering periodic React re-renders from `useFPS`).  
     - `App.tsx` passes full `1920×1080` video frames directly into MediaPipe WASM (`FaceLandmarker` with blendshapes + transformation matrices, `PoseLandmarker`, `GestureRecognizer`) and clears a `1920×1080` 2D canvas on every frame.  
     - `renderLoop`'s `useEffect` (`App.tsx:822`) depends on `[isStreaming, currentMode, activeFilter, mirrorCamera]`, tearing down and restarting the entire RAF pipeline whenever a filter changes.

8. **[Confirmed Defect] Broken/Incomplete Tool Parameter Integration (`depthOffset` & Scale Clamp Mismatch)**  
   - **Location:** `backend/app/agent/tools.py:91-105`, `backend/app/agent/jarvis.py:428`, `frontend/src/App.tsx:471-476`  
   - **Detail:**  
     - `ToolValidator.change_filter_position` returns both `heightOffset` (`dy`) and `depthOffset` (`dz`), but `App.tsx:471-476` ignores `parameters?.depthOffset` completely and `jarvis.py` never populates `dz`. Additionally, `nextOffset = +(heightOffset + dy).toFixed(3)` reads `heightOffset` from React closure state, risking stale offsets during rapid commands.  
     - `jarvis.py:428` clamps `new_scale` down to `0.4`, while `tools.py:92` clamps `max(0.5, min(multiplier, 2.5))`, silently overriding `0.4` to `0.5`.

9. **[Confirmed Defect] Unused `/detect/gesture` API & Wasted 2-Hand / Built-in Gesture Data**  
   - **Location:** `backend/app/main.py:78-93`, `frontend/src/api/client.ts` (absent), `frontend/src/vision/mediaPipeLoader.ts:51`, `frontend/src/App.tsx:541-551`  
   - **Detail:** `POST /detect/gesture` on the backend is dead code relative to the frontend. Meanwhile, `mediaPipeLoader.ts` initializes `GestureRecognizer` with `numHands: 2`, but `App.tsx:544` inspects only `result.landmarks[0]` and discards MediaPipe's `result.gestures`.

10. **[Suspected Issue] Object Detection Overlay Coordinate Drift Under Mirroring / Letterboxing**  
    - **Location:** `frontend/src/App.tsx:300-315, 768-792`  
    - **Detail:** `captureVideoFrameBase64` captures the raw un-mirrored `video` element and posts it to `/detect/objects`; `App.tsx:791` passes `mirrorCamera` to `CanvasDrawer.drawObjectDetections` (not read in Phase 0). Because `CameraView` (also unread) may apply CSS mirroring or aspect scaling (`object-fit`), any mismatch between `canvas.width/height` CSS aspect ratio and `mirrorCamera` coordinate inversion will misalign bounding boxes when toggled or resized. Requires Phase 1 verification against `canvasDrawer.ts` and `CameraView.tsx`.

---

### P2 — Medium (Duplication, Maintainability, NLP/Vision Limitations, Security Hygiene)

11. **[Confirmed Defect] Rule-Based JARVIS NLP Brittleness & Order-Dependent Collisions**  
    - **Location:** `backend/app/agent/jarvis.py:216-878`  
    - **Detail:** JARVIS relies on a ~650-line imperative `if has_any(...)` cascade with no semantic parser or catalog-driven intent scoring:  
      - Asking `"which sunglasses do you have"` misses the narrow list check on line `275` (`"what glasses"`, `"which glasses"`, etc.) and falls through to line `587` (`"sunglasses"`), applying a filter instead of answering the question.  
      - `"quiet"` in `stop_speech` (`line 227`) aborts speech on conversational phrases containing the word `"quiet"`.  
      - Compound commands (e.g., `"put on cowboy hat and make it bigger"`) execute only the first matched rule and discard the rest.  
      - Unavailable filters are handled via static denylist strings (`"cat filter"`, `"astronaut helmet"`, lines `526-563`) rather than fuzzy matching against `FILTER_CATALOG`.

12. **[Confirmed Defect] 4-Way Filter Registry Duplication & Frontend/Backend Vision Drift**  
    - **Location:** `backend/app/agent/tools.py:12-40`, `backend/app/agent/jarvis.py:37-87`, `frontend/src/App.tsx:45-72, 449`, plus `backend/app/vision/gestures/*` & `backend/app/vision/ar_filters/*` vs `frontend/src/vision/*`  
    - **Detail:** Filter IDs are duplicated independently across Python (`VALID_FILTER_IDS`, `FILTER_CATALOG`, missing `"mustache"` in `VALID_FILTER_IDS` even though `jarvis.py:134` normalizes it and `App.tsx:449` handles it) and TypeScript (`FILTER_CYCLE`, `AVAILABLE_3D_MODELS`). Similarly, gesture rules and 2D AR geometry are re-implemented in both Python and TypeScript without shared schemas or cross-language parity tests.

13. **[Confirmed Defect] `App.tsx` Monolithic God Component (1,276 Lines)**  
    - **Location:** `frontend/src/App.tsx:1-1276`  
    - **Detail:** `App.tsx` owns camera lifecycle, 3D face/body Three.js managers, MediaPipe RAF inference orchestration, gesture state machines, 350ms YOLO polling, JARVIS command execution, chat state, and 450+ lines of JSX layout + diagnostics telemetry.

14. **[Confirmed Defect] Hardcoded Backend URL, Base64 Image Bloat, & Gemini Query-String Key**  
    - **Location:** `frontend/src/api/client.ts:62, 98-114, 138-154`, `backend/app/vision/understanding/visual_ai.py:232-240, 397`, `frontend/src/App.tsx:1202, 1259-1271`  
    - **Detail:**  
      - `API_BASE_URL` is hardcoded to `"http://localhost:8000"` (`client.ts:62`) with no `import.meta.env.VITE_API_BASE_URL` support.  
      - Base64 JSON framing adds ~33% bandwidth overhead and extra canvas/PIL encoding on every `350ms` object-detection call while `python-multipart` sits unused in `requirements.txt`.  
      - `visual_ai.py:397` passes `VISION_API_KEY` in the URL query string (`?key=...`) rather than `x-goog-api-key` header, targets `gemini-1.5-flash` on `v1beta`, omits `primary_object`/`confidence` in cloud responses (`lines 235-240`), and `SettingsModal` (`App.tsx:1259-1271`) exposes no Cloud Vision toggle despite UI copy (`visual_ai.py:360`, `App.tsx:1202`) instructing users to enable it in settings.

15. **[Confirmed Defect] Missing Frontend Automated Tests & Local Scene Understanding Ceilings**  
    - **Location:** `frontend/package.json`, `frontend/src/tests/.gitkeep`, `backend/app/vision/understanding/visual_ai.py:21-167`  
    - **Detail:**  
      - Frontend has zero automated tests (`vitest` / RTL / Playwright).  
      - Offline visual understanding only has rich descriptions for `29` of the 80 COCO classes (`OBJECT_DESCRIPTIONS`), has zero local OCR capability (rejects `"read this"`/`"title"` when offline), and has no fallback when an item is outside COCO-80 (e.g., eyeglasses, pen, wallet, headphones).

---

### P3 — Low (Tooling, Test Speed, Minor Debt)

16. **[Confirmed Defect] Slow Test Suite & Deprecation/DX Friction**  
    - **Location:** `backend/tests/test_agent_api.py:224-231`, `backend/tests/test_vision_api.py:20-40`, `backend/app/main.py:52-63`, `requirements.txt:1`  
    - **Detail:**  
      - `pytest` takes `25.29s` for 45 tests because `test_vision_api.py` and `test_agent_api.py` load real `yolov8n.pt` + run real Windows SAPI TTS instead of mocked/unit fixtures for fast unit runs.  
      - `backend/tests/test_vision_api.py` lacks tests for HTTP `413` (`MAX_IMAGE_MB`), `detect_for_understanding` center-crop fallback, `/detect/gesture`, and Gemini API failure fallback.  
      - `StarletteDeprecationWarning` (`httpx` / `TestClient`) appears on test startup.  
      - `/camera/status` (`main.py:57-58`, `test_health.py:33`) still advertises `"recommended_width": 640, "recommended_height": 480` while the frontend enforces `1920x1080` (`useCamera.ts:62`).  
      - `README.md:3` states `YOLO11n` while codebase uses `yolov8n.pt`.

---

## 6. Subsystem Readiness Assessment

| Subsystem | Current Maturity | Strengths | Key Gaps / Blockers |
| :--- | :--- | :--- | :--- |
| **JARVIS Agent** | Functional MVP (Rule-based) | Fast deterministic tool dispatch; multi-variant category awareness (`_pick_variant`); clear `ToolValidator` bounds | Global mutable singleton (`jarvis_instance`); fragile `has_any` cascade; `depthOffset` ignored; no compound commands or shared manifest |
| **Speech / TTS** | Working Local Fallback (`App` + `/agent/tts`) | Backend SAPI WAV synthesis verified via `test_agent_api.py` (`latency_ms` tracked) | Sync execution blocks FastAPI `async def` loop; no speech queue cancellation metrics observed in API contract |
| **Hand Gestures** | Working Client-Side | Custom geometry + `5/7` stability window + `0.65s` cooldown (`App.tsx:154-155`); mirrors `278` lines of backend unit tests | Ignores 2nd hand & MediaPipe `result.gestures`; backend `/detect/gesture` unused; duplicated Python/TS logic |
| **2D / 3D AR & Expressions** | Feature-Rich Client-Side | MediaPipe `FaceLandmarker` (478 pts + blendshapes + 4×4 matrix) + `PoseLandmarker` + Three.js WebGL overlays | Runs on `1920×1080` frames on main thread; `.glb` assets lack download/sync script; silent load catches; dev-only `/models/` middleware |
| **Scene Understanding & YOLO** | Functional Local Baseline | Multi-pass `detect_for_understanding` (full + 65% center crop) + OpenCV HSV color + luma hints | Sync blocking on event loop; 29/80 COCO descriptions; no local OCR; Gemini cloud mode uses `gemini-1.5-flash` `?key=` and lacks UI settings toggle |

---

## 7. Prioritized Remediation Plan (Recommended Implementation Order)

### Phase 1 — Correctness, Stability & Unblocking Production Startup (P0)
1. **Unblock FastAPI Event Loop:** Convert CPU/blocking routes (`/health` cold init or lifespan preload, `/detect/objects`, `/vision/describe` YOLO/OpenCV steps, `/agent/tts`) to sync `def` handlers or `asyncio.to_thread(...)`, and preload/warm `ObjectDetectionService` inside FastAPI `lifespan` startup so `/health` never stalls or silently masks load failures (return `503` from `/detect/objects` when `not detector.is_ready()`).
2. **Isolate JARVIS Session State:** Replace module-global `jarvis_instance` mutation with session-scoped context (`session_id` store or stateless request-provided context/history) and lock/bound memory cleanly.
3. **Fix Model & WASM Provisioning:**
   - Bundle or host `@mediapipe/tasks-vision` WASM locally (`frontend/public/wasm/` with fallback) so offline mode genuinely works.
   - Standardize Pose Landmarker naming (`pose_landmarker_full.task` or `pose_landmarker.task`) consistently across `scripts/download_models.py`, `mediaPipeLoader.ts`, and `models/`.
   - Add `yolov8n.pt` (or explicitly align on `yolo11n.pt` across code/docs) and `.glb` asset provisioning/verification to `scripts/download_models.py`, and remove dev-only `/models/` divergence vs `vite build`.

### Phase 2 — Performance & Broken Integrations (P1)
4. **Separate Render Loop from Vision Inference & Downscale Input:**
   - Unify or decouple `useCamera`'s `updateLoop` from `App.tsx`'s `renderLoop`, exposing true **inference FPS** alongside display FPS.
   - Feed MediaPipe an offscreen/capped resolution (e.g., `640×360` or `960×540` canvas/video copy) while keeping `<video>` display at `1920×1080`, and remove `[activeFilter, currentMode, mirrorCamera]` from restarting the RAF loop (read via refs).
5. **Surface Failures & Add Polling Backoff:** Replace silent `.catch(() => {})` calls with bounded error states/toasts and exponential backoff in `objects` mode when backend is unreachable.
6. **Complete Tool & Gesture Wiring:** Wire `depthOffset` (`dz`) in `jarvis.py` and `App.tsx` (using functional state updates), align scale lower clamp (`0.4` vs `0.5`), and either deprecate/remove dead `POST /detect/gesture` or synchronize shared JSON schemas.

### Phase 3 — Modularity, Intelligence & Security Hygiene (P2)
7. **Decompose `App.tsx`:** Extract `useVisionPipeline`, `useObjectPolling`, `useJarvisAgent`, and `TelemetrySidebar` hooks/components out of `App.tsx`.
8. **Single-Source Filter Registry & Smoothed JARVIS Routing:** Generate/load filter metadata from one shared JSON manifest (`assets/asset_inventory.json` -> backend + frontend) and refactor `jarvis.py` from ordered `if/elif` string lists into scored intent + entity matching with multi-action support.
9. **API & Cloud Vision Hardening:** Move `API_BASE_URL` to `import.meta.env.VITE_API_BASE_URL`, migrate image uploads to binary multipart (`python-multipart`) or keep bounded JPEG blobs, send Gemini key via `x-goog-api-key` header on current supported model, align cloud response schema (`primary_object`, `confidence`), and wire Cloud Vision controls/status cleanly or update UI copy.

### Phase 4 — Testing & Developer Experience (P3)
10. **Add Frontend Tests & Split Fast/Slow Backend Tests:** Add `vitest` + React Testing Library for `client.ts`, `gestureRules.ts`, `arGeometry.ts`, and `App` tool dispatch; mark slow integration tests (`yolov8n.pt` / SAPI TTS) with pytest markers and add unit tests for HTTP `413`, `503` unready model, and `detect_for_understanding` crop logic.
