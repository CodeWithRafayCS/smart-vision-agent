# AR.js Integration Guide

Smart Vision Agent integrates [`AR-js-org/AR.js`](https://github.com/AR-js-org/AR.js) (**v3.4.8**, MIT) cleanly alongside **React 19** and **Three.js 0.186.1** — without introducing conflicting A-Frame or legacy Three.js `0.164` globals.

## 1. Folder Structure

- `vendor/ar-js/` — shallow clone of upstream `AR-js-org/AR.js` (gitignored).
- `models/arjs/` — official runtime data assets (gitignored via `models/*`, served locally by Vite at `/models/arjs/`):
  - `camera_para.dat` — ARToolKit camera calibration matrix.
  - `markers/patt.hiro`, `markers/hiro.png`, `markers/patt.kanji` — marker patterns & printable Hiro target.
  - `nft/pinball.{fset,fset3,iset}` — official NFT image-tracking descriptors.
- `backend/app/vision/arjs_hub/` — local asset registry, Haversine distance & bearing helpers, and `GET /vision/arjs/status`.
- `frontend/src/vision/arjsEngine.ts` — native TypeScript Location-Based AR engine (`haversineDistanceMeters`, `calculateBearingDegrees`, `drawLocationARCompass`).
- `frontend/src/components/mira/ARjsLab.tsx` — compact `AR.js` panel inside the slim `VISION / AR` dock.

## 2. Voice & UI Controls

- Say **"start location ar"** / **"show ar compass"** to activate the live GPS & compass HUD overlay.
- Say **"stop location ar"** / **"hide ar compass"** to turn it off.
- Or click **`VISION / AR` → `AR.js`** to toggle Location AR, drop a waypoint anchor, preview the Hiro marker, or download local `.patt` / `camera_para.dat` files.
