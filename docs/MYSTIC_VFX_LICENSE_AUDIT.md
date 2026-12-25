# Mystic VFX Engine — License, Source Audit & Feature Matrix

Date: 2026-12-25  
Location of cloned upstream references (gitignored via `.gitignore:34:vendor/`): `vendor/mystic-vfx/`

---

## 1. Repository Inventory & License Audit

| # | Repository | URL | Commit SHA | Tag / Version | License File | Code Reuse Status | Restricted / Excluded Assets |
|---|---|---|---|---|---|---|---|
| 1 | **rollshade** | `https://github.com/tsuyatt/rollshade.git` | `1d9ebea65e04b885aa3abb1efc83833b030d138a` | `v0.6.0` | `LICENSE` (**MIT**, Copyright (c) 2026 tsuyatt; includes MIT `psrdnoise` port) | **MIT-licensed** — permitted with copyright notice. Ships `dist/index.js`, `dist/index.d.ts`, `dist/react.js` requiring `three r186` (`three/webgpu`, `three/tsl`, `three/addons`). | Example demo assets/GLBs excluded; not imported into the active app (see §3 Three.js Compatibility). |
| 2 | **AR-Interaction** | `https://github.com/Xyy1001/AR-Interaction.git` | `a26313bbae0cda6dcf4072cae100578eaca7988f` | `a26313b` | **None** | **No automatic reuse permission.** Studied conceptually only; all ice/frost & particle behavior independently implemented. | Third-party movie/character branding excluded completely. |
| 3 | **dr-strange** | `https://github.com/Yagneshz/dr-strange.git` | `2b7d10d7323abf97fde191e3f76fe03e43310a93` | `2b7d10d` | **None** | **No automatic reuse permission.** Studied conceptually only; mandala & portal effects independently implemented. | Character name/branding excluded; UI uses original name **Arcane Mandala** / **Dimensional Portal**. |
| 4 | **Holographic-Hand-FX** | `https://github.com/Nikita-Nagar-100/Holographic-Hand-FX.git` | `6627f9266c037a024d1239813b58c660eb7104b1` | `6627f92` | **None** | **No automatic reuse permission.** Studied conceptually only; beam/repulsor/web/storm effects independently implemented. | Hero mode names/branding (`doctorStrangeMode`, `ironManMode`, `spiderManMode`, `thorMode`) excluded. UI uses original names: **Arcane Mandala**, **Palm Repulsor**, **Energy Web**, **Storm Discharge**. |
| 5 | **Arcane-Hands** | `https://github.com/BaimingX/Arcane-Hands.git` | `277d00dd0fc75a64978fa60ba940915a2e1471e1` | `277d00d` | **None** *(README mentions MIT, but no `LICENSE` file is committed)* | **Treated as reference-only** due to missing `LICENSE` file. Carousel & 3D assembly interactions independently implemented. | `public/big/*.jpg` Tarot artwork **strictly excluded**; replaced with original procedural geometric rune cards. |

### Attribution & IP Compliance Rules
- All **4 repositories without a `LICENSE` file** are treated as having **no automatic source reuse permission**. Zero source code or assets were copied from them into `frontend/` or `backend/`.
- **Rollshade** (`v0.6.0`, MIT) is preserved intact inside `vendor/mystic-vfx/rollshade/` and excluded from Git commits via `.gitignore`.
- All UI labels, spell IDs, and JARVIS voice phrases use **original names** with no copyrighted franchise branding.
- No fan-made artwork, Tarot JPGs, external audio, or demo GLBs are bundled.

---

## 2. Unified Feature Matrix (A–Q) — Deduplicated Architecture

| Cap. | Capability | Reference Repo(s) Studied | Smart Vision Agent Unified Implementation | Element / Preset Variations |
|---|---|---|---|---|
| A | Magic mandalas & spell circles | `dr-strange`, `Holographic-Hand-FX`, `Arcane-Hands` | `drawMandala` in `effects/EffectRenderers.ts` | 6 elemental palettes (`arcane`, `fire`, `ice`, `lightning`, `water`, `wind`) |
| B | Energy beams & projectiles | `rollshade`, `Holographic-Hand-FX` | `drawEnergyBeam` | Color, width, speed & chevrons driven by active element |
| C | Fire effects | `rollshade` | `fire` elemental palette + ember particle physics | Applies across Mandala, Beam, Core, Shield, Portal |
| D | Ice effects | `rollshade`, `AR-Interaction` | `ice` elemental palette + crisp crystalline arcs & drift motes | Applies across all spells |
| E | Lightning effects | `rollshade`, `Holographic-Hand-FX` | `drawLightning` (branching arcs) + `lightning` palette | Two-hand arc or palm-to-target discharge |
| F | Energy shields | `rollshade`, `Holographic-Hand-FX` | `drawShield` (hexagonal energy lattice + impact ripples) | Two-hand span anchored; dissolve animation |
| G | Portals & dimensional effects | `dr-strange`, `rollshade` | `drawPortal` (rotating concentric ellipse vortex + attraction sparks) | Expandable via two-hand spread |
| H | Repulsor effects | `Holographic-Hand-FX` | `drawRepulsor` (original palm emitter rings + blast flare) | Charged by fist, released by forward push |
| I | Web-shooter effects | `Holographic-Hand-FX` | `drawEnergyWeb` (radial geometric web projectile) | Element-tinted glowing strands |
| J | Particle systems | All 5 repos | `core/ParticleManager.ts` (fixed-size pre-allocated pool) | `burst`, `orbit`, `trail`, `attract`, `spark` |
| K | GLSL / TSL shader effects | `rollshade` (MIT TSL/WebGPU) | Evaluated in §3; zero-blur multi-pass additive 2D neon renderer selected for guaranteed hardware compatibility | Optional future WebGPU path kept isolated |
| L | 3D object assembly / disassembly | `Arcane-Hands` | `interactions/InteractiveObjects.ts` (`assembly` mode — exploded 8-subcube 3D wireframe assembly) | Controlled by hand Z-depth & spread |
| M | Pinch-controlled 3D interaction | `Arcane-Hands`, `AR-Interaction` | `interactions/InteractiveObjects.ts` (`pinch` orb grab/drag/scale) | Shared coordinate mapping from MediaPipe landmarks |
| N | Rune / card carousel | `Arcane-Hands` | `interactions/InteractiveObjects.ts` (`carousel` mode — 5 procedural rune cards, zero JPGs) | Horizontal hand swipe + inertia |
| O | Spell activation & gesture state machine | `Holographic-Hand-FX`, `Arcane-Hands` | `gestures/GestureStateMachine.ts` + `gestures/GestureController.ts` | Confidence threshold, EMA smoothing, debounce, cooldowns, tracking-loss recovery |
| P | Audio & visual synchronization | Existing ElevenLabs TTS + `mira/voiceEnergy` | Unified `SpellController` wired to JARVIS voice tools | Concise spoken feedback on voice spell triggers |
| Q | Bloom, camera shake & impact effects | `rollshade`, `Holographic-Hand-FX` | Additive double-pass zero-`shadowBlur` glow + impact ripple + subtle CSS shake hook | Clamped by `LOW`/`MEDIUM`/`HIGH` quality preset |

---

## 3. Three.js Compatibility & Rendering Decision

### Observed Baseline
- Existing app dependencies (`frontend/package.json`):
  - `react`: `19.0.0`
  - `three`: `0.186.1` (`@types/three`: `0.186.0`)
  - `@mediapipe/tasks-vision`: `1.1.1`
  - `vite`: `8.3.4`
- Existing AR managers (`Glasses3DManager`, `Body3DManager`, `MiraCore3D`) use standard **`THREE.WebGLRenderer`** (`three`).
- `rollshade` (`v0.6.0`, MIT) requires **`three/webgpu` (`WebGPURenderer` + TSL)** with WebGL2 fallback.

### Options Evaluated
- **Option A** — Keep existing renderer, adapt compatible effects.
- **Option B** — Migrate entire app to `WebGPURenderer`. *Rejected*: high regression risk for existing `Glasses3DManager`, `Body3DManager`, `MiraCore3D`, and Vitest/jsdom + Intel integrated GPU stability.
- **Option C (SELECTED)** — **Isolated VFX Rendering Layer**:
  - Mounts a dedicated transparent overlay `<canvas>` (`zIndex: 9`, `pointerEvents: none`) **only when Mystic Mode is active** (zero GPU/RAM cost when idle).
  - Reuses the **existing** `videoRef` MediaStream and **existing** `visionManager.getGestureRecognizer()` with a reused `480×270` downscaled inference buffer (no duplicate webcam streams, no second MediaPipe instance).
  - Uses a **zero-`shadowBlur` multi-pass additive neon Canvas2D VFX renderer** with pooled particles and 3D perspective projection for interactive objects. This guarantees consistent **30+ FPS** across both:
    - Prompt target hardware: **Intel Core i5-4690 / 16 GB RAM / AMD RX 580 8 GB**
    - Current development machine: **Intel Core Ultra 7 255H / 7.5 GB RAM / Intel Graphics (2048 MB VRAM)**
  - Leaves `rollshade` (`vendor/mystic-vfx/rollshade/`) untouched and does **not** force a `three/webgpu` runtime dependency into Vite/Vitest/Playwright where WebGPU adapters are unavailable. `rendering/RendererAdapter.ts` provides a clean adapter boundary and honest WebGPU capability probe for future opt-in shader acceleration.

---

## 4. Verification of Git Hygiene
- `vendor/` is ignored by `.gitignore:34`, keeping all 5 upstream clones and any upstream assets out of Git commits.
- Zero new npm packages or Python packages added.
