/**
 * Production build asset-manifest validation and size-regression check.
 * Validates frontend/dist/ against models/manifest.json and shared/config/filter_catalog.json.
 *
 * Usage:
 *   node scripts/validate_dist_assets.mjs
 *   node scripts/validate_dist_assets.mjs --include-optional
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");
const MANIFEST_PATH = path.join(PROJECT_ROOT, "models", "manifest.json");
const FILTER_CATALOG_PATH = path.join(PROJECT_ROOT, "shared", "config", "filter_catalog.json");
const DIST_DIR = path.join(PROJECT_ROOT, "frontend", "dist");

const INCLUDE_OPTIONAL =
  process.argv.includes("--include-optional") ||
  process.env.VITE_INCLUDE_OPTIONAL_3D_ASSETS === "true";

// Regression budgets (MB) for default production build
const MAX_DIST_MB = Number(process.env.MAX_DIST_MB || (INCLUDE_OPTIONAL ? 450 : 60));
const MAX_DIST_MODELS_MB = Number(process.env.MAX_DIST_MODELS_MB || (INCLUDE_OPTIONAL ? 420 : 25));
const MAX_DIST_WASM_MB = Number(process.env.MAX_DIST_WASM_MB || 30);

function getDirSizeBytes(dirPath) {
  if (!fs.existsSync(dirPath)) return 0;
  let total = 0;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      total += getDirSizeBytes(full);
    } else if (entry.isFile()) {
      total += fs.statSync(full).size;
    }
  }
  return total;
}

function findFilesByExt(dirPath, exts, out = []) {
  if (!fs.existsSync(dirPath)) return out;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      findFilesByExt(full, exts, out);
    } else if (entry.isFile() && exts.has(path.extname(entry.name).toLowerCase())) {
      out.push(path.relative(DIST_DIR, full).replace(/\\/g, "/"));
    }
  }
  return out;
}

function toMB(bytes) {
  return bytes / (1024 * 1024);
}

function main() {
  const errors = [];
  const warnings = [];

  if (!fs.existsSync(DIST_DIR)) {
    console.error(`[FAIL] Production dist directory not found: ${DIST_DIR}`);
    process.exit(1);
  }
  if (!fs.existsSync(MANIFEST_PATH)) {
    console.error(`[FAIL] Canonical manifest not found: ${MANIFEST_PATH}`);
    process.exit(1);
  }

  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf-8"));
  const filterCatalog = JSON.parse(fs.readFileSync(FILTER_CATALOG_PATH, "utf-8"));

  // 1. Validate required MediaPipe WASM files
  const wasmDir = path.join(DIST_DIR, "wasm");
  for (const fname of manifest.mediapipe_wasm?.required_files ?? []) {
    const target = path.join(wasmDir, fname);
    if (!fs.existsSync(target) || fs.statSync(target).size === 0) {
      errors.push(`Missing required WASM asset in dist/wasm/: ${fname}`);
    }
  }

  // 2. Validate required web-served MediaPipe .task models
  for (const [key, spec] of Object.entries(manifest.models ?? {})) {
    if (!spec.web_path || !spec.required) continue;
    const rel = spec.web_path.replace(/^\/+/, "");
    const target = path.join(DIST_DIR, rel);
    if (!fs.existsSync(target) || fs.statSync(target).size === 0) {
      errors.push(`Missing required model '${key}' in dist/: ${rel}`);
    }
  }

  // 3. Validate compact MediaPipe .tflite suite models
  for (const [key, spec] of Object.entries(manifest.mediapipe_suite?.tasks ?? {})) {
    if (!spec.web_path) continue;
    const rel = spec.web_path.replace(/^\/+/, "");
    const target = path.join(DIST_DIR, rel);
    if (!fs.existsSync(target) || fs.statSync(target).size === 0) {
      warnings.push(`Missing MediaPipe suite model '${key}' in dist/: ${rel}`);
    }
  }

  // 4. Validate all frontend/public/* assets except public/models/ are physically copied into dist/
  const publicDir = path.join(PROJECT_ROOT, "frontend", "public");
  if (fs.existsSync(publicDir)) {
    const walkPublic = (dir) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (dir === publicDir && entry.name === "models") continue;
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walkPublic(full);
        } else if (entry.isFile()) {
          const rel = path.relative(publicDir, full).replace(/\\/g, "/");
          const distTarget = path.join(DIST_DIR, rel);
          if (!fs.existsSync(distTarget) || fs.statSync(distTarget).size === 0) {
            errors.push(`Missing frontend/public asset in dist/: ${rel}`);
          }
        }
      }
    };
    walkPublic(publicDir);
  }

  // 4b. Validate 2D filter overlay assets
  for (const filter of filterCatalog.filters ?? []) {
    if (filter.kind === "2d" && filter.imagePath) {
      const rel = filter.imagePath.replace(/^\/+/, "");
      const target = path.join(DIST_DIR, rel);
      if (!fs.existsSync(target) || fs.statSync(target).size === 0) {
        errors.push(`Missing 2D filter image for '${filter.id}' in dist/: ${rel}`);
      }
    }
  }

  // 5. Reject stale duplicate pose_landmarker.task in dist/models/
  const stalePose = path.join(DIST_DIR, "models", "pose_landmarker.task");
  if (fs.existsSync(stalePose)) {
    errors.push("Stale duplicate found: dist/models/pose_landmarker.task (canonical file is pose_landmarker_full.task)");
  }

  // 6. Verify optional 3D GLB/GLTF exclusion in default build (and source availability on disk)
  const bundled3D = findFilesByExt(path.join(DIST_DIR, "models"), new Set([".glb", ".gltf"]));
  if (!INCLUDE_OPTIONAL && bundled3D.length > 0) {
    errors.push(
      `Optional 3D assets unexpectedly bundled in default dist/models/ (${bundled3D.length} files): ${bundled3D.slice(0, 5).join(", ")}`
    );
  }

  let availableOptionalCount = 0;
  const expectedGlbs = manifest.optional_3d_assets?.expected_filenames ?? [];
  for (const fname of expectedGlbs) {
    if (fs.existsSync(path.join(PROJECT_ROOT, "models", fname))) {
      availableOptionalCount += 1;
    }
  }

  // 7. Size regression checks
  const totalMB = toMB(getDirSizeBytes(DIST_DIR));
  const modelsMB = toMB(getDirSizeBytes(path.join(DIST_DIR, "models")));
  const wasmMB = toMB(getDirSizeBytes(path.join(DIST_DIR, "wasm")));
  const assetsMB = toMB(getDirSizeBytes(path.join(DIST_DIR, "assets")));
  const filtersMB = toMB(getDirSizeBytes(path.join(DIST_DIR, "filters")));

  if (totalMB > MAX_DIST_MB) {
    errors.push(`Total dist/ size ${totalMB.toFixed(2)} MB exceeds budget ${MAX_DIST_MB} MB`);
  }
  if (modelsMB > MAX_DIST_MODELS_MB) {
    errors.push(`dist/models/ size ${modelsMB.toFixed(2)} MB exceeds budget ${MAX_DIST_MODELS_MB} MB`);
  }
  if (wasmMB > MAX_DIST_WASM_MB) {
    errors.push(`dist/wasm/ size ${wasmMB.toFixed(2)} MB exceeds budget ${MAX_DIST_WASM_MB} MB`);
  }

  console.log("=== Production Asset Validation ===");
  console.log(`Mode:                ${INCLUDE_OPTIONAL ? "full-optional" : "default-lean"}`);
  console.log(`dist/ total:         ${totalMB.toFixed(2)} MB (budget: ${MAX_DIST_MB} MB)`);
  console.log(`dist/models/:        ${modelsMB.toFixed(2)} MB (budget: ${MAX_DIST_MODELS_MB} MB)`);
  console.log(`dist/wasm/:          ${wasmMB.toFixed(2)} MB (budget: ${MAX_DIST_WASM_MB} MB)`);
  console.log(`dist/assets/:        ${assetsMB.toFixed(2)} MB`);
  console.log(`dist/filters/:       ${filtersMB.toFixed(3)} MB`);
  console.log(`3D assets in dist:   ${bundled3D.length}`);
  console.log(`Optional GLBs local: ${availableOptionalCount}/${expectedGlbs.length} present in models/`);
  if (!INCLUDE_OPTIONAL && !process.env.VITE_MODELS_BASE_URL) {
    warnings.push(
      "Standalone static hosting notice: 3D assets (including default activeFilter 'cowboy_hat_free.glb' and Glasses.gltf) are NOT physically in dist/. Serve /models/* via a static host/CDN (set VITE_MODELS_BASE_URL) or build with VITE_INCLUDE_OPTIONAL_3D_ASSETS=true."
    );
  }

  for (const w of warnings) {
    console.warn(`[WARN] ${w}`);
  }
  if (errors.length > 0) {
    for (const e of errors) {
      console.error(`[FAIL] ${e}`);
    }
    process.exit(1);
  }
  console.log("[PASS] All required manifest assets verified and within size budgets.");
}

main();
