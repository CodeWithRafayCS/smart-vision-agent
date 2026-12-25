/**
 * Lightweight Node ESM model fetcher for clean Vercel / CI frontend builds.
 * Downloads only the required web MediaPipe `.task` and `.tflite` runtime assets
 * listed in `models/manifest.json` when missing from disk, leaving existing local
 * files untouched. Large optional 3D GLBs and backend YOLO weights are skipped.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");
const MANIFEST_PATH = path.join(PROJECT_ROOT, "models", "manifest.json");

async function downloadIfMissing(entryName, spec) {
  if (!spec?.local_path || !spec?.web_path || !spec?.url) return;
  const dest = path.join(PROJECT_ROOT, spec.local_path);
  if (fs.existsSync(dest) && fs.statSync(dest).size > 0) {
    console.log(`[ok] ${entryName}: ${spec.local_path}`);
    return;
  }

  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const tmpDest = `${dest}.tmp`;
  console.log(`[fetch] ${entryName}: downloading ${spec.local_path}...`);

  const response = await fetch(spec.url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} downloading ${spec.url}`);
  }
  const buffer = Buffer.from(await response.arrayBuffer());
  fs.writeFileSync(tmpDest, buffer);
  fs.renameSync(tmpDest, dest);
  console.log(`[saved] ${entryName}: ${(buffer.length / (1024 * 1024)).toFixed(2)} MB`);
}

async function main() {
  if (!fs.existsSync(MANIFEST_PATH)) {
    throw new Error(`Manifest not found: ${MANIFEST_PATH}`);
  }
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf-8"));

  const targets = [
    ...Object.entries(manifest.models ?? {}).filter(([, spec]) => spec?.required && spec?.web_path),
    ...Object.entries(manifest.mediapipe_suite?.tasks ?? {}).filter(([, spec]) => spec?.web_path),
  ];

  for (const [name, spec] of targets) {
    await downloadIfMissing(name, spec);
  }
}

main().catch((err) => {
  console.error("[provision_web_models] Failed:", err);
  process.exit(1);
});
