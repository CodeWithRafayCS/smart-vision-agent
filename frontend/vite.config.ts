import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";
import fs from "fs";

const BASE_DIR = typeof import.meta.dirname !== "undefined" ? import.meta.dirname : process.cwd();
const ROOT_MODELS_DIR = path.resolve(BASE_DIR, "../models");
const ROOT_GLASSES_DIR = path.resolve(BASE_DIR, "../glasses");
const MANIFEST_PATH = path.join(ROOT_MODELS_DIR, "manifest.json");
const PUBLIC_DIR = path.resolve(BASE_DIR, "public");
const MEDIAPIPE_WASM_DIR = path.resolve(BASE_DIR, "node_modules/@mediapipe/tasks-vision/wasm");
const DIST_DIR = path.resolve(BASE_DIR, "dist");
const INCLUDE_OPTIONAL_3D_ASSETS = process.env.VITE_INCLUDE_OPTIONAL_3D_ASSETS === "true";

interface ModelManifest {
  mediapipe_wasm?: {
    required_files?: string[];
  };
  models?: Record<string, { web_path?: string; local_path?: string; required?: boolean }>;
  mediapipe_suite?: {
    tasks?: Record<string, { web_path?: string; local_path?: string }>;
  };
  optional_3d_assets?: {
    expected_filenames?: string[];
  };
}

function loadModelManifest(): ModelManifest {
  if (!fs.existsSync(MANIFEST_PATH)) {
    throw new Error(`Canonical model manifest not found: ${MANIFEST_PATH}`);
  }
  return JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf-8")) as ModelManifest;
}

function copySingleFile(srcPath: string, destPath: string): void {
  if (!fs.existsSync(srcPath) || !fs.statSync(srcPath).isFile()) return;
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  fs.copyFileSync(srcPath, destPath);
}

function copyPublicExcludingModels(srcDir: string, destDir: string): void {
  if (!fs.existsSync(srcDir)) return;
  fs.mkdirSync(destDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (srcDir === PUBLIC_DIR && entry.name === "models") continue;
    const srcPath = path.join(srcDir, entry.name);
    const destPath = path.join(destDir, entry.name);
    if (entry.isDirectory()) {
      copyDirectoryFiles(srcPath, destPath);
    } else if (entry.isFile()) {
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

function resolveModelRequestFile(urlRelPath: string): string | null {
  const primary = resolveSafeFile(ROOT_MODELS_DIR, urlRelPath);
  if (primary) return primary;
  const cleanRel = urlRelPath.replace(/^[/\\]+/, "");
  if (cleanRel.startsWith("glasses/")) {
    return resolveSafeFile(ROOT_GLASSES_DIR, cleanRel.slice("glasses/".length));
  }
  return null;
}

function createVisionAssetMiddleware() {
  return (req: { url?: string; method?: string }, res: { setHeader: (k: string, v: string) => void; statusCode: number; end: () => void }, next: () => void) => {
    if (!req.url) return next();
    const urlPath = req.url.split("?")[0];

    let targetFile: string | null = null;
    if (urlPath.startsWith("/models/")) {
      targetFile = resolveModelRequestFile(urlPath.slice("/models/".length));
    } else if (urlPath.startsWith("/wasm/")) {
      targetFile = resolveSafeFile(MEDIAPIPE_WASM_DIR, urlPath.slice("/wasm/".length));
    }

    if (targetFile) {
      const mime = MIME_BY_EXT[path.extname(targetFile).toLowerCase()];
      if (mime) res.setHeader("Content-Type", mime);
      if (req.method === "HEAD") {
        res.statusCode = 200;
        res.end();
        return;
      }
      return fs.createReadStream(targetFile).pipe(res as unknown as NodeJS.WritableStream);
    }
    next();
  };
}

const MIME_BY_EXT: Record<string, string> = {
  ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json",
  ".task": "application/octet-stream",
  ".tflite": "application/octet-stream",
  ".patt": "text/plain; charset=utf-8",
  ".hiro": "text/plain; charset=utf-8",
  ".kanji": "text/plain; charset=utf-8",
  ".dat": "application/octet-stream",
  ".fset": "application/octet-stream",
  ".fset3": "application/octet-stream",
  ".iset": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".json": "application/json",
  ".wasm": "application/wasm",
  ".js": "application/javascript; charset=utf-8",
};

function resolveSafeFile(rootDir: string, rawRelPath: string): string | null {
  let relPath = rawRelPath;
  try {
    relPath = decodeURIComponent(rawRelPath);
  } catch {
    return null;
  }
  const cleanRel = relPath.replace(/^[/\\]+/, "");
  const resolved = path.resolve(rootDir, cleanRel);
  const rootWithSep = rootDir.endsWith(path.sep) ? rootDir : rootDir + path.sep;
  if (!resolved.startsWith(rootWithSep)) {
    return null;
  }
  if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
    return resolved;
  }
  return null;
}

function copyDirectoryFiles(srcDir: string, destDir: string, allowedExts?: Set<string>): void {
  if (!fs.existsSync(srcDir)) return;
  fs.mkdirSync(destDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    const srcPath = path.join(srcDir, entry.name);
    const destPath = path.join(destDir, entry.name);
    if (entry.isDirectory()) {
      copyDirectoryFiles(srcPath, destPath, allowedExts);
    } else if (entry.isFile()) {
      const ext = path.extname(entry.name).toLowerCase();
      if (!allowedExts || allowedExts.has(ext)) {
        fs.copyFileSync(srcPath, destPath);
      }
    }
  }
}

function localVisionAssetsPlugin(): Plugin {
  return {
    name: "serve-and-bundle-local-vision-assets",
    configureServer(server) {
      server.middlewares.use(createVisionAssetMiddleware());
    },
    configurePreviewServer(server) {
      // Serve canonical /models/* (including on-demand optional 3D GLBs) and /wasm/* in preview mode
      server.middlewares.use(createVisionAssetMiddleware());
    },
    closeBundle() {
      const manifest = loadModelManifest();
      const distModelsDir = path.join(DIST_DIR, "models");
      const distWasmDir = path.join(DIST_DIR, "wasm");

      // 1. Copy all frontend/public/* assets except public/models/ (prevents copyPublicDir: false from skipping future favicons/logos/audio)
      copyPublicExcludingModels(PUBLIC_DIR, DIST_DIR);

      // 2. Copy only mandatory MediaPipe WASM files listed in models/manifest.json
      const requiredWasmFiles = manifest.mediapipe_wasm?.required_files ?? [];
      for (const filename of requiredWasmFiles) {
        copySingleFile(path.join(MEDIAPIPE_WASM_DIR, filename), path.join(distWasmDir, filename));
      }

      // 3. Copy canonical manifest.json for runtime verification / tooling
      copySingleFile(MANIFEST_PATH, path.join(distModelsDir, "manifest.json"));

      // 4. Copy required web-served MediaPipe .task models from models/manifest.json
      for (const spec of Object.values(manifest.models ?? {})) {
        if (!spec.web_path || !spec.required) continue;
        const rel = spec.web_path.replace(/^\/models\//, "");
        copySingleFile(path.join(ROOT_MODELS_DIR, rel), path.join(distModelsDir, rel));
      }

      // 5. Copy compact MediaPipe .tflite models (selfie segmenter + blaze face) for offline hub support
      for (const spec of Object.values(manifest.mediapipe_suite?.tasks ?? {})) {
        if (!spec.web_path) continue;
        const rel = spec.web_path.replace(/^\/models\//, "");
        copySingleFile(path.join(ROOT_MODELS_DIR, rel), path.join(distModelsDir, rel));
      }

      // 6. Copy compact AR.js calibration/marker/NFT assets (~0.87 MB) for offline AR.js mode
      copyDirectoryFiles(
        path.join(ROOT_MODELS_DIR, "arjs"),
        path.join(distModelsDir, "arjs"),
        new Set([".patt", ".hiro", ".kanji", ".dat", ".fset", ".fset3", ".iset", ".png"])
      );

      // 7. Optional 3D GLB/GLTF accessories are excluded by default (~368.6 MB) and served on demand.
      //    Set VITE_INCLUDE_OPTIONAL_3D_ASSETS=true to bundle them into dist/models/ for full static offline deploys.
      if (INCLUDE_OPTIONAL_3D_ASSETS) {
        for (const filename of manifest.optional_3d_assets?.expected_filenames ?? []) {
          copySingleFile(path.join(ROOT_MODELS_DIR, filename), path.join(distModelsDir, filename));
        }
        copyDirectoryFiles(ROOT_GLASSES_DIR, path.join(distModelsDir, "glasses"), new Set([".gltf", ".glb", ".bin", ".jpg", ".jpeg", ".png"]));
      }
    },
  };
}

// Keep Vite pinned to port 5173 so it matches the backend ALLOWED_ORIGINS CORS policy
export default defineConfig({
  plugins: [react(), localVisionAssetsPlugin()],
  define: {
    __OPTIONAL_3D_MODELS_HOSTED__: JSON.stringify(
      INCLUDE_OPTIONAL_3D_ASSETS || Boolean(process.env.VITE_MODELS_BASE_URL?.trim())
    ),
  },
  build: {
    // Avoid blindly copying ~419 MB of duplicate/optional assets from frontend/public/models/.
    // Required runtime assets (filters, WASM, MediaPipe models, AR.js markers) are copied explicitly from manifest.json.
    copyPublicDir: false,
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: "vendor-three", test: /node_modules[\\/]three[\\/]/ },
            { name: "vendor-mediapipe", test: /node_modules[\\/]@mediapipe[\\/]/ },
            { name: "vendor-react", test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/ },
          ],
        },
      },
    },
  },
  server: {
    port: 5173,
    strictPort: true,
    fs: {
      allow: [".."],
    },
  },
});
