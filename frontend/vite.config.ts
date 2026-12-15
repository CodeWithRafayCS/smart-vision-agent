import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";
import fs from "fs";

// Keep Vite pinned to port 5173 so it matches the backend ALLOWED_ORIGINS CORS policy
export default defineConfig({
  plugins: [
    react(),
    {
      name: "serve-root-models",
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url && req.url.startsWith("/models/")) {
            const relPath = req.url.slice("/models/".length).split("?")[0];
            const baseDir = typeof import.meta.dirname !== "undefined" ? import.meta.dirname : process.cwd();
            const rootModelPath = path.resolve(baseDir, "../models", relPath);
            if (fs.existsSync(rootModelPath) && fs.statSync(rootModelPath).isFile()) {
              if (relPath.endsWith(".glb")) {
                res.setHeader("Content-Type", "model/gltf-binary");
              }
              return fs.createReadStream(rootModelPath).pipe(res);
            }
          }
          next();
        });
      },
    },
  ],
  server: {
    port: 5173,
    strictPort: true,
    fs: {
      allow: [".."],
    },
  },
});
