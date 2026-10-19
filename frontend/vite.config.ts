import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Keep Vite pinned to port 5173 so it matches the backend ALLOWED_ORIGINS CORS policy
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
  },
});
