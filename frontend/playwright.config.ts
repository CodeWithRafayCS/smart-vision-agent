import os from "os";
import path from "path";
import { defineConfig } from "@playwright/test";

const PREVIEW_PORT = process.env.PLAYWRIGHT_PORT || "5173";
const PREVIEW_HOST = process.env.PLAYWRIGHT_HOST || "127.0.0.1";
const PREVIEW_URL = `http://${PREVIEW_HOST}:${PREVIEW_PORT}`;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  fullyParallel: false,
  workers: 1,
  reporter: "list",
  outputDir: path.join(os.tmpdir(), "smart-vision-playwright-results"),
  use: {
    baseURL: PREVIEW_URL,
    channel: "msedge",
    headless: true,
    trace: "off",
    screenshot: "off",
    video: "off",
  },
  webServer: {
    command: `node node_modules/vite/bin/vite.js preview --host ${PREVIEW_HOST} --port ${PREVIEW_PORT} --strictPort`,
    url: PREVIEW_URL,
    reuseExistingServer: !process.env.CI,
    timeout: 20_000,
  },
});
