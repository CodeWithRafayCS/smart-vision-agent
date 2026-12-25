import { afterEach, describe, expect, it, vi } from "vitest";
import {
  analyzeSceneFrame,
  clearVisualMemoryRequest,
  detectObjectsInFrame,
  extractTextFromFrame,
  fetchBackendHealth,
  fetchVisualMemory,
  getOrCreateSessionId,
  resolveApiBaseUrl,
  sendJarvisCommand,
} from "../api/client";

describe("API client", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    window.sessionStorage.clear();
  });

  it("resolves VITE_API_BASE_URL when set and strips trailing slashes", () => {
    vi.stubEnv("VITE_API_BASE_URL", "https://vision.example.com///");
    expect(resolveApiBaseUrl()).toBe("https://vision.example.com");
  });

  it("persists a single session_id in sessionStorage and falls back safely when blocked", () => {
    const first = getOrCreateSessionId();
    const second = getOrCreateSessionId();
    expect(first).toBeTruthy();
    expect(second).toBe(first);

    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("SecurityError");
    });
    const fallbackA = getOrCreateSessionId();
    const fallbackB = getOrCreateSessionId();
    expect(fallbackA).toBeTruthy();
    expect(fallbackB).toBe(fallbackA);
  });

  it("includes session_id in sendJarvisCommand POST body", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        status: "ok",
        speech: "Hello",
        action: null,
        actions: [],
        action_executed: false,
        latency_ms: 2.1,
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    await sendJarvisCommand("Put on cowboy hat", "none", 1.0, "filters", "classic_black");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0];
    const body = JSON.parse(init.body);
    expect(body.session_id).toBe(getOrCreateSessionId());
    expect(body.text).toBe("Put on cowboy hat");
  });

  it("throws structured ApiHttpError on HTTP 503 and propagates backend offline errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 503,
        json: async () => ({
          detail: {
            error: "model_unavailable",
            model_status: "missing",
            message: "YOLO weights missing",
          },
        }),
      })
    );

    await expect(detectObjectsInFrame("AAAA", 0.3)).rejects.toMatchObject({
      name: "ApiHttpError",
      status: 503,
      code: "model_unavailable",
    });

    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(fetchBackendHealth()).rejects.toThrow("Failed to fetch");
  });

  it("calls /vision/ocr and /vision/scene endpoints cleanly", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          status: "ok",
          available: true,
          engine: "windows_winrt_ocr",
          language: "en-US",
          text: "BOOK TITLE",
          lines: ["BOOK TITLE"],
          blocks: [],
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          status: "ok",
          answer: "Detected Book.",
          summary: "Detected Book.",
          detections: [],
        }),
      });
    vi.stubGlobal("fetch", fetchMock);

    const ocr = await extractTextFromFrame("AAAA", "en-US");
    expect(ocr.text).toBe("BOOK TITLE");
    expect(fetchMock.mock.calls[0][0]).toContain("/vision/ocr");

    const scene = await analyzeSceneFrame("AAAA", "Describe scene", true);
    expect(scene.summary).toBe("Detected Book.");
    expect(fetchMock.mock.calls[1][0]).toContain("/vision/scene");
  });

  it("fetches and clears session-scoped visual memory cleanly", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          status: "ok",
          session_id: getOrCreateSessionId(),
          active_tracks: [],
          occluded_tracks: [],
          recent_objects: [],
          events: [],
          camera_motion_detected: false,
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          status: "ok",
          session_id: getOrCreateSessionId(),
          cleared: true,
        }),
      });
    vi.stubGlobal("fetch", fetchMock);

    const mem = await fetchVisualMemory();
    expect(mem.active_tracks).toEqual([]);
    expect(fetchMock.mock.calls[0][0]).toContain("/vision/memory?session_id=");

    const cleared = await clearVisualMemoryRequest();
    expect(cleared.cleared).toBe(true);
    expect(fetchMock.mock.calls[1][0]).toContain("/vision/memory/clear");
  });
});
