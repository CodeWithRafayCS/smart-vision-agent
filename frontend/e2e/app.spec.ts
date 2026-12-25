import { expect, Page, test } from "@playwright/test";

/**
 * Installs deterministic browser-side mocks for camera getUserMedia (either permission denied
 * or a synthetic canvas video stream with track.stop() telemetry) and speechSynthesis.
 */
async function installMediaMock(page: Page, mode: "allow" | "deny"): Promise<void> {
  await page.addInitScript((mockMode) => {
    (window as unknown as Record<string, unknown>).__stoppedTracksCount = 0;

    // Neutralize Web Speech synthesis to keep headless test silent & fast
    Object.defineProperty(window, "speechSynthesis", {
      value: {
        getVoices: () => [],
        speak: () => {},
        cancel: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
      },
      configurable: true,
    });

    const fakeMediaDevices = {
      getUserMedia: async () => {
        if (mockMode === "deny") {
          const err = new Error("Permission denied");
          err.name = "NotAllowedError";
          throw err;
        }

        const c = document.createElement("canvas");
        c.width = 640;
        c.height = 360;
        const ctx = c.getContext("2d");
        if (ctx) {
          ctx.fillStyle = "#0f172a";
          ctx.fillRect(0, 0, 640, 360);
        }
        const stream = c.captureStream(15);
        for (const track of stream.getTracks()) {
          const origStop = track.stop.bind(track);
          track.stop = () => {
            const w = window as unknown as Record<string, number>;
            w.__stoppedTracksCount = (w.__stoppedTracksCount || 0) + 1;
            origStop();
          };
        }
        return stream;
      },
    };

    Object.defineProperty(navigator, "mediaDevices", {
      value: fakeMediaDevices,
      configurable: true,
    });
  }, mode);
}

/**
 * Intercepts backend API routes so E2E workflow tests run deterministically without
 * requiring an external uvicorn process or downloading runtime ML binaries.
 */
async function mockBackendRoutes(page: Page) {
  let detectCalls = 0;
  let detectBehavior: "ok" | "503" | "500_then_ok" = "ok";

  await page.route("**/health", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        service: "Smart Vision Agent API",
        version: "0.1.0",
        object_model_ready: detectBehavior === "ok",
        object_model_status: detectBehavior === "ok" ? "ready" : "missing",
        object_model_error: null,
        ocr_ready: true,
        ocr_status: "ready",
        ocr_engine: "windows_winrt_ocr",
        ocr_warmed_up: true,
        ocr_warmup_latency_ms: 120.0,
        ocr_confidence_supported: false,
        ocr_continuous_interval_ms: 900,
        allow_cloud_vision: false,
        active_sessions: 1,
      }),
    });
  });

  await page.route("**/agent/tts", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "unavailable",
        audio_base64: "",
        mime_type: "audio/wav",
        latency_ms: 1.0,
      }),
    });
  });

  await page.route("**/agent/command", async (route) => {
    const reqBody = route.request().postDataJSON() as { text: string; session_id?: string };
    const text = (reqBody.text || "").toLowerCase();

    if (text.includes("which sunglasses")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "ok",
          session_id: reqBody.session_id || "default",
          speech: "I have multiple eyewear options: Classic 3D Glasses, Low-Poly Sunglasses, and 2D Sunglasses.",
          action: null,
          actions: [],
          action_executed: false,
          latency_ms: 1.5,
        }),
      });
      return;
    }

    if (text.includes("cowboy hat") && text.includes("bigger")) {
      const a1 = {
        tool: "set_filter",
        parameters: { filter_id: "cowboy_hat" },
        confirmed_speech: "Putting on Cowboy Hat.",
      };
      const a2 = {
        tool: "change_filter_scale",
        parameters: { scale: 1.15 },
        confirmed_speech: "Increased size.",
      };
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "ok",
          session_id: reqBody.session_id || "default",
          speech: "Sure, putting on the Cowboy Hat for you and increasing its size.",
          action: a1,
          actions: [a1, a2],
          action_executed: true,
          latency_ms: 2.1,
        }),
      });
      return;
    }

    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        session_id: reqBody.session_id || "default",
        speech: "Command received.",
        action: null,
        actions: [],
        action_executed: false,
        latency_ms: 1.0,
      }),
    });
  });

  await page.route("**/vision/ocr", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        available: true,
        engine: "windows_winrt_ocr",
        language: "en-US",
        text: "SMART VISION GUIDE",
        lines: ["SMART VISION GUIDE"],
        blocks: [],
        document: {
          status: "ok",
          raw_text: "SMART VISION GUIDE",
          normalized_text: "SMART VISION GUIDE",
          lines: [{ text: "SMART VISION GUIDE", box: null, height: 0.06, word_count: 3 }],
          paragraphs: [{ text: "SMART VISION GUIDE", lines: ["SMART VISION GUIDE"], box: null }],
          classification: {
            type: "notice_sign",
            display_name: "Notice / Sign",
            confidence: "moderate",
            indicators: ["short_uppercase_banner"],
          },
          key_info: {
            headings: ["SMART VISION GUIDE"],
            dates: ["12/23/2026"],
            amounts: [],
            total_amount: null,
            emails: [],
            phones: [],
            key_values: [],
          },
          summary: "Appears to be a Notice / Sign (moderate heuristic confidence).",
          unreadable_notes: [],
          interpretation_is_inferred: true,
        },
        confidence_supported: false,
        average_confidence: null,
        quality_warnings: [],
        latency_ms: 14.2,
      }),
    });
  });

  await page.route("**/vision/scene", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        mode: "local_inference",
        answer: "Detected Items: Book (91%). Book is in the foreground (middle-center).",
        summary: "Detected Items: Book (91%). Book is in the foreground (middle-center).",
        detections: [],
        ocr: {
          status: "ok",
          available: true,
          engine: "windows_winrt_ocr",
          language: "en-US",
          text: "SMART VISION GUIDE",
          lines: ["SMART VISION GUIDE"],
          blocks: [],
        },
        scene: {
          facts: { detected_objects: [], object_count: 1, lighting: "normal", mean_luma: 120 },
          activity_inference: {
            label: "reading_or_study",
            hypothesis: "Reading or study activity is suggested (inferred).",
            evidence_classes: ["book"],
            certainty: "inferred_low",
            is_inferred: true,
          },
          temporal_changes: {
            has_previous: false,
            changed: false,
            newly_detected: [],
            missing: [],
            repositioned: [],
            unchanged_count: 0,
            uncertain_due_to_camera_motion: false,
            uncertain_count: 0,
            summary: "First scene observation in this session.",
          },
          spatial_relationships: ["Book is in the foreground (middle-center)."],
          inferred_summary: "Detected Items: Book (91%).",
          summary: "Detected Items: Book (91%).",
        },
        latency_ms: 21.0,
      }),
    });
  });

  await page.route("**/vision/memory/clear", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ status: "ok", session_id: "e2e-session", cleared: true }),
    });
  });

  await page.route("**/detect/objects", async (route) => {
    detectCalls += 1;
    if (detectBehavior === "503") {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({
          detail: {
            error: "model_unavailable",
            model_status: "missing",
            message: "Local YOLO weight missing",
          },
        }),
      });
      return;
    }

    if (detectBehavior === "500_then_ok" && detectCalls === 1) {
      await route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Temporary inference hiccup" }),
      });
      return;
    }

    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        session_id: "e2e-session",
        detections: [
          {
            label: "bottle",
            confidence: 0.9,
            track_id: 1,
            movement_direction: "right",
            track_state: "active",
            box: { x1: 0.3, y1: 0.3, x2: 0.6, y2: 0.8, pixel_x1: 192, pixel_y1: 108, pixel_x2: 384, pixel_y2: 288 },
          },
        ],
        tracks: [
          {
            track_id: 1,
            label: "bottle",
            confidence: 0.9,
            box: { x1: 0.3, y1: 0.3, x2: 0.6, y2: 0.8, pixel_x1: 192, pixel_y1: 108, pixel_x2: 384, pixel_y2: 288 },
            region: "middle-center",
            movement_direction: "right",
            state: "active",
            missed_frames: 0,
            first_seen_at: 100,
            last_seen_at: 101,
          },
        ],
        events: [
          {
            event: "appeared",
            label: "bottle",
            track_id: 1,
            region: "middle-center",
            certainty: "observed",
            timestamp: 101,
            description: "Bottle (#1) appeared in middle-center",
          },
        ],
        camera_motion_detected: false,
        inventory: {
          total_count: 1,
          by_class: [
            {
              label: "bottle",
              display_name: "Bottle",
              count: 1,
              regions: ["middle-center"],
              track_ids: [1],
              max_confidence: 0.9,
              knowledge_known: true,
              purpose: "Commonly used for storing, carrying, and pouring liquids.",
              characteristics: ["cylindrical body with tapered neck or cap"],
            },
          ],
          near_pairs: [],
        },
        count: 1,
        latency_ms: 8.5,
      }),
    });
  });

  return {
    getDetectCalls: () => detectCalls,
    resetDetectCalls: () => {
      detectCalls = 0;
    },
    setDetectBehavior: (next: "ok" | "503" | "500_then_ok") => {
      detectBehavior = next;
    },
  };
}

test.describe("Smart Vision Agent MIRA-HUD E2E Workflows", () => {
  test("startup MIRA-HUD renders, overview/dial/vision drawers work, and camera denial is reported cleanly", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));

    await installMediaMock(page, "deny");
    await mockBackendRoutes(page);
    await page.goto("/");

    await expect(page.getByText("JARVIS · OVERVIEW")).toBeVisible();
    await expect(page.getByText("ONLINE", { exact: true })).toBeVisible();
    await expect(page.getByText("CAM STANDBY", { exact: true })).toBeVisible();
    await expect(page.getByText("STANDBY", { exact: true })).toBeVisible();

    // Design dial drawer opens and previews states
    await page.getByRole("button", { name: /Design dial/i }).click();
    await expect(page.getByRole("dialog", { name: /Design dial/i })).toBeVisible();
    await page.getByRole("button", { name: /Close dial/i }).click();
    await expect(page.getByRole("dialog", { name: /Design dial/i })).toHaveCount(0);

    // Overview panel expands cleanly
    await page.getByRole("button", { name: /Toggle JARVIS overview panel/i }).click();
    await expect(page.getByRole("button", { name: /AR Filters · Objects · OCR/i })).toBeVisible();
    await page.getByRole("button", { name: /Toggle JARVIS overview panel/i }).click();

    // Open Camera denied reports clean toast and stays in standby
    await page.getByRole("button", { name: /^Open Camera$/i }).click();
    await expect(page.getByRole("alert")).toContainText(/Camera permission was denied/i);
    await expect(page.getByText("CAM STANDBY", { exact: true })).toBeVisible();

    // Open Vision / AR drawer and verify responsive .filter-pills-bar wrapping at 651x634 and 375x667
    await page.getByRole("button", { name: /^Vision \/ AR$/i }).click();
    await expect(page.getByRole("region", { name: /Vision and AR Controls/i })).toBeVisible();

    for (const vp of [
      { width: 651, height: 634 },
      { width: 375, height: 667 },
    ]) {
      await page.setViewportSize(vp);
      const metrics = await page.evaluate(() => {
        const bar = document.querySelector(".filter-pills-bar") as HTMLElement | null;
        return bar
          ? {
              scrollW: bar.scrollWidth,
              clientW: bar.clientWidth,
              flexWrap: getComputedStyle(bar).flexWrap,
            }
          : null;
      });
      expect(metrics).not.toBeNull();
      expect(metrics!.flexWrap).toBe("wrap");
      expect(metrics!.scrollW).toBeLessThanOrEqual(metrics!.clientW + 1);
    }

    expect(errors).toEqual([]);
  });

  test("camera init, mode/filter switching, tracking, OCR, gesture panel, and cleanup", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));

    await installMediaMock(page, "allow");
    const backend = await mockBackendRoutes(page);
    await page.goto("/");

    // 1. Open mock camera via top-right pill -> CAM LIVE status + Close Camera button
    await page.getByRole("button", { name: /^Open Camera$/i }).click();
    await expect(page.getByText("CAM LIVE", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: /^Close Camera$/i })).toBeVisible();

    // 2. Open Vision / AR drawer, check AR tracking status badge & 2D filter selection
    await page.getByRole("button", { name: /^Vision \/ AR$/i }).click();
    await expect(page.getByLabel("AR tracking status")).toBeVisible();
    await page.getByRole("button", { name: /2D Sunglasses/i }).click();
    await expect(page.getByRole("button", { name: /2D Sunglasses/i })).toHaveClass(/selected/);

    // 3. Switch to objects mode with transient 500 -> automatic recovery to 200 clears warning and shows tracking events
    backend.setDetectBehavior("500_then_ok");
    await page.getByRole("tab", { name: /Object Recognition/i }).click();
    await expect(page.getByRole("alert")).toContainText(/retrying/i);
    await expect(page.getByRole("alert")).toHaveCount(0, { timeout: 5000 });
    await expect(page.getByRole("button", { name: /Track IDs: ON \(1\)/i })).toBeVisible();
    await expect(page.getByRole("region", { name: /Object Inventory Summary/i })).toContainText(
      /Bottle ×1 \(middle-center\)/i
    );
    await expect(page.getByText(/Bottle \(#1\) appeared in middle-center/i).first()).toBeVisible();
    await page.getByRole("button", { name: /Clear Memory/i }).click();
    await expect(page.getByRole("button", { name: /Track IDs: ON \(0\)/i })).toBeVisible();

    // 4. Opt-in throttled continuous OCR displays live output + honest WinRT N/A confidence
    await expect(page.getByLabel("OCR readiness status")).toContainText(/OCR: READY \(windows_winrt_ocr\)/i);
    await page.getByRole("button", { name: /Continuous OCR: OFF/i }).click();
    const liveOcrRegion = page.getByRole("region", { name: /Continuous OCR Output/i });
    await expect(liveOcrRegion).toContainText("SMART VISION GUIDE", { timeout: 4000 });
    await expect(liveOcrRegion).toContainText(/Confidence N\/A \(windows_winrt_ocr\)/i);
    await page.getByRole("button", { name: /Continuous OCR: ON/i }).click();
    await expect(liveOcrRegion).toHaveCount(0);

    // 5. Switch to preview -> confirm polling stops
    await page.getByRole("tab", { name: /Camera Preview/i }).click();
    await page.waitForTimeout(150);
    const callsInPreview = backend.getDetectCalls();
    await page.waitForTimeout(600);
    expect(backend.getDetectCalls()).toBe(callsInPreview);

    // 6. Verify 503 pauses repeated requests inside backoff window
    backend.resetDetectCalls();
    backend.setDetectBehavior("503");
    await page.getByRole("tab", { name: /Object Recognition/i }).click();
    await expect(page.getByRole("alert")).toContainText(/retrying in 15s/i);
    const callsOn503 = backend.getDetectCalls();
    await page.waitForTimeout(800);
    expect(backend.getDetectCalls()).toBe(callsOn503);

    // 7. Hand Gestures safe control panel: defaults OFF, toggles ON/ACTIVE, remaps & resets cleanly
    await page.getByRole("tab", { name: /Hand Gestures/i }).click();
    const gesturePanel = page.getByRole("region", { name: /Gesture Control Panel/i });
    await expect(gesturePanel).toBeVisible();
    await expect(gesturePanel).toContainText("DISABLED");
    await expect(gesturePanel).toContainText(/Allowlisted in-app UI actions only/i);
    await page.getByRole("button", { name: /Gesture Control: OFF/i }).click();
    await expect(gesturePanel).toContainText("ACTIVE");
    const peaceSelect = page.getByLabel("Action for Peace");
    await peaceSelect.selectOption("scroll_down");
    await expect(peaceSelect).toHaveValue("scroll_down");
    await page.getByRole("button", { name: /Reset Mappings/i }).click();
    await expect(peaceSelect).toHaveValue("next_filter");
    await page.getByRole("button", { name: /Gesture Control: ON/i }).click();
    await expect(gesturePanel).toContainText("DISABLED");

    // 8. Close camera -> hardware/mock MediaStreamTrack.stop() invoked cleanly
    await page.getByRole("button", { name: /^Close Camera$/i }).click();
    await expect(page.getByText("CAM STANDBY", { exact: true })).toBeVisible();
    const stoppedCount = await page.evaluate(
      () => (window as unknown as Record<string, number>).__stoppedTracksCount
    );
    expect(stoppedCount).toBeGreaterThanOrEqual(1);
    expect(errors).toEqual([]);
  });

  test("standalone Vercel frontend mode works with zero backend (404 APIs, zero 3D GLB errors, local JARVIS & Studio)", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));

    await installMediaMock(page, "allow");
    // Install mock Web Speech SpeechRecognition + microphone stream to test voice-first JARVIS with zero backend
    await page.addInitScript(() => {
      const origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = async (constraints) => {
        if (constraints && typeof constraints === "object" && "audio" in constraints && constraints.audio && !constraints.video) {
          const ctx = new AudioContext();
          const dest = ctx.createMediaStreamDestination();
          return dest.stream;
        }
        return origGUM(constraints);
      };

      (window as unknown as Record<string, unknown>).SpeechRecognition = class {
        continuous = false;
        interimResults = true;
        lang = "en-US";
        maxAlternatives = 3;
        onstart: (() => void) | null = null;
        onresult: ((e: unknown) => void) | null = null;
        onend: (() => void) | null = null;
        onerror: ((e: unknown) => void) | null = null;
        start() {
          this.onstart?.();
          setTimeout(() => {
            this.onresult?.({
              resultIndex: 0,
              results: [
                Object.assign([{ transcript: "open camera and put on cowboy hat", confidence: 0.98 }], {
                  isFinal: true,
                }),
              ],
            });
          }, 80);
        }
        stop() {
          this.onend?.();
        }
      };
    });

    // Simulate static Vercel deployment where all backend API endpoints return 404
    await page.route("**/health", (route) => route.fulfill({ status: 404, body: "Not Found" }));
    await page.route("**/agent/**", (route) => route.fulfill({ status: 404, body: "Not Found" }));
    await page.route("**/vision/**", (route) => route.fulfill({ status: 404, body: "Not Found" }));
    await page.route("**/detect/**", (route) => route.fulfill({ status: 404, body: "Not Found" }));

    await page.goto("/");

    // HUD reports ONLINE via Browser Standalone Engine with zero error alert banners
    await expect(page.getByText("ONLINE", { exact: true })).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);

    // Tap center Orb to speak "open camera and put on cowboy hat" -> executes locally without backend!
    await page.getByRole("button", { name: /Start hands-free voice listening/i }).click();
    await expect(page.getByText("CAM LIVE", { exact: true })).toBeVisible({ timeout: 5000 });
    await expect(page.getByRole("alert")).toHaveCount(0);

    // Open Vision / AR drawer -> Creative Studio & Mystic VFX work cleanly with zero backend
    await page.getByRole("button", { name: /^Vision \/ AR$/i }).click();
    await page.getByRole("button", { name: /^Air Strings$/i }).click();
    await expect(page.getByRole("button", { name: "● Air Strings" })).toHaveClass(/active/);
    await expect(page.getByRole("button", { name: "Exit Air Strings" })).toBeVisible();
    await page.getByRole("button", { name: /Mystic VFX/i }).click();
    await expect(page.getByRole("button", { name: /^Close Camera$/i })).toBeVisible();

    await page.getByRole("button", { name: /^Close Camera$/i }).click();
    await expect(page.getByText("CAM STANDBY", { exact: true })).toBeVisible();
    expect(errors).toEqual([]);
  });
});
