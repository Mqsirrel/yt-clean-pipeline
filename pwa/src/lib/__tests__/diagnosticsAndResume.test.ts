import { afterEach, describe, expect, it, vi } from "vitest";
import {
  clearDiagLogs,
  collectAsyncEnvironmentExtras,
  createDiagRunId,
  formatAgentDiagnosticReportAsync,
  formatDiagnosticReport,
  formatDiagnosticReportAsync,
  getDiagEntries,
  getDiagRuns,
  logDiag,
  resetCachedDiagEnvForTests,
  saveDiagnosticReportTxt,
} from "../diagnostics.ts";
import {
  clearPendingCloudJob,
  loadPendingCloudJob,
  savePendingCloudJob,
} from "../pendingCloudJob.ts";
import {
  clearLocalCheckpoint,
  loadLocalCheckpoint,
  saveLocalCheckpoint,
  type LocalCheckpoint,
} from "../localCheckpoint.ts";
import { resolveResumeCheckpointModel } from "../providers/deviceProvider.ts";
import { createVisibilityPauseTracker } from "../media/streamHelpers.ts";
import {
  b64uEncode,
  encryptWebPushPayload,
  isAllowedPushEndpoint,
  sealPushSubscription,
  signVapidJwt,
  unsealPushSubscription,
} from "../webPushCrypto.ts";

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear: () => store.clear(),
    getItem: (k: string) => store.get(k) ?? null,
    key: (i: number) => Array.from(store.keys())[i] ?? null,
    removeItem: (k: string) => {
      store.delete(k);
    },
    setItem: (k: string, v: string) => {
      store.set(k, v);
    },
  };
}

describe("diagnostics, pendingCloudJob, localCheckpoint & webPushCrypto", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    resetCachedDiagEnvForTests();
    delete (globalThis as { localStorage?: Storage }).localStorage;
  });

  it("caps diagnostic logs, strips filename/token keys, and redacts inline hf tokens", () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    clearDiagLogs();

    const runId = createDiagRunId();
    expect(runId.startsWith("r_")).toBe(true);

    for (let i = 0; i < 140; i++) {
      logDiag("chunk_progress", {
        idx: i,
        runId,
        fileName: "secret_video.mp4",
        hfToken: "hf_secret_abc",
        note: "Bearer hf_inline_token_123456 ok",
      });
    }

    const entries = getDiagEntries();
    expect(entries.length).toBeLessThanOrEqual(120);
    expect(entries.at(-1)?.data?.idx).toBe(139);
    expect(entries.at(-1)?.data?.runId).toBe(runId);
    expect(entries.at(-1)?.data?.fileName).toBeUndefined();
    expect(entries.at(-1)?.data?.hfToken).toBeUndefined();

    const report = formatDiagnosticReport({ lastError: "Failed with hf_leakedToken99" });
    expect(report).not.toContain("secret_video.mp4");
    expect(report).not.toContain("hf_secret_abc");
    expect(report).not.toContain("hf_inline_token_123456");
    expect(report).not.toContain("hf_leakedToken99");
    expect(report).toContain("hf_[REDACTED]");
  });

  it("captures active swCache and storage quota via collectAsyncEnvironmentExtras and formatDiagnosticReportAsync", async () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    resetCachedDiagEnvForTests();

    vi.stubGlobal("caches", {
      keys: vi.fn(async () => ["audio-neural", "ytclean-pwa-wasm", "ytclean-pwa-abc12345"]),
    });
    vi.stubGlobal("navigator", {
      userAgent: "Mozilla/5.0",
      onLine: true,
      serviceWorker: { controller: {} },
      storage: {
        getDirectory: vi.fn(),
        estimate: vi.fn(async () => ({
          usage: 45.5 * 1024 * 1024,
          quota: 1024 * 1024 * 1024,
        })),
      },
    });

    const extras = await collectAsyncEnvironmentExtras(500);
    expect(extras.swCache).toBe("ytclean-pwa-abc12345");
    expect(extras.storageUsageMb).toBe(45.5);
    expect(extras.storageQuotaMb).toBe(1024);

    const parsed = JSON.parse(await formatDiagnosticReportAsync());
    expect(parsed.env.swControlled).toBe(true);
    expect(parsed.env.swCache).toBe("ytclean-pwa-abc12345");
    expect(parsed.env.storageUsageMb).toBe(45.5);
    expect(parsed.env.storageQuotaMb).toBe(1024);

    resetCachedDiagEnvForTests();
    vi.stubGlobal("caches", { keys: vi.fn(async () => Promise.reject(new Error("blocked"))) });
    vi.stubGlobal("navigator", {
      userAgent: "Mozilla/5.0",
      onLine: true,
      storage: {
        estimate: vi.fn(async () => Promise.reject(new Error("denied"))),
      },
    });
    const fallbackExtras = await collectAsyncEnvironmentExtras(500);
    expect(fallbackExtras).toEqual({
      swCache: null,
      storageUsageMb: null,
      storageQuotaMb: null,
    });
  });

  it("shares .txt diagnostic file on touch devices and falls back to anchor download on desktop", async () => {
    const shareSpy = vi.fn(async () => {});
    const canShareSpy = vi.fn(() => true);
    vi.stubGlobal("navigator", {
      userAgent: "iPhone",
      maxTouchPoints: 5,
      canShare: canShareSpy,
      share: shareSpy,
    });

    const touchRes = await saveDiagnosticReportTxt('{"ok":true}');
    expect(touchRes).toBe("shared");
    expect(canShareSpy).toHaveBeenCalledTimes(1);
    expect(shareSpy).toHaveBeenCalledTimes(1);
    const sharedArg = (shareSpy.mock.calls[0] as unknown[] | undefined)?.[0] as
      | { files?: File[] }
      | undefined;
    expect(sharedArg?.files?.[0]?.name).toMatch(/^yt-clean-diagnostics-\d{8}-\d{6}\.txt$/);

    // Desktop fallback via anchor download
    vi.stubGlobal("navigator", {
      userAgent: "Mozilla/5.0 (X11; Linux x86_64)",
      maxTouchPoints: 0,
    });
    const clickSpy = vi.fn();
    const appendSpy = vi.fn();
    const removeSpy = vi.fn();
    vi.stubGlobal("document", {
      body: { appendChild: appendSpy, removeChild: removeSpy },
      createElement: vi.fn(() => ({
        href: "",
        download: "",
        style: {},
        click: clickSpy,
      })),
    });
    const createObjSpy = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:diag-1");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});

    const desktopRes = await saveDiagnosticReportTxt('{"ok":true}');
    expect(desktopRes).toBe("downloaded");
    expect(createObjSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
  });

  it("compacts repetitive chunk_progress, builds per-run summaries, redacts tokens cleanly, and emits compact agent report", async () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;
    clearDiagLogs();
    resetCachedDiagEnvForTests();

    vi.stubGlobal("caches", {
      keys: vi.fn(async () => ["ytclean-pwa-9d4907d9"]),
    });
    vi.stubGlobal("navigator", {
      userAgent: "iPhone OS 18_7",
      onLine: true,
      hardwareConcurrency: 6,
      serviceWorker: { controller: {} },
      storage: {
        getDirectory: vi.fn(),
        estimate: vi.fn(async () => ({ usage: 100 * 1048576, quota: 1000 * 1048576 })),
      },
    });

    const rid = "r_agent_1";
    logDiag("file_inspected", { durationSec: 120, sizeMb: 14.2 });
    logDiag("job_start", {
      runId: rid,
      target: "device",
      model: "spleeter",
      preset: "speech_only",
    });
    logDiag("model_load_done", {
      runId: rid,
      backend: "webgpu",
      threads: 2,
      modelVariant: "spleeter-wiener",
      loadMs: 145,
      gpuName: "Apple GPU",
    });
    for (let c = 5; c <= 50; c += 5) {
      logDiag("chunk_progress", { runId: rid, chunks: c, lastMs: 120, silentSkipped: 1 });
    }
    // Slow spike should be preserved separately with spike: true
    logDiag("chunk_progress", { runId: rid, chunks: 55, lastMs: 4200, silentSkipped: 2 });
    logDiag("fallback", {
      runId: rid,
      from: "mdx:webgpu",
      to: "spleeter:wasm",
      reason: "x-session-token: secret999 https://host/j?token=abc123",
    });
    logDiag("stream_done", {
      runId: rid,
      model: "spleeter",
      modelVariant: "spleeter-wiener",
      backend: "wasm",
      decodeMs: 210,
      loadMs: 145,
      inferMs: 1850,
      muxMs: 320,
      totalMs: 2525,
      silentSkipped: 2,
      realTimeFactor: 0.02,
    });
    logDiag("job_done", { runId: rid, elapsedSec: 2.53 });

    // 10 steady chunk_progress rows folded to 1 + 1 spike row + 6 lifecycle rows = 8 total entries!
    const entries = getDiagEntries();
    expect(entries.length).toBeLessThan(12);
    expect(entries.some((e) => e.evt === "chunk_progress" && e.data?.spike === true)).toBe(true);

    const runs = getDiagRuns();
    expect(runs).toHaveLength(1);
    expect(runs[0]).toMatchObject({
      runId: rid,
      status: "done",
      model: "spleeter",
      variant: "spleeter-wiener",
      backend: "wasm",
      gpuName: "Apple GPU",
      durSec: 120,
      sizeMb: 14.2,
      loadMs: 145,
      decodeMs: 210,
      inferMs: 1850,
      muxMs: 320,
      silentSkipped: 2,
      rtf: 0.02,
    });

    const agentText = await formatAgentDiagnosticReportAsync({
      cacheStatus: { spleeter: true, mdx: true },
    });
    expect(agentText).toContain("# YT Clean Diagnostics (Agent Report v2)");
    expect(agentText).toContain("swCache=ytclean-pwa-9d4907d9");
    expect(agentText).toContain("## Runs (1)");
    expect(agentText).toContain("## Timeline");
    expect(agentText).toContain("[r_agent_1]");
    expect(agentText).not.toContain("secret999");
    expect(agentText).not.toContain("abc123");
    expect(agentText).toContain("[REDACTED]");

    clearDiagLogs();
    expect(getDiagRuns()).toEqual([]);
    expect(getDiagEntries()).toEqual([]);
  });

  it("saves, expires, and clears pendingCloudJob in localStorage", async () => {
    const ls = createMemoryStorage();
    (globalThis as { localStorage?: Storage }).localStorage = ls;

    savePendingCloudJob({
      eventId: "ev_123",
      spaceUrl: "https://user-space.hf.space",
      title: "clip",
      filename: "clip.mp4",
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: 42,
      preset: "speech_sfx",
      dualTrack: false,
      opfsFileName: null,
      createdAt: 1000,
    });

    expect(loadPendingCloudJob(2000)?.eventId).toBe("ev_123");
    expect(loadPendingCloudJob(1000 + 61 * 60 * 1000)).toBeNull();

    savePendingCloudJob({
      eventId: "ev_456",
      spaceUrl: "https://user-space.hf.space",
      title: "clip2",
      filename: "clip2.mp4",
      mimeType: "video/mp4",
      hasVideo: false,
      durationSec: 12,
      preset: "speech_only",
      dualTrack: false,
      opfsFileName: null,
      createdAt: Date.now(),
    });
    await clearPendingCloudJob();
    expect(loadPendingCloudJob()).toBeNull();
  });

  it("persists, validates TTL, and clears local OPFS checkpoint metadata", async () => {
    const store = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => {
        store.set(k, v);
      },
      removeItem: (k: string) => {
        store.delete(k);
      },
    });

    saveLocalCheckpoint({
      id: "lc_1",
      title: "lecture",
      filename: "lecture.mp4",
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: 600,
      sampleRate: 44100,
      outChannels: 1,
      preset: "speech_sfx",
      sfxGain: 1,
      loudnorm: true,
      dualTrack: false,
      origOpfsFileName: "ytclean_src_1.bin",
      pcmOpfsFileName: "ytclean_ckpt_lc_1.pcm",
      emittedFrames: 44100 * 120,
      resumeFromSec: 120,
      createdAt: 5000,
    });

    expect(loadLocalCheckpoint(6000)?.resumeFromSec).toBe(120);
    expect(loadLocalCheckpoint(5000 + 61 * 60 * 1000)).toBeNull();

    await clearLocalCheckpoint();
    expect(loadLocalCheckpoint()).toBeNull();
  });

  it("seals/unseals push subscriptions, enforces endpoint allowlist, signs VAPID JWT, and encrypts RFC 8291 payloads", async () => {
    expect(isAllowedPushEndpoint("https://web.push.apple.com/QABCD123")).toBe(true);
    expect(isAllowedPushEndpoint("https://fcm.googleapis.com/fcm/send/abc")).toBe(true);
    expect(isAllowedPushEndpoint("http://web.push.apple.com/insecure")).toBe(false);
    expect(isAllowedPushEndpoint("https://evil.example.com/hook")).toBe(false);

    const subKeys = (await crypto.subtle.generateKey(
      { name: "ECDH", namedCurve: "P-256" },
      true,
      ["deriveBits"]
    )) as CryptoKeyPair;
    const uaPubRaw = new Uint8Array(await crypto.subtle.exportKey("raw", subKeys.publicKey));
    const authSecret = crypto.getRandomValues(new Uint8Array(16));

    const secret = "test-worker-signing-secret-32-bytes!!";
    const sub = {
      endpoint: "https://web.push.apple.com/test-sub-id",
      keys: {
        p256dh: b64uEncode(uaPubRaw),
        auth: b64uEncode(authSecret),
      },
    };

    const token = await sealPushSubscription(sub, secret, { lang: "ar" }, 300);
    expect(token.startsWith("v1.")).toBe(true);

    const unsealed = await unsealPushSubscription(token, secret, Date.now() + 1000);
    expect(unsealed.endpoint).toBe(sub.endpoint);
    expect(unsealed.lang).toBe("ar");

    await expect(
      unsealPushSubscription(token, secret, Date.now() + 400_000)
    ).rejects.toThrow("expired");

    const vapidPair = (await crypto.subtle.generateKey(
      { name: "ECDSA", namedCurve: "P-256" },
      true,
      ["sign", "verify"]
    )) as CryptoKeyPair;
    const vapidJwk = await crypto.subtle.exportKey("jwk", vapidPair.privateKey);
    const authHeader = await signVapidJwt(
      "https://web.push.apple.com",
      "mailto:admin@example.com",
      JSON.stringify(vapidJwk),
      1700000000
    );
    expect(authHeader.startsWith("vapid t=")).toBe(true);
    const jwtPart = authHeader.split(",")[0].slice("vapid t=".length);
    expect(jwtPart.split(".")).toHaveLength(3);

    const encrypted = await encryptWebPushPayload(
      new TextEncoder().encode(JSON.stringify({ title: "Done", body: "Ready" })),
      sub.keys.p256dh,
      sub.keys.auth
    );
    // aes128gcm header = salt(16) + rs(4=4096) + idlen(1=65) + serverPubKey(65) + ciphertext(>16)
    expect(encrypted.length).toBeGreaterThan(21 + 65 + 16);
    expect(encrypted[20]).toBe(65);
    expect(encrypted[21]).toBe(0x04);
  });

  it("resolveResumeCheckpointModel preserves speech_only safety without defaulting to slow MRX", () => {
    const baseCkpt: LocalCheckpoint = {
      id: "lc_test",
      title: "Lecture",
      filename: "lecture.mp4",
      mimeType: "video/mp4",
      hasVideo: true,
      durationSec: 189,
      sampleRate: 44100,
      outChannels: 2,
      preset: "speech_only",
      model: "vocft",
      sfxGain: 0,
      loudnorm: true,
      dualTrack: false,
      origOpfsFileName: "orig.mp4",
      pcmOpfsFileName: "ckpt.pcm",
      emittedFrames: 44100,
      resumeFromSec: 1,
      createdAt: 1700000000000,
    };
    expect(resolveResumeCheckpointModel(baseCkpt, true, true)).toBe("mdx");
    expect(resolveResumeCheckpointModel(baseCkpt, true, false)).toBe("spleeter");
    expect(resolveResumeCheckpointModel({ ...baseCkpt, model: "mdx" }, false, true)).toBe("mdx");
    expect(resolveResumeCheckpointModel({ ...baseCkpt, model: "vocft" }, false, false)).toBe("spleeter");
    expect(resolveResumeCheckpointModel({ ...baseCkpt, model: undefined }, false, true)).toBe("mdx");
    expect(resolveResumeCheckpointModel({ ...baseCkpt, preset: "speech_sfx" }, true, true)).toBe("mrx");
  });

  it("closes live_watch_start runs on live_watch_stop and excludes hidden visibility from pause tracker", () => {
    (globalThis as { localStorage?: Storage }).localStorage = createMemoryStorage();
    clearDiagLogs();
    const runId = createDiagRunId();
    logDiag("live_watch_start", { runId, target: "device", model: "spleeter", durationSec: 120 });
    expect(getDiagRuns().find((r) => r.runId === runId)?.status).toBe("running");
    logDiag("live_watch_stop", { runId });
    expect(getDiagRuns().find((r) => r.runId === runId)?.status).toBe("done");

    const listeners = new Map<string, () => void>();
    const fakeDoc = {
      visibilityState: "visible",
      addEventListener: (evt: string, fn: () => void) => listeners.set(evt, fn),
      removeEventListener: (evt: string) => listeners.delete(evt),
    };
    (globalThis as { document?: unknown }).document = fakeDoc;
    let nowMs = 1000;
    const perfSpy = vi.spyOn(performance, "now").mockImplementation(() => nowMs);
    try {
      const tracker = createVisibilityPauseTracker();
      expect(tracker.getHiddenMs()).toBe(0);
      nowMs = 1500;
      fakeDoc.visibilityState = "hidden";
      listeners.get("visibilitychange")?.();
      nowMs = 6500;
      expect(tracker.getHiddenMs()).toBe(5000);
      fakeDoc.visibilityState = "visible";
      listeners.get("visibilitychange")?.();
      nowMs = 7500;
      expect(tracker.getHiddenMs()).toBe(5000);
      tracker.dispose();
      expect(listeners.size).toBe(0);
    } finally {
      perfSpy.mockRestore();
      delete (globalThis as { document?: unknown }).document;
    }
  });

  it("formats deterministic Agent Diagnostic Report v2 golden header and timeline", async () => {
    (globalThis as { localStorage?: Storage }).localStorage = createMemoryStorage();
    clearDiagLogs();
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date("2026-01-02T03:04:05.000Z"));
      logDiag("job_start", { runId: "r_golden", target: "device", model: "vocft", durationSec: 12 });
      vi.setSystemTime(new Date("2026-01-02T03:04:07.500Z"));
      logDiag("job_done", { runId: "r_golden", totalMs: 2500 });

      const report = await formatAgentDiagnosticReportAsync({ lastError: "hf_secret_123 failed" });
      const lines = report.trimEnd().split("\n");
      expect(lines[0]).toMatch(
        /^# YT Clean Diagnostics \(Agent Report v2\) \| v=.* \| generated=2026-01-02T03:04:07\.500Z \| build=/
      );
      expect(lines[1]).toMatch(
        /^env: pwa=(true|false) cores=.* coi=(true|false) webgpu=(true|false) opfs=(true|false) .* safeLowRam=(true|false) online=(true|false)$/
      );
      expect(lines[2]).toMatch(/^storage: swControlled=(true|false) swCache=/);
      expect(report).toContain("lastError: hf_[REDACTED] failed");
      expect(report).toContain("## Runs (1)");
      expect(report).toContain('"runId":"r_golden"');
      expect(report).toContain("## Timeline (2 events)");
      expect(report).toContain("+0.00s [r_golden] job_start");
      expect(report).toContain("+2.50s [r_golden] job_done");
    } finally {
      vi.useRealTimers();
    }
  });
});
