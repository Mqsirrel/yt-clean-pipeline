import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  handleAnalyticsRoutes,
  parseRetentionDays,
  pruneOldTelemetry,
  sanitizeTelemetryEvent,
  type AnalyticsEnv,
  type D1DatabaseLike,
  type D1PreparedStatementLike,
} from "../analyticsWorker.ts";
import worker from "../../../worker.ts";
import { collectEnvironmentSnapshot, formatAgentDiagnosticReport } from "../diagnostics.ts";
import {
  LS_ANON_ID,
  LS_TELEMETRY_ENABLED,
  getOrCreateAnonId,
  isTelemetryEnabled,
  parseUserAgent,
  resetTelemetryForTests,
  setTelemetryEnabled,
  trackTelemetry,
} from "../telemetry.ts";

function installMemoryLocalStorage() {
  const store = new Map<string, string>();
  const mockStorage: Storage = {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, String(value));
    },
  };
  Object.defineProperty(globalThis, "localStorage", {
    value: mockStorage,
    configurable: true,
    writable: true,
  });
  return store;
}

interface MockD1Recording {
  sql: string;
  bindings: unknown[];
}

function createMockD1(): { db: D1DatabaseLike; recorded: MockD1Recording[] } {
  const recorded: MockD1Recording[] = [];
  const makeStmt = (sql: string, bindings: unknown[] = []): D1PreparedStatementLike => ({
    bind(...values: unknown[]) {
      return makeStmt(sql, values);
    },
    async first<T = Record<string, unknown>>() {
      recorded.push({ sql, bindings });
      if (/FROM telemetry_users/i.test(sql)) {
        return {
          totalUsers: 3,
          activeUsers: 2,
          activeNow15m: 1,
          totalSessions: 7,
        } as T;
      }
      if (/FROM telemetry_events/i.test(sql)) {
        return {
          mediaSelected: 5,
          jobsStarted: 5,
          jobsCompleted: 4,
          jobsFailed: 1,
          jobsCancelled: 0,
          totalInputBytes: 52428800,
          totalDurationSec: 420.5,
          avgRtf: 0.14,
          avgInferMs: 9200,
        } as T;
      }
      return null;
    },
    async all<T = Record<string, unknown>>() {
      recorded.push({ sql, bindings });
      if (/GROUP BY COALESCE\(app_version/i.test(sql)) {
        return { results: [{ name: "2.0.0", users: 3, events: 9 } as T] };
      }
      if (/GROUP BY COALESCE\(os/i.test(sql)) {
        return { results: [{ os: "iOS", browser: "Safari", users: 2, pwaEvents: 4, events: 6 } as T] };
      }
      if (/ORDER BY ts DESC\s+LIMIT 1000/i.test(sql)) {
        return {
          results: [
            {
              id: 1,
              ts: "2026-12-01T17:00:00.000Z",
              anon_id: "u_abc12345",
              event_type: "job_completed",
              app_version: "2.0.0",
              os: "iOS",
              browser: "Safari",
              media_type: "video",
              container: "mp4",
              size_bytes: 12345678,
              error_msg: null,
            } as T,
          ],
        };
      }
      return { results: [] };
    },
    async run() {
      recorded.push({ sql, bindings });
      return { success: true };
    },
  });

  const db: D1DatabaseLike = {
    prepare(query: string) {
      return makeStmt(query);
    },
    async batch(statements: D1PreparedStatementLike[]) {
      const results = [];
      for (const s of statements) {
        await s.run();
        results.push({ success: true });
      }
      return results;
    },
  };
  return { db, recorded };
}

describe("App version & diagnostics header", () => {
  it("uses 2.xx.x semver in package.json and diagnostics snapshot", () => {
    const pkgPath = resolve(__dirname, "../../../package.json");
    const pkg = JSON.parse(readFileSync(pkgPath, "utf8")) as { version: string };
    expect(pkg.version).toMatch(/^2\.\d+\.\d+$/);

    installMemoryLocalStorage();
    const snap = collectEnvironmentSnapshot();
    expect(snap.appVersion).toMatch(/^2\.\d+\.\d+$/);
    const report = formatAgentDiagnosticReport();
    expect(report).toContain(`| v=${snap.appVersion} |`);
  });
});

describe("Client telemetry SDK & privacy gating", () => {
  beforeEach(() => {
    installMemoryLocalStorage();
    resetTelemetryForTests();
    vi.restoreAllMocks();
  });

  it("is enabled by default and makes zero fetch calls when toggled off", () => {
    expect(isTelemetryEnabled()).toBe(true);
    const anon = getOrCreateAnonId();
    expect(anon).toMatch(/^u_[0-9a-f]{16}$/);

    const fetchSpy = vi.fn().mockResolvedValue(new Response(null, { status: 202 }));
    vi.stubGlobal("fetch", fetchSpy);

    trackTelemetry("app_open", { lang: "en" });
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    setTelemetryEnabled(false);
    expect(isTelemetryEnabled()).toBe(false);
    expect(localStorage.getItem(LS_TELEMETRY_ENABLED)).toBe("0");
    expect(getOrCreateAnonId()).toBe("");

    trackTelemetry("media_selected", { sizeBytes: 1024 });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(localStorage.getItem(LS_ANON_ID)).toBe(anon);
  });

  it("strips filenames, titles, and tokens before posting", () => {
    const fetchSpy = vi.fn().mockResolvedValue(new Response(null, { status: 202 }));
    vi.stubGlobal("fetch", fetchSpy);

    trackTelemetry("job_failed", {
      filename: "my-private-video.mp4",
      title: "Secret Title",
      hfToken: "hf_secret_12345",
      target: "device",
      errorMsg: "Failed with hf_abcXYZ123 and Bearer tok999",
    });

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [, init] = fetchSpy.mock.calls[0] as [string, RequestInit];
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;
    expect(body.filename).toBeUndefined();
    expect(body.title).toBeUndefined();
    expect(body.hfToken).toBeUndefined();
    expect(String(body.errorMsg)).not.toContain("hf_abcXYZ123");
    expect(String(body.errorMsg)).not.toContain("tok999");
    expect(String(body.errorMsg)).toContain("hf_[REDACTED]");
    expect(String(body.errorMsg)).toContain("Bearer [REDACTED]");
  });

  it("parses OS and browser accurately across platforms", () => {
    expect(
      parseUserAgent(
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1"
      )
    ).toEqual({ os: "iOS", browser: "Safari" });
    expect(
      parseUserAgent(
        "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
      )
    ).toEqual({ os: "Android", browser: "Chrome" });
    expect(
      parseUserAgent(
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Safari/605.1.15"
      )
    ).toEqual({ os: "macOS", browser: "Safari" });
    expect(
      parseUserAgent(
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
      )
    ).toEqual({ os: "Windows", browser: "Edge" });
  });
});

describe("Worker analytics endpoints & dashboard", () => {
  it("sanitizes incoming payloads and rejects disallowed event types or oversized inputs", async () => {
    expect(sanitizeTelemetryEvent({ anonId: "u_1234", eventType: "invalid_evt" })).toBeNull();
    const cleaned = sanitizeTelemetryEvent(
      {
        anonId: "u_12345678",
        eventType: "media_selected",
        mediaType: "video",
        container: "MOV",
        sizeBytes: 15_000_000,
        durationSec: 45.2,
        videoWidth: 1920,
        videoHeight: 1080,
        videoCodec: "AVC",
        audioCodec: "AAC",
        errorMsg: "bad x-session-token=secret999",
        extra: {
          filename: "private.mov",
          url: "https://secret.example",
          note: "Bearer supersecret",
        },
      },
      "sa"
    );
    expect(cleaned).not.toBeNull();
    expect(cleaned?.country).toBe("SA");
    expect(cleaned?.container).toBe("mov");
    expect(cleaned?.videoCodec).toBe("avc");
    expect(cleaned?.errorMsg).toContain("[REDACTED]");
    expect(cleaned?.extraJson).not.toContain("private.mov");
    expect(cleaned?.extraJson).not.toContain("supersecret");

    const { db, recorded } = createMockD1();
    const env: AnalyticsEnv = { ANALYTICS_DB: db, ANALYTICS_ADMIN_KEY: "test-admin-key-123" };

    const ingestReq = new Request("https://yt-clean.mqrin.workers.dev/api/telemetry/event", {
      method: "POST",
      headers: { "Content-Type": "application/json", "cf-ipcountry": "US" },
      body: JSON.stringify({
        anonId: "u_valid1234",
        eventType: "media_selected",
        appVersion: "2.0.0",
        mediaType: "video",
        sizeBytes: 10485760,
        durationSec: 32,
      }),
    });
    const ingestRes = await handleAnalyticsRoutes(ingestReq, new URL(ingestReq.url), env);
    expect(ingestRes.status).toBe(202);
    const ingestJson = (await ingestRes.json()) as { ok: boolean; stored: boolean; accepted: number };
    expect(ingestJson).toEqual({ ok: true, stored: true, accepted: 1 });
    expect(recorded.some((r) => /INSERT INTO telemetry_users/i.test(r.sql))).toBe(true);
    expect(recorded.some((r) => /INSERT INTO telemetry_events/i.test(r.sql))).toBe(true);

    const tooLargeReq = new Request("https://yt-clean.mqrin.workers.dev/api/telemetry/event", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "x".repeat(17000),
    });
    const tooLargeRes = await handleAnalyticsRoutes(tooLargeReq, new URL(tooLargeReq.url), env);
    expect(tooLargeRes.status).toBe(413);
  });

  it("protects /api/analytics/summary & export behind ANALYTICS_ADMIN_KEY and serves /analytics HTML", async () => {
    const { db } = createMockD1();
    const env: AnalyticsEnv = { ANALYTICS_DB: db, ANALYTICS_ADMIN_KEY: "secret-key-xyz" };

    const noAuthReq = new Request("https://yt-clean.mqrin.workers.dev/api/analytics/summary?range=24h");
    const noAuthRes = await handleAnalyticsRoutes(noAuthReq, new URL(noAuthReq.url), env);
    expect(noAuthRes.status).toBe(401);

    const authReq = new Request("https://yt-clean.mqrin.workers.dev/api/analytics/summary?range=7d", {
      headers: { "x-analytics-key": "secret-key-xyz" },
    });
    const authRes = await handleAnalyticsRoutes(authReq, new URL(authReq.url), env);
    expect(authRes.status).toBe(200);
    const summary = (await authRes.json()) as {
      range: string;
      totals: { totalUsers: number; successRatePct: number };
      versions: Array<{ name: string }>;
    };
    expect(summary.range).toBe("7d");
    expect(summary.totals.totalUsers).toBe(3);
    expect(summary.totals.successRatePct).toBe(80);
    expect(summary.versions[0]?.name).toBe("2.0.0");

    const csvReq = new Request("https://yt-clean.mqrin.workers.dev/api/analytics/export?range=24h&format=csv", {
      headers: { "x-analytics-key": "secret-key-xyz" },
    });
    const csvRes = await handleAnalyticsRoutes(csvReq, new URL(csvReq.url), env);
    expect(csvRes.status).toBe(200);
    expect(csvRes.headers.get("content-type")).toContain("text/csv");
    const csvBody = await csvRes.text();
    expect(csvBody).toContain("id,ts,anon_id,session_id,run_id,event_type");
    expect(csvBody).toContain("u_abc12345");

    const dashReq = new Request("https://yt-clean.mqrin.workers.dev/analytics");
    const dashRes = await handleAnalyticsRoutes(dashReq, new URL(dashReq.url), env);
    expect(dashRes.status).toBe(200);
    expect(dashRes.headers.get("content-type")).toContain("text/html");
    expect(dashRes.headers.get("content-security-policy")).toContain("frame-ancestors 'none'");
    expect(dashRes.headers.get("x-frame-options")).toBe("DENY");
    const html = await dashRes.text();
    expect(html).toContain("YT Clean");
    expect(html).toContain("Live Analytics");
    expect(html).toContain("&#39;");
    expect(html).not.toContain("title='");

    const queryKeyReq = new Request(
      "https://yt-clean.mqrin.workers.dev/api/analytics/summary?range=24h&key=secret-key-xyz"
    );
    const queryKeyRes = await handleAnalyticsRoutes(queryKeyReq, new URL(queryKeyReq.url), env);
    expect(queryKeyRes.status).toBe(401);
  });

  it("keeps extraJson valid JSON <= 1024 bytes when extra exceeds 1 KiB", () => {
    const bigExtra: Record<string, string> = {};
    for (let i = 0; i < 24; i++) {
      bigExtra[`field_${i}`] = "a".repeat(120);
    }
    const cleaned = sanitizeTelemetryEvent({
      anonId: "u_12345678",
      eventType: "job_started",
      extra: bigExtra,
    });
    expect(cleaned).not.toBeNull();
    expect(cleaned?.extraJson).toBeTruthy();
    expect((cleaned?.extraJson ?? "").length).toBeLessThanOrEqual(1024);
    expect(() => JSON.parse(cleaned?.extraJson ?? "")).not.toThrow();
  });

  it("prunes old D1 telemetry rows via pruneOldTelemetry and worker scheduled() cron", async () => {
    expect(parseRetentionDays(undefined)).toBe(90);
    expect(parseRetentionDays("2")).toBe(7);
    expect(parseRetentionDays("999")).toBe(365);
    expect(parseRetentionDays("30")).toBe(30);

    const { db, recorded } = createMockD1();
    const fixedNow = Date.parse("2026-12-01T03:00:00.000Z");
    const res = await pruneOldTelemetry(db, {
      eventRetentionDays: 90,
      userRetentionDays: 365,
      nowMs: fixedNow,
    });
    expect(res.eventCutoffIso).toBe("2026-09-02T03:00:00.000Z");
    expect(res.userCutoffIso).toBe("2025-12-01T03:00:00.000Z");
    expect(recorded.some((r) => /DELETE FROM telemetry_events WHERE ts < \?/i.test(r.sql))).toBe(true);
    expect(recorded.some((r) => /DELETE FROM telemetry_users WHERE last_seen_at < \?/i.test(r.sql))).toBe(true);

    const waitUntilPromises: Promise<unknown>[] = [];
    await worker.scheduled(
      { cron: "0 3 * * *" },
      {
        ASSETS: { fetch: async () => new Response("ok") },
        ANALYTICS_DB: db,
        ANALYTICS_RETENTION_DAYS: "45",
      },
      { waitUntil: (p) => waitUntilPromises.push(p) }
    );
    expect(waitUntilPromises).toHaveLength(1);
    await Promise.all(waitUntilPromises);
    const delEventsCall = recorded.filter((r) => /DELETE FROM telemetry_events/i.test(r.sql)).at(-1);
    expect(delEventsCall).toBeDefined();
  });
});
