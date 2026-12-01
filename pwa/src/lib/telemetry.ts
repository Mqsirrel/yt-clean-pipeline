import type { TelemetryEventType } from "./analyticsWorker.ts";

export const LS_TELEMETRY_ENABLED = "ytclean_telemetry_enabled";
export const LS_ANON_ID = "ytclean_anon_id";

const SENSITIVE_KEY_RE =
  /^(?:file(?:name)?|.*filename.*|title|.*token.*|.*auth.*|.*secret.*|.*url.*|.*access.?key.*)$/i;
const MAX_PENDING_QUEUE = 20;

const KNOWN_COLUMNS = new Set([
  "sessionId",
  "runId",
  "lang",
  "mediaType",
  "container",
  "sizeBytes",
  "outputSizeBytes",
  "durationSec",
  "videoCodec",
  "audioCodec",
  "videoWidth",
  "videoHeight",
  "audioChannels",
  "audioSampleRate",
  "target",
  "cloudProvider",
  "model",
  "backend",
  "threads",
  "preset",
  "quality",
  "elapsedMs",
  "rtf",
  "loadMs",
  "decodeMs",
  "inferMs",
  "muxMs",
  "wakeMs",
  "uploadMs",
  "downloadMs",
  "chunks",
  "silentSkipped",
  "fallbacks",
  "errorMsg",
]);

let sessionIdMemo: string | null = null;
const pendingQueue: Array<Record<string, unknown>> = [];
let onlineListenerBound = false;

export function getAppVersion(): string {
  return typeof __APP_VERSION__ !== "undefined" ? String(__APP_VERSION__) : "2.0.0";
}

export function getAppBuildId(): string {
  return typeof __APP_BUILD_ID__ !== "undefined" ? String(__APP_BUILD_ID__) : "dev";
}

export function isTelemetryEnabled(): boolean {
  try {
    if (typeof localStorage === "undefined") return true;
    const raw = localStorage.getItem(LS_TELEMETRY_ENABLED);
    return raw !== "0" && raw !== "false";
  } catch {
    return true;
  }
}

export function setTelemetryEnabled(enabled: boolean): void {
  if (!enabled) {
    pendingQueue.length = 0;
  }
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(LS_TELEMETRY_ENABLED, enabled ? "1" : "0");
    }
  } catch {
    // Ignore storage errors
  }
}

function randomHex16(): string {
  try {
    const c = (globalThis as { crypto?: Crypto }).crypto;
    if (c && typeof c.getRandomValues === "function") {
      const bytes = new Uint8Array(8);
      c.getRandomValues(bytes);
      return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    }
  } catch {
    // Fallback below
  }
  return (
    Math.random().toString(16).slice(2, 10) + Math.random().toString(16).slice(2, 10)
  ).slice(0, 16);
}

export function getOrCreateAnonId(): string {
  if (!isTelemetryEnabled()) return "";
  try {
    if (typeof localStorage !== "undefined") {
      const existing = localStorage.getItem(LS_ANON_ID);
      if (existing && /^[A-Za-z0-9_-]{4,64}$/.test(existing)) {
        return existing;
      }
      const created = `u_${randomHex16()}`;
      localStorage.setItem(LS_ANON_ID, created);
      return created;
    }
  } catch {
    // Ignore
  }
  return `u_${randomHex16()}`;
}

function getSessionId(): string {
  if (!sessionIdMemo) {
    sessionIdMemo = `s_${randomHex16().slice(0, 12)}`;
  }
  return sessionIdMemo;
}

export function resetTelemetryForTests(): void {
  sessionIdMemo = null;
  pendingQueue.length = 0;
}

export function parseUserAgent(ua: string): { os: string; browser: string } {
  const s = ua || "";
  let os = "Other";
  if (/iPhone|iPod/i.test(s)) {
    os = "iOS";
  } else if (/iPad/i.test(s)) {
    os = "iPadOS";
  } else if (/Android/i.test(s)) {
    os = "Android";
  } else if (/Macintosh|Mac OS X/i.test(s)) {
    os = "macOS";
  } else if (/Windows/i.test(s)) {
    os = "Windows";
  } else if (/Linux/i.test(s)) {
    os = "Linux";
  }

  let browser = "Other";
  if (/EdgA?|EdgiOS/i.test(s)) {
    browser = "Edge";
  } else if (/CriOS|Chrome/i.test(s) && !/Edg/i.test(s)) {
    browser = "Chrome";
  } else if (/FxiOS|Firefox/i.test(s)) {
    browser = "Firefox";
  } else if (/Safari/i.test(s) && !/Chrome|CriOS|FxiOS|Edg/i.test(s)) {
    browser = "Safari";
  }

  return { os, browser };
}

function redactString(raw: string, maxLen = 240): string {
  return raw
    .replace(/\bhf_[A-Za-z0-9_-]+/g, "hf_[REDACTED]")
    .replace(/\bBearer\s+[A-Za-z0-9._-]+/gi, "Bearer [REDACTED]")
    .replace(/(x-session-token\s*[:=]\s*)[^\s,;]+/gi, "$1[REDACTED]")
    .replace(/([?&](?:token|access_key|auth|key)=)[^&\s]+/gi, "$1[REDACTED]")
    .slice(0, maxLen);
}

function collectRuntimeContext() {
  const g = globalThis as unknown as {
    navigator?: Navigator & {
      deviceMemory?: number;
      standalone?: boolean;
      gpu?: unknown;
      maxTouchPoints?: number;
    };
    matchMedia?: (q: string) => { matches: boolean };
    crossOriginIsolated?: boolean;
  };
  const nav = g.navigator;
  const ua = nav?.userAgent || "";
  const parsed = parseUserAgent(ua);
  // Treat iPadOS desktop-mode Safari as iPadOS when multi-touch points exist
  const os =
    parsed.os === "macOS" && (nav?.maxTouchPoints ?? 0) > 1 ? "iPadOS" : parsed.os;

  let standalone = false;
  try {
    standalone = Boolean(
      nav?.standalone || g.matchMedia?.("(display-mode: standalone)").matches
    );
  } catch {
    standalone = false;
  }

  let safeLowRam = false;
  try {
    safeLowRam =
      typeof localStorage !== "undefined" &&
      localStorage.getItem("ytclean_safe_low_ram") === "1";
  } catch {
    safeLowRam = false;
  }

  return {
    os,
    browser: parsed.browser,
    standalone,
    lang: nav?.language ? redactString(nav.language, 12) : "en",
    cores: typeof nav?.hardwareConcurrency === "number" ? nav.hardwareConcurrency : null,
    deviceMemoryGb: typeof nav?.deviceMemory === "number" ? nav.deviceMemory : null,
    hasWebGpu: Boolean(nav?.gpu),
    crossOriginIsolated: Boolean(g.crossOriginIsolated),
    hasOpfs: Boolean(nav?.storage?.getDirectory),
    safeLowRam,
  };
}

function bindOnlineFlush(): void {
  if (onlineListenerBound || typeof window === "undefined") return;
  onlineListenerBound = true;
  window.addEventListener("online", () => {
    void flushTelemetryQueue();
  });
  window.addEventListener("pagehide", () => {
    if (!isTelemetryEnabled() || pendingQueue.length === 0) return;
    const nav = globalThis.navigator;
    if (nav && typeof nav.sendBeacon === "function") {
      try {
        const batch = pendingQueue.splice(0, 10);
        const blob = new Blob([JSON.stringify({ events: batch })], {
          type: "application/json",
        });
        nav.sendBeacon("./api/telemetry/event", blob);
      } catch {
        // Ignore
      }
    }
  });
}

async function postTelemetryPayload(payload: unknown): Promise<boolean> {
  if (typeof fetch !== "function") return false;
  try {
    const res = await fetch("./api/telemetry/event", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      keepalive: true,
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function flushTelemetryQueue(): Promise<void> {
  if (!isTelemetryEnabled() || pendingQueue.length === 0) return;
  const nav = (globalThis as { navigator?: Navigator }).navigator;
  if (nav && nav.onLine === false) return;
  const batch = pendingQueue.splice(0, 10);
  await postTelemetryPayload({ events: batch });
}

export type TelemetryPayloadData = Record<
  string,
  string | number | boolean | string[] | null | undefined
>;

export function trackTelemetry(
  eventType: TelemetryEventType,
  data?: TelemetryPayloadData
): void {
  if (!isTelemetryEnabled()) return;
  bindOnlineFlush();

  const ctx = collectRuntimeContext();
  const payload: Record<string, unknown> = {
    ts: new Date().toISOString(),
    anonId: getOrCreateAnonId(),
    sessionId: getSessionId(),
    eventType,
    appVersion: getAppVersion(),
    buildId: getAppBuildId(),
    os: ctx.os,
    browser: ctx.browser,
    standalone: ctx.standalone,
    lang: ctx.lang,
    cores: ctx.cores,
    deviceMemoryGb: ctx.deviceMemoryGb,
    hasWebGpu: ctx.hasWebGpu,
  };

  const extra: Record<string, string | number | boolean | null> = {
    crossOriginIsolated: ctx.crossOriginIsolated,
    hasOpfs: ctx.hasOpfs,
    safeLowRam: ctx.safeLowRam,
  };

  if (data) {
    for (const [k, v] of Object.entries(data)) {
      if (v === undefined || SENSITIVE_KEY_RE.test(k)) continue;
      if (Array.isArray(v)) {
        const cleanArr = v
          .slice(0, 6)
          .map((x) => (typeof x === "string" ? redactString(x, 80) : ""))
          .filter(Boolean);
        if (k === "fallbacks") {
          payload.fallbacks = cleanArr;
        }
        continue;
      }
      const cleanVal = typeof v === "string" ? redactString(v) : v;
      if (KNOWN_COLUMNS.has(k)) {
        payload[k] = cleanVal;
      } else {
        extra[k] = cleanVal;
      }
    }
  }

  payload.extra = extra;

  const nav = (globalThis as { navigator?: Navigator }).navigator;
  if (nav && nav.onLine === false) {
    if (pendingQueue.length >= MAX_PENDING_QUEUE) {
      pendingQueue.shift();
    }
    pendingQueue.push(payload);
    return;
  }

  void postTelemetryPayload(payload);
}
