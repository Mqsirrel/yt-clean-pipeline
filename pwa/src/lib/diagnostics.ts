export const LS_DIAG_LOGS = "ytclean_diag_logs_v1";
const MAX_DIAG_ENTRIES = 120;
const MAX_DIAG_STORAGE_BYTES = 18 * 1024;
const SENSITIVE_KEY_RE = /file|name|title|token|auth|secret|url/i;

export type DiagScalar = string | number | boolean | null;

export interface DiagEntry {
  ts: string;
  evt: string;
  data?: Record<string, DiagScalar>;
}

export interface DiagAsyncEnvExtras {
  swCache: string | null;
  storageUsageMb: number | null;
  storageQuotaMb: number | null;
}

export interface DiagEnvironmentSnapshot {
  buildId: string;
  ua: string;
  standalone: boolean;
  deviceMemory: number | null;
  cores: number | null;
  crossOriginIsolated: boolean;
  online: boolean;
  hasAudioDecoder: boolean;
  hasAudioEncoder: boolean;
  hasWebGpu: boolean;
  hasOpfs: boolean;
  notifPerm: string;
  safeLowRam: boolean;
  swControlled: boolean;
  swCache: string | null;
  storageUsageMb: number | null;
  storageQuotaMb: number | null;
}

let cachedAsyncEnv: DiagAsyncEnvExtras = {
  swCache: null,
  storageUsageMb: null,
  storageQuotaMb: null,
};

export function createDiagRunId(): string {
  const tsPart = (Date.now() % 1_000_000).toString(36);
  const randPart = Math.random().toString(36).slice(2, 6);
  return `r_${tsPart}_${randPart}`;
}

export function resetCachedDiagEnvForTests(): void {
  cachedAsyncEnv = {
    swCache: null,
    storageUsageMb: null,
    storageQuotaMb: null,
  };
}

function sanitizeString(raw: string): string {
  return raw
    .replace(/\bhf_[A-Za-z0-9_-]+/g, "hf_[REDACTED]")
    .replace(/\bBearer\s+[A-Za-z0-9._-]+/gi, "Bearer [REDACTED]")
    .slice(0, 160);
}

function sanitizeData(
  data?: Record<string, string | number | boolean | null | undefined>
): Record<string, DiagScalar> | undefined {
  if (!data) return undefined;
  const clean: Record<string, DiagScalar> = {};
  for (const [k, v] of Object.entries(data)) {
    if (v === undefined || SENSITIVE_KEY_RE.test(k)) continue;
    if (typeof v === "string") {
      clean[k] = sanitizeString(v);
    } else if (typeof v === "number" || typeof v === "boolean" || v === null) {
      clean[k] = v;
    }
  }
  return Object.keys(clean).length > 0 ? clean : undefined;
}

function readRawEntries(): DiagEntry[] {
  try {
    if (typeof localStorage === "undefined") return [];
    const raw = localStorage.getItem(LS_DIAG_LOGS);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as DiagEntry[]) : [];
  } catch {
    return [];
  }
}

function writeRawEntries(entries: DiagEntry[]): void {
  try {
    if (typeof localStorage === "undefined") return;
    let trimmed = entries.slice(-MAX_DIAG_ENTRIES);
    let serialized = JSON.stringify(trimmed);
    while (serialized.length > MAX_DIAG_STORAGE_BYTES && trimmed.length > 1) {
      trimmed = trimmed.slice(Math.max(1, Math.floor(trimmed.length / 4)));
      serialized = JSON.stringify(trimmed);
    }
    localStorage.setItem(LS_DIAG_LOGS, serialized);
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

/**
 * Append a privacy-safe diagnostic milestone synchronously to localStorage
 * so the exact step preceding an iOS Jetsam tab kill survives page reload.
 */
export function logDiag(
  evt: string,
  data?: Record<string, string | number | boolean | null | undefined>
): void {
  const entry: DiagEntry = {
    ts: new Date().toISOString(),
    evt: sanitizeString(evt),
  };
  const cleanData = sanitizeData(data);
  if (cleanData) {
    entry.data = cleanData;
  }
  const existing = readRawEntries();
  existing.push(entry);
  writeRawEntries(existing);
}

export function getDiagEntries(): DiagEntry[] {
  return readRawEntries();
}

export function clearDiagLogs(): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.removeItem(LS_DIAG_LOGS);
    }
  } catch {
    // Ignore
  }
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T | null> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<null>((resolve) => {
        timer = setTimeout(() => resolve(null), timeoutMs);
      }),
    ]);
  } catch {
    return null;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

export async function collectAsyncEnvironmentExtras(
  timeoutMs = 1200
): Promise<DiagAsyncEnvExtras> {
  let swCache: string | null = null;
  let storageUsageMb: number | null = null;
  let storageQuotaMb: number | null = null;

  try {
    const cacheStorage = (globalThis as { caches?: CacheStorage }).caches;
    if (cacheStorage && typeof cacheStorage.keys === "function") {
      const keys = await withTimeout(cacheStorage.keys(), timeoutMs);
      if (Array.isArray(keys)) {
        const appCaches = keys
          .filter((k) => k.startsWith("ytclean-pwa-") && k !== "ytclean-pwa-wasm")
          .sort();
        if (appCaches.length > 0) {
          swCache = sanitizeString(appCaches.join(","));
        }
      }
    }
  } catch {
    swCache = null;
  }

  try {
    const nav = (globalThis as { navigator?: Navigator }).navigator;
    if (nav?.storage && typeof nav.storage.estimate === "function") {
      const est = await withTimeout(nav.storage.estimate(), timeoutMs);
      if (est && typeof est.usage === "number" && Number.isFinite(est.usage)) {
        storageUsageMb = Number((est.usage / (1024 * 1024)).toFixed(1));
      }
      if (est && typeof est.quota === "number" && Number.isFinite(est.quota)) {
        storageQuotaMb = Number((est.quota / (1024 * 1024)).toFixed(1));
      }
    }
  } catch {
    storageUsageMb = null;
    storageQuotaMb = null;
  }

  cachedAsyncEnv = {
    swCache: swCache ?? cachedAsyncEnv.swCache,
    storageUsageMb: storageUsageMb ?? cachedAsyncEnv.storageUsageMb,
    storageQuotaMb: storageQuotaMb ?? cachedAsyncEnv.storageQuotaMb,
  };

  return { swCache, storageUsageMb, storageQuotaMb };
}

export async function primeDiagnosticsEnv(): Promise<DiagAsyncEnvExtras> {
  try {
    return await collectAsyncEnvironmentExtras();
  } catch {
    return cachedAsyncEnv;
  }
}

export function collectEnvironmentSnapshot(
  asyncOverride?: Partial<DiagAsyncEnvExtras>
): DiagEnvironmentSnapshot {
  const buildId =
    typeof __APP_BUILD_ID__ !== "undefined" ? String(__APP_BUILD_ID__) : "dev";
  const g = globalThis as unknown as {
    navigator?: Navigator & {
      deviceMemory?: number;
      standalone?: boolean;
      gpu?: unknown;
      serviceWorker?: { controller?: unknown };
    };
    AudioDecoder?: unknown;
    AudioEncoder?: unknown;
    Notification?: { permission?: string };
    matchMedia?: (q: string) => { matches: boolean };
    crossOriginIsolated?: boolean;
  };
  const nav = g.navigator;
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
    buildId,
    ua: nav?.userAgent ? sanitizeString(nav.userAgent) : "unknown",
    standalone,
    deviceMemory:
      typeof nav?.deviceMemory === "number" ? nav.deviceMemory : null,
    cores:
      typeof nav?.hardwareConcurrency === "number"
        ? nav.hardwareConcurrency
        : null,
    crossOriginIsolated: Boolean(g.crossOriginIsolated),
    online: typeof nav?.onLine === "boolean" ? nav.onLine : true,
    hasAudioDecoder: typeof g.AudioDecoder !== "undefined",
    hasAudioEncoder: typeof g.AudioEncoder !== "undefined",
    hasWebGpu: Boolean(nav?.gpu),
    hasOpfs: Boolean(nav?.storage?.getDirectory),
    notifPerm: g.Notification?.permission ?? "unsupported",
    safeLowRam,
    swControlled: Boolean(nav?.serviceWorker?.controller),
    swCache:
      asyncOverride && "swCache" in asyncOverride
        ? (asyncOverride.swCache ?? null)
        : cachedAsyncEnv.swCache,
    storageUsageMb:
      asyncOverride && "storageUsageMb" in asyncOverride
        ? (asyncOverride.storageUsageMb ?? null)
        : cachedAsyncEnv.storageUsageMb,
    storageQuotaMb:
      asyncOverride && "storageQuotaMb" in asyncOverride
        ? (asyncOverride.storageQuotaMb ?? null)
        : cachedAsyncEnv.storageQuotaMb,
  };
}

export function formatDiagnosticReport(extra?: {
  cacheStatus?: unknown;
  lastError?: string | null;
  asyncEnv?: Partial<DiagAsyncEnvExtras>;
}): string {
  const env = collectEnvironmentSnapshot(extra?.asyncEnv);
  const events = getDiagEntries();
  const payload: Record<string, unknown> = {
    app: "YT Clean PWA",
    generatedAt: new Date().toISOString(),
    env,
  };
  if (extra?.cacheStatus !== undefined) {
    payload.cacheStatus = extra.cacheStatus;
  }
  if (extra?.lastError) {
    payload.lastError = sanitizeString(extra.lastError);
  }
  payload.events = events;
  return JSON.stringify(payload, null, 2);
}

export async function formatDiagnosticReportAsync(extra?: {
  cacheStatus?: unknown;
  lastError?: string | null;
}): Promise<string> {
  const asyncEnv = await primeDiagnosticsEnv();
  return formatDiagnosticReport({ ...extra, asyncEnv });
}

function buildDiagnosticTxtFilename(now = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  const datePart = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}`;
  const timePart = `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  return `yt-clean-diagnostics-${datePart}-${timePart}.txt`;
}

export async function saveDiagnosticReportTxt(
  report: string
): Promise<"shared" | "downloaded" | "failed"> {
  const filename = buildDiagnosticTxtFilename();
  const nav = globalThis.navigator as
    | (Navigator & {
        share?: (data: { title?: string; files?: File[] }) => Promise<void>;
        canShare?: (data: { files?: File[] }) => boolean;
        maxTouchPoints?: number;
      })
    | undefined;

  const isTouchLike =
    Boolean(nav?.maxTouchPoints && nav.maxTouchPoints > 0) ||
    /iPhone|iPad|iPod|Android/i.test(nav?.userAgent ?? "");

  if (
    isTouchLike &&
    typeof File !== "undefined" &&
    typeof nav?.share === "function" &&
    typeof nav?.canShare === "function"
  ) {
    try {
      const file = new File([report], filename, { type: "text/plain;charset=utf-8" });
      if (nav.canShare({ files: [file] })) {
        await nav.share({ title: "YT Clean Diagnostics", files: [file] });
        return "shared";
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        return "shared";
      }
    }
  }

  try {
    if (
      typeof document !== "undefined" &&
      document.body &&
      typeof URL !== "undefined" &&
      typeof URL.createObjectURL === "function"
    ) {
      const blob = new Blob([report], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => {
        try {
          URL.revokeObjectURL(url);
        } catch {
          // Ignore
        }
      }, 5000);
      return "downloaded";
    }
  } catch {
    // Ignore
  }

  return "failed";
}

export async function shareOrCopyDiagnosticReport(
  report: string
): Promise<"shared" | "copied" | "failed"> {
  const nav = globalThis.navigator as
    | (Navigator & {
        share?: (data: { title?: string; text?: string }) => Promise<void>;
        maxTouchPoints?: number;
      })
    | undefined;

  const isTouchLike =
    Boolean(nav?.maxTouchPoints && nav.maxTouchPoints > 0) ||
    /iPhone|iPad|iPod|Android/i.test(nav?.userAgent ?? "");

  if (isTouchLike && typeof nav?.share === "function") {
    try {
      await nav.share({ title: "YT Clean Diagnostics", text: report });
      return "shared";
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        // User dismissed share sheet; try silent clipboard copy only if explicitly desired,
        // or return "shared" to avoid showing a misleading copy failure.
        return "shared";
      }
    }
  }

  try {
    if (nav?.clipboard?.writeText) {
      await nav.clipboard.writeText(report);
      return "copied";
    }
  } catch {
    // Fall through to execCommand fallback
  }

  try {
    if (typeof document !== "undefined" && document.body) {
      const ta = document.createElement("textarea");
      ta.value = report;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok ? "copied" : "failed";
    }
  } catch {
    // Ignore
  }
  return "failed";
}
