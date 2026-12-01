export const LS_DIAG_LOGS = "ytclean_diag_logs_v1";
export const LS_DIAG_RUNS = "ytclean_diag_runs_v2";

const MAX_DIAG_ENTRIES = 120;
const MAX_DIAG_RUNS = 15;
const MAX_DIAG_STORAGE_BYTES = 18 * 1024;
const MAX_RUNS_STORAGE_BYTES = 12 * 1024;
const SENSITIVE_KEY_RE =
  /^(?:file(?:name)?|.*filename.*|title|.*token.*|.*auth.*|.*secret.*|.*url.*|.*access.?key.*)$/i;

export type DiagScalar = string | number | boolean | null;

export interface DiagEntry {
  ts: string;
  evt: string;
  data?: Record<string, DiagScalar>;
}

export interface DiagRunSummary {
  runId: string;
  startedAt: string;
  updatedAt: string;
  status: "running" | "done" | "error" | "cancelled";
  target?: string;
  cloudProvider?: string;
  model?: string;
  variant?: string;
  backend?: string;
  threads?: number;
  preset?: string;
  channels?: number;
  durSec?: number;
  sizeMb?: number;
  gpuTier?: string;
  gpuName?: string;
  wakeMs?: number;
  uploadMs?: number;
  loadMs?: number;
  decodeMs?: number;
  inferMs?: number;
  muxMs?: number;
  muxWaitMs?: number;
  downloadMs?: number;
  totalMs?: number;
  rtf?: number | null;
  chunks?: number;
  lastChunkMs?: number;
  maxChunkMs?: number;
  silentSkipped?: number;
  bgHiddenCount?: number;
  bgHiddenMs?: number;
  fallbacks?: string[];
  error?: string | null;
}

export interface DiagAsyncEnvExtras {
  swCache: string | null;
  storageUsageMb: number | null;
  storageQuotaMb: number | null;
}

export interface DiagEnvironmentSnapshot {
  appVersion: string;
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

let lastInspectedFile: { durSec?: number; sizeMb?: number; tsMs: number } | null = null;
const hiddenStartByRun = new Map<string, number>();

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
  lastInspectedFile = null;
  hiddenStartByRun.clear();
}

function sanitizeString(raw: string, maxLen = 240): string {
  return raw
    .replace(/\bhf_[A-Za-z0-9_-]+/g, "hf_[REDACTED]")
    .replace(/\bBearer\s+[A-Za-z0-9._-]+/gi, "Bearer [REDACTED]")
    .replace(/(x-session-token\s*[:=]\s*)[^\s,;]+/gi, "$1[REDACTED]")
    .replace(/([?&](?:token|access_key|auth|key)=)[^&\s]+/gi, "$1[REDACTED]")
    .slice(0, maxLen);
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

function readRawJsonArray<T>(key: string): T[] {
  try {
    if (typeof localStorage === "undefined") return [];
    const raw = localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

function writeRawJsonArray<T>(
  key: string,
  entries: T[],
  maxCount: number,
  maxBytes: number
): void {
  try {
    if (typeof localStorage === "undefined") return;
    let trimmed = entries.slice(-maxCount);
    let serialized = JSON.stringify(trimmed);
    while (serialized.length > maxBytes && trimmed.length > 1) {
      trimmed = trimmed.slice(Math.max(1, Math.floor(trimmed.length / 4)));
      serialized = JSON.stringify(trimmed);
    }
    localStorage.setItem(key, serialized);
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

function updateRunSummaries(
  evt: string,
  ts: string,
  cleanData?: Record<string, DiagScalar>
): void {
  if (evt === "file_inspected" && cleanData) {
    lastInspectedFile = {
      durSec: typeof cleanData.durationSec === "number" ? cleanData.durationSec : undefined,
      sizeMb: typeof cleanData.sizeMb === "number" ? cleanData.sizeMb : undefined,
      tsMs: Date.now(),
    };
    return;
  }

  const runId = typeof cleanData?.runId === "string" ? cleanData.runId : null;
  if (!runId || !cleanData) return;

  const runs = readRawJsonArray<DiagRunSummary>(LS_DIAG_RUNS);
  let run = runs.find((r) => r.runId === runId);
  if (!run) {
    const recentInspect =
      lastInspectedFile && Date.now() - lastInspectedFile.tsMs < 120_000
        ? lastInspectedFile
        : null;
    run = {
      runId,
      startedAt: ts,
      updatedAt: ts,
      status: "running",
      durSec: recentInspect?.durSec,
      sizeMb: recentInspect?.sizeMb,
    };
    runs.push(run);
  }
  run.updatedAt = ts;

  const num = (k: string): number | undefined =>
    typeof cleanData[k] === "number" ? (cleanData[k] as number) : undefined;
  const str = (k: string): string | undefined =>
    typeof cleanData[k] === "string" ? (cleanData[k] as string) : undefined;

  if (str("target")) run.target = str("target");
  if (str("provider")) run.cloudProvider = str("provider");
  if (str("cloudProvider")) run.cloudProvider = str("cloudProvider");
  if (str("preset")) run.preset = str("preset");
  if (num("durationSec") !== undefined) run.durSec = num("durationSec");
  if (num("sizeMb") !== undefined) run.sizeMb = num("sizeMb");
  if (num("channels") !== undefined) run.channels = num("channels");
  if (str("gpuTier")) run.gpuTier = str("gpuTier");
  if (str("gpuName")) run.gpuName = str("gpuName");

  switch (evt) {
    case "job_start":
    case "live_watch_start":
    case "cloud_resume_start":
      if (str("model")) run.model = str("model");
      break;
    case "model_load_done":
      if (str("backend")) run.backend = str("backend");
      if (num("threads") !== undefined) run.threads = num("threads");
      if (str("modelVariant")) run.variant = str("modelVariant");
      if (num("loadMs") !== undefined) {
        run.loadMs = (run.loadMs ?? 0) + num("loadMs")!;
      }
      break;
    case "first_chunk_done":
      if (str("backend")) run.backend = str("backend");
      run.chunks = Math.max(run.chunks ?? 0, 1);
      if (num("ms") !== undefined) {
        run.lastChunkMs = num("ms");
        run.maxChunkMs = Math.max(run.maxChunkMs ?? 0, num("ms")!);
      }
      break;
    case "chunk_progress": {
      const c = num("chunks") ?? num("idx");
      if (c !== undefined) run.chunks = Math.max(run.chunks ?? 0, c);
      const lms = num("lastMs");
      if (lms !== undefined) {
        run.lastChunkMs = lms;
        run.maxChunkMs = Math.max(run.maxChunkMs ?? 0, lms);
      }
      if (num("silentSkipped") !== undefined) run.silentSkipped = num("silentSkipped");
      break;
    }
    case "colab_wake_done":
      run.cloudProvider = "colab";
      if (num("wakeMs") !== undefined) run.wakeMs = (run.wakeMs ?? 0) + num("wakeMs")!;
      break;
    case "colab_upload_done":
    case "hf_upload_done":
      if (num("uploadMs") !== undefined) run.uploadMs = num("uploadMs");
      break;
    case "colab_done":
    case "hf_done":
      if (num("inferMs") !== undefined) run.inferMs = num("inferMs");
      if (num("downloadMs") !== undefined) run.downloadMs = num("downloadMs");
      if (str("model")) run.model = str("model");
      break;
    case "stream_done":
    case "remux_m4a_done":
    case "remux_pcm_done":
      if (str("model")) run.model = str("model");
      if (str("modelVariant")) run.variant = str("modelVariant");
      if (str("backend")) run.backend = str("backend");
      if (num("decodeMs") !== undefined) run.decodeMs = num("decodeMs");
      if (num("loadMs") !== undefined) run.loadMs = num("loadMs");
      else if (num("modelLoadMs") !== undefined) run.loadMs = num("modelLoadMs");
      if (num("inferMs") !== undefined) run.inferMs = num("inferMs");
      if (num("muxMs") !== undefined) run.muxMs = num("muxMs");
      if (num("muxWaitMs") !== undefined) run.muxWaitMs = num("muxWaitMs");
      if (num("totalMs") !== undefined) run.totalMs = num("totalMs");
      if (num("chunks") !== undefined) run.chunks = num("chunks");
      if (num("silentSkipped") !== undefined) run.silentSkipped = num("silentSkipped");
      if (cleanData.realTimeFactor !== undefined) {
        run.rtf = cleanData.realTimeFactor as number | null;
      }
      break;
    case "fallback": {
      const from = str("from") ?? "?";
      const to = str("to") ?? "?";
      const reason = str("reason");
      const note = reason ? `${from}->${to}: ${reason.slice(0, 90)}` : `${from}->${to}`;
      run.fallbacks = run.fallbacks ?? [];
      if (run.fallbacks.length < 8) {
        run.fallbacks.push(note);
      }
      break;
    }
    case "app_visibility": {
      const nowMs = Date.now();
      if (str("state") === "hidden") {
        hiddenStartByRun.set(runId, nowMs);
        run.bgHiddenCount = (run.bgHiddenCount ?? 0) + 1;
      } else if (str("state") === "visible") {
        const start = hiddenStartByRun.get(runId);
        if (start !== undefined) {
          hiddenStartByRun.delete(runId);
          run.bgHiddenMs = (run.bgHiddenMs ?? 0) + Math.max(0, nowMs - start);
        }
      }
      break;
    }
    case "job_done":
    case "cloud_resume_done":
    case "ckpt_resume_done":
      run.status = "done";
      if (num("elapsedSec") !== undefined && run.totalMs === undefined) {
        run.totalMs = Math.round(num("elapsedSec")! * 1000);
      }
      if (run.rtf === undefined && run.totalMs && run.durSec && run.durSec > 0) {
        run.rtf = Number((run.totalMs / 1000 / run.durSec).toFixed(2));
      }
      break;
    case "job_error":
    case "cloud_resume_error":
    case "ckpt_resume_error":
    case "live_watch_error":
    case "colab_error":
    case "hf_error":
      if (evt.endsWith("_error") && (evt === "job_error" || evt.includes("resume_error") || evt === "live_watch_error")) {
        run.status = "error";
      }
      run.error = str("msg") ?? str("error") ?? str("reason") ?? "unknown error";
      break;
    case "job_cancelled":
      run.status = "cancelled";
      break;
    default:
      break;
  }

  writeRawJsonArray(LS_DIAG_RUNS, runs, MAX_DIAG_RUNS, MAX_RUNS_STORAGE_BYTES);
}

/**
 * Append a privacy-safe diagnostic milestone synchronously to localStorage
 * so the exact step preceding an iOS Jetsam tab kill survives page reload.
 * Keeps a separate compact run summary table and folds non-anomalous chunk_progress
 * updates in-place so high-volume chunking never evicts earlier runs.
 */
export function logDiag(
  evt: string,
  data?: Record<string, string | number | boolean | null | undefined>
): void {
  const ts = new Date().toISOString();
  const cleanEvt = sanitizeString(evt, 80);
  const cleanData = sanitizeData(data);

  updateRunSummaries(cleanEvt, ts, cleanData);

  const entry: DiagEntry = { ts, evt: cleanEvt };
  if (cleanData) {
    entry.data = cleanData;
  }

  const existing = readRawJsonArray<DiagEntry>(LS_DIAG_LOGS);
  if (cleanEvt === "chunk_progress" && existing.length > 0) {
    const prev = existing[existing.length - 1];
    const sameRun = prev.evt === "chunk_progress" && prev.data?.runId === cleanData?.runId;
    if (sameRun) {
      const lastMs = typeof cleanData?.lastMs === "number" ? cleanData.lastMs : 0;
      const prevMs = typeof prev.data?.lastMs === "number" ? prev.data.lastMs : 0;
      const isSpike = lastMs >= 2500 || (prevMs > 0 && lastMs > prevMs * 2.8);
      if (isSpike && entry.data) {
        entry.data.spike = true;
        existing.push(entry);
      } else {
        existing[existing.length - 1] = entry;
      }
      writeRawJsonArray(LS_DIAG_LOGS, existing, MAX_DIAG_ENTRIES, MAX_DIAG_STORAGE_BYTES);
      return;
    }
  }

  existing.push(entry);
  writeRawJsonArray(LS_DIAG_LOGS, existing, MAX_DIAG_ENTRIES, MAX_DIAG_STORAGE_BYTES);
}

export function getDiagEntries(): DiagEntry[] {
  return readRawJsonArray<DiagEntry>(LS_DIAG_LOGS);
}

export function getDiagRuns(): DiagRunSummary[] {
  return readRawJsonArray<DiagRunSummary>(LS_DIAG_RUNS);
}

export function clearDiagLogs(): void {
  hiddenStartByRun.clear();
  lastInspectedFile = null;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.removeItem(LS_DIAG_LOGS);
      localStorage.removeItem(LS_DIAG_RUNS);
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
  const appVersion =
    typeof __APP_VERSION__ !== "undefined" ? String(__APP_VERSION__) : "2.0.0";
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
    appVersion,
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

function collectAnomalies(
  env: DiagEnvironmentSnapshot,
  runs: DiagRunSummary[],
  events: DiagEntry[],
  lastError?: string | null
): string[] {
  const issues: string[] = [];
  if (env.safeLowRam) issues.push("safeLowRam=true (prior crash recovery mode active)");
  if (!env.crossOriginIsolated) issues.push("crossOriginIsolated=false (single-thread WASM only)");
  if (!env.swControlled) issues.push("swControlled=false (reload once to activate offline SW)");
  if (
    env.storageUsageMb !== null &&
    env.storageQuotaMb !== null &&
    env.storageQuotaMb > 0 &&
    env.storageQuotaMb - env.storageUsageMb < 250
  ) {
    issues.push(
      `low_storage remaining=${(env.storageQuotaMb - env.storageUsageMb).toFixed(1)}MB`
    );
  }
  for (const r of runs) {
    if (r.status === "error" || r.error) {
      issues.push(`${r.runId} error: ${r.error || "failed"}`);
    }
    if (r.fallbacks && r.fallbacks.length > 0) {
      issues.push(`${r.runId} fallback: ${r.fallbacks.join(" | ")}`);
    }
    if ((r.bgHiddenMs ?? 0) > 1000) {
      issues.push(`${r.runId} backgrounded ${((r.bgHiddenMs ?? 0) / 1000).toFixed(1)}s`);
    }
  }
  const spikes = events.filter((e) => e.evt === "chunk_progress" && e.data?.spike);
  if (spikes.length > 0) {
    issues.push(`${spikes.length} slow chunk spike(s) logged`);
  }
  if (lastError) {
    issues.push(`lastError=${sanitizeString(lastError)}`);
  }
  return issues;
}

export function formatDiagnosticReport(extra?: {
  cacheStatus?: unknown;
  lastError?: string | null;
  asyncEnv?: Partial<DiagAsyncEnvExtras>;
}): string {
  const env = collectEnvironmentSnapshot(extra?.asyncEnv);
  const runs = getDiagRuns();
  const events = getDiagEntries();
  const anomalies = collectAnomalies(env, runs, events, extra?.lastError);
  const payload: Record<string, unknown> = {
    app: "YT Clean PWA",
    schema: "ytclean-diag-v2",
    generatedAt: new Date().toISOString(),
    env,
    anomalies,
    runs,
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

/**
 * Compact, token-efficient diagnostic digest designed specifically to paste or attach
 * to an AI coding agent: puts env, anomalies, 1-line-per-run metrics, and relative-offset
 * timeline grouped cleanly in ~60-120 lines instead of 1,000+ lines of raw JSON.
 */
export function formatAgentDiagnosticReport(extra?: {
  cacheStatus?: unknown;
  lastError?: string | null;
  asyncEnv?: Partial<DiagAsyncEnvExtras>;
}): string {
  const env = collectEnvironmentSnapshot(extra?.asyncEnv);
  const runs = getDiagRuns();
  const events = getDiagEntries();
  const anomalies = collectAnomalies(env, runs, events, extra?.lastError);
  const nowIso = new Date().toISOString();

  const lines: string[] = [];
  lines.push(
    `# YT Clean Diagnostics (Agent Report v2) | v=${env.appVersion} | generated=${nowIso} | build=${env.buildId}`
  );
  lines.push(
    `env: pwa=${env.standalone} cores=${env.cores ?? "?"} ramGb=${env.deviceMemory ?? "?"} coi=${env.crossOriginIsolated} webgpu=${env.hasWebGpu} opfs=${env.hasOpfs} webcodecs=${env.hasAudioDecoder}/${env.hasAudioEncoder} safeLowRam=${env.safeLowRam} online=${env.online}`
  );
  lines.push(
    `storage: swControlled=${env.swControlled} swCache=${env.swCache ?? "none"} usedMb=${env.storageUsageMb ?? "?"} quotaMb=${env.storageQuotaMb ?? "?"} notif=${env.notifPerm}`
  );
  lines.push(`ua: ${env.ua}`);
  if (extra?.cacheStatus !== undefined) {
    lines.push(`caches: ${JSON.stringify(extra.cacheStatus)}`);
  }
  if (extra?.lastError) {
    lines.push(`lastError: ${sanitizeString(extra.lastError)}`);
  }
  lines.push(
    anomalies.length > 0 ? `anomalies: ${JSON.stringify(anomalies)}` : "anomalies: none"
  );

  lines.push("");
  lines.push(`## Runs (${runs.length})`);
  if (runs.length === 0) {
    lines.push("(none)");
  } else {
    for (const r of runs) {
      lines.push(JSON.stringify(r));
    }
  }

  const runStartMs = new Map<string, number>();
  for (const r of runs) {
    const t = Date.parse(r.startedAt);
    if (!Number.isNaN(t)) runStartMs.set(r.runId, t);
  }

  lines.push("");
  lines.push(`## Timeline (${events.length} events)`);
  if (events.length === 0) {
    lines.push("(none)");
  } else {
    for (const ev of events) {
      const rid = typeof ev.data?.runId === "string" ? ev.data.runId : "-";
      let relStr = ev.ts.slice(11, 23);
      if (rid !== "-") {
        const evMs = Date.parse(ev.ts);
        let baseMs = runStartMs.get(rid);
        if (baseMs === undefined && !Number.isNaN(evMs)) {
          baseMs = evMs;
          runStartMs.set(rid, evMs);
        }
        if (baseMs !== undefined && !Number.isNaN(evMs)) {
          relStr = `+${Math.max(0, (evMs - baseMs) / 1000).toFixed(2)}s`;
        }
      }
      let dataRest = "";
      if (ev.data) {
        const rest: Record<string, DiagScalar> = {};
        for (const [k, v] of Object.entries(ev.data)) {
          if (k !== "runId") rest[k] = v;
        }
        if (Object.keys(rest).length > 0) {
          dataRest = ` ${JSON.stringify(rest)}`;
        }
      }
      lines.push(`${relStr} [${rid}] ${ev.evt}${dataRest}`);
    }
  }

  return lines.join("\n") + "\n";
}

export async function formatAgentDiagnosticReportAsync(extra?: {
  cacheStatus?: unknown;
  lastError?: string | null;
}): Promise<string> {
  const asyncEnv = await primeDiagnosticsEnv();
  return formatAgentDiagnosticReport({ ...extra, asyncEnv });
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
