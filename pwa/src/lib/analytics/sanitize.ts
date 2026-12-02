import { SENSITIVE_KEY_RE, redactSecrets } from "../redact.ts";

export interface D1PreparedStatementLike {
  bind(...values: unknown[]): D1PreparedStatementLike;
  first<T = Record<string, unknown>>(colName?: string): Promise<T | null>;
  all<T = Record<string, unknown>>(): Promise<{ results?: T[] }>;
  run(): Promise<{ success?: boolean; meta?: Record<string, unknown> }>;
}

export interface D1DatabaseLike {
  prepare(query: string): D1PreparedStatementLike;
  batch<T = unknown>(
    statements: D1PreparedStatementLike[]
  ): Promise<Array<{ results?: T[]; success?: boolean; meta?: Record<string, unknown> }>>;
}

export interface AnalyticsEnv {
  ANALYTICS_DB?: D1DatabaseLike;
  ANALYTICS_ADMIN_KEY?: string;
  ANALYTICS_RETENTION_DAYS?: string;
}

export const ALLOWED_TELEMETRY_EVENTS = [
  "app_open",
  "media_selected",
  "job_started",
  "job_completed",
  "job_failed",
  "job_cancelled",
  "file_inspect_error",
  "player_media_error",
  "export_saved",
] as const;

export type TelemetryEventType = (typeof ALLOWED_TELEMETRY_EVENTS)[number];

const ALLOWED_EVENT_SET = new Set<string>(ALLOWED_TELEMETRY_EVENTS);

export interface SanitizedTelemetryEvent {
  ts: string;
  anonId: string;
  sessionId: string | null;
  runId: string | null;
  eventType: TelemetryEventType;
  appVersion: string | null;
  buildId: string | null;
  os: string | null;
  browser: string | null;
  standalone: number;
  country: string | null;
  lang: string | null;
  hasWebGpu: number;
  cores: number | null;
  deviceMemoryGb: number | null;
  mediaType: string | null;
  container: string | null;
  sizeBytes: number | null;
  outputSizeBytes: number | null;
  durationSec: number | null;
  videoCodec: string | null;
  audioCodec: string | null;
  videoWidth: number | null;
  videoHeight: number | null;
  audioChannels: number | null;
  audioSampleRate: number | null;
  target: string | null;
  cloudProvider: string | null;
  model: string | null;
  backend: string | null;
  threads: number | null;
  preset: string | null;
  quality: string | null;
  elapsedMs: number | null;
  rtf: number | null;
  loadMs: number | null;
  decodeMs: number | null;
  inferMs: number | null;
  muxMs: number | null;
  wakeMs: number | null;
  uploadMs: number | null;
  downloadMs: number | null;
  chunks: number | null;
  silentSkipped: number | null;
  fallbacks: string | null;
  errorMsg: string | null;
  extraJson: string | null;
}

function redactText(raw: string, maxLen: number): string {
  return redactSecrets(raw, maxLen, true);
}

function cleanStr(val: unknown, maxLen = 64): string | null {
  if (typeof val !== "string") return null;
  const cleaned = redactText(val, maxLen);
  return cleaned.length > 0 ? cleaned : null;
}

function cleanInt(val: unknown, min = 0, max = Number.MAX_SAFE_INTEGER): number | null {
  if (typeof val !== "number" || !Number.isFinite(val)) return null;
  const rounded = Math.round(val);
  if (rounded < min || rounded > max) return null;
  return rounded;
}

function cleanFloat(val: unknown, min = 0, max = 1e9): number | null {
  if (typeof val !== "number" || !Number.isFinite(val)) return null;
  if (val < min || val > max) return null;
  return Number(val.toFixed(3));
}

function cleanBoolInt(val: unknown): number {
  return val === true || val === 1 || val === "1" ? 1 : 0;
}

function sanitizeExtra(raw: unknown): string | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const out: Record<string, string | number | boolean | null> = {};
  let count = 0;
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (count >= 24) break;
    if (SENSITIVE_KEY_RE.test(k)) continue;
    const key = cleanStr(k, 40);
    if (!key) continue;
    let nextVal: string | number | boolean | null | undefined;
    if (typeof v === "string") {
      nextVal = redactText(v, 120);
    } else if (typeof v === "number" && Number.isFinite(v)) {
      nextVal = v;
    } else if (typeof v === "boolean" || v === null) {
      nextVal = v;
    }
    if (nextVal === undefined) continue;
    out[key] = nextVal;
    if (JSON.stringify(out).length > 1024) {
      delete out[key];
      break;
    }
    count++;
  }
  if (count === 0) return null;
  return JSON.stringify(out);
}

/**
 * Validate, clamp, and redact a client telemetry payload prior to D1 persistence.
 */
export function sanitizeTelemetryEvent(
  raw: unknown,
  countryHeader?: string | null
): SanitizedTelemetryEvent | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;

  const eventTypeRaw = typeof obj.eventType === "string" ? obj.eventType.trim() : "";
  if (!ALLOWED_EVENT_SET.has(eventTypeRaw)) return null;

  const anonRaw = typeof obj.anonId === "string" ? obj.anonId.trim() : "";
  if (!/^[A-Za-z0-9_-]{4,64}$/.test(anonRaw)) return null;

  const parsedTs = typeof obj.ts === "string" ? Date.parse(obj.ts) : NaN;
  const nowMs = Date.now();
  const safeTsMs =
    Number.isFinite(parsedTs) && Math.abs(nowMs - parsedTs) < 30 * 86400_000
      ? parsedTs
      : nowMs;

  const rawFallbacks = Array.isArray(obj.fallbacks)
    ? obj.fallbacks
        .slice(0, 6)
        .map((x) => (typeof x === "string" ? redactText(x, 80) : ""))
        .filter(Boolean)
        .join(" | ")
    : typeof obj.fallbacks === "string"
      ? redactText(obj.fallbacks, 240)
      : null;

  const country = cleanStr(countryHeader ?? obj.country, 8)?.toUpperCase() ?? null;

  return {
    ts: new Date(safeTsMs).toISOString(),
    anonId: anonRaw,
    sessionId: cleanStr(obj.sessionId, 64),
    runId: cleanStr(obj.runId, 64),
    eventType: eventTypeRaw as TelemetryEventType,
    appVersion: cleanStr(obj.appVersion, 24),
    buildId: cleanStr(obj.buildId, 32),
    os: cleanStr(obj.os, 24),
    browser: cleanStr(obj.browser, 24),
    standalone: cleanBoolInt(obj.standalone),
    country,
    lang: cleanStr(obj.lang, 12),
    hasWebGpu: cleanBoolInt(obj.hasWebGpu),
    cores: cleanInt(obj.cores, 1, 256),
    deviceMemoryGb: cleanFloat(obj.deviceMemoryGb, 0.1, 1024),
    mediaType: cleanStr(obj.mediaType, 16),
    container: cleanStr(obj.container, 16)?.toLowerCase() ?? null,
    sizeBytes: cleanInt(obj.sizeBytes, 0, 100 * 1024 * 1024 * 1024),
    outputSizeBytes: cleanInt(obj.outputSizeBytes, 0, 100 * 1024 * 1024 * 1024),
    durationSec: cleanFloat(obj.durationSec, 0, 86400),
    videoCodec: cleanStr(obj.videoCodec, 32)?.toLowerCase() ?? null,
    audioCodec: cleanStr(obj.audioCodec, 32)?.toLowerCase() ?? null,
    videoWidth: cleanInt(obj.videoWidth, 1, 16384),
    videoHeight: cleanInt(obj.videoHeight, 1, 16384),
    audioChannels: cleanInt(obj.audioChannels, 1, 32),
    audioSampleRate: cleanInt(obj.audioSampleRate, 4000, 384000),
    target: cleanStr(obj.target, 24),
    cloudProvider: cleanStr(obj.cloudProvider, 24),
    model: cleanStr(obj.model, 48),
    backend: cleanStr(obj.backend, 24),
    threads: cleanInt(obj.threads, 1, 64),
    preset: cleanStr(obj.preset, 32),
    quality: cleanStr(obj.quality, 24),
    elapsedMs: cleanInt(obj.elapsedMs, 0, 86400_000),
    rtf: cleanFloat(obj.rtf, 0, 10000),
    loadMs: cleanInt(obj.loadMs, 0, 3600_000),
    decodeMs: cleanInt(obj.decodeMs, 0, 3600_000),
    inferMs: cleanInt(obj.inferMs, 0, 86400_000),
    muxMs: cleanInt(obj.muxMs, 0, 3600_000),
    wakeMs: cleanInt(obj.wakeMs, 0, 3600_000),
    uploadMs: cleanInt(obj.uploadMs, 0, 3600_000),
    downloadMs: cleanInt(obj.downloadMs, 0, 3600_000),
    chunks: cleanInt(obj.chunks, 0, 100000),
    silentSkipped: cleanInt(obj.silentSkipped, 0, 100000),
    fallbacks: rawFallbacks && rawFallbacks.length > 0 ? rawFallbacks.slice(0, 240) : null,
    errorMsg: cleanStr(obj.errorMsg, 240),
    extraJson: sanitizeExtra(obj.extra),
  };
}

/**
 * Build parameterized D1 upsert/insert statements for a sanitized telemetry event.
 */
export function buildStatementsForEvent(
  db: D1DatabaseLike,
  ev: SanitizedTelemetryEvent
): D1PreparedStatementLike[] {
  const isOpen = ev.eventType === "app_open" ? 1 : 0;
  const isUpload = ev.eventType === "media_selected" ? 1 : 0;
  const isDone = ev.eventType === "job_completed" ? 1 : 0;
  const isFailed = ev.eventType === "job_failed" ? 1 : 0;
  const addBytes = isUpload && ev.sizeBytes ? ev.sizeBytes : 0;
  const addDur = isUpload && ev.durationSec ? ev.durationSec : 0;

  const userUpsert = db
    .prepare(
      `INSERT INTO telemetry_users (
        anon_id, first_seen_at, last_seen_at, sessions_count, uploads_count,
        jobs_done_count, jobs_failed_count, total_bytes, total_duration_sec,
        app_version, os, browser, standalone, has_webgpu, cores, device_memory_gb, lang, country
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(anon_id) DO UPDATE SET
        last_seen_at = CASE WHEN excluded.last_seen_at > telemetry_users.last_seen_at THEN excluded.last_seen_at ELSE telemetry_users.last_seen_at END,
        sessions_count = telemetry_users.sessions_count + ?,
        uploads_count = telemetry_users.uploads_count + ?,
        jobs_done_count = telemetry_users.jobs_done_count + ?,
        jobs_failed_count = telemetry_users.jobs_failed_count + ?,
        total_bytes = telemetry_users.total_bytes + ?,
        total_duration_sec = telemetry_users.total_duration_sec + ?,
        app_version = COALESCE(excluded.app_version, telemetry_users.app_version),
        os = COALESCE(excluded.os, telemetry_users.os),
        browser = COALESCE(excluded.browser, telemetry_users.browser),
        standalone = CASE WHEN excluded.standalone = 1 THEN 1 ELSE telemetry_users.standalone END,
        has_webgpu = CASE WHEN excluded.has_webgpu = 1 THEN 1 ELSE telemetry_users.has_webgpu END,
        cores = COALESCE(excluded.cores, telemetry_users.cores),
        device_memory_gb = COALESCE(excluded.device_memory_gb, telemetry_users.device_memory_gb),
        lang = COALESCE(excluded.lang, telemetry_users.lang),
        country = COALESCE(excluded.country, telemetry_users.country)`
    )
    .bind(
      ev.anonId,
      ev.ts,
      ev.ts,
      isOpen || 1,
      isUpload,
      isDone,
      isFailed,
      addBytes,
      addDur,
      ev.appVersion,
      ev.os,
      ev.browser,
      ev.standalone,
      ev.hasWebGpu,
      ev.cores,
      ev.deviceMemoryGb,
      ev.lang,
      ev.country,
      isOpen,
      isUpload,
      isDone,
      isFailed,
      addBytes,
      addDur
    );

  const eventInsert = db
    .prepare(
      `INSERT INTO telemetry_events (
        ts, anon_id, session_id, run_id, event_type, app_version, build_id,
        os, browser, standalone, country, lang,
        media_type, container, size_bytes, output_size_bytes, duration_sec,
        video_codec, audio_codec, video_width, video_height, audio_channels, audio_sample_rate,
        target, cloud_provider, model, backend, threads, preset, quality,
        elapsed_ms, rtf, load_ms, decode_ms, infer_ms, mux_ms, wake_ms, upload_ms, download_ms,
        chunks, silent_skipped, fallbacks, error_msg, extra_json
      ) VALUES (
        ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?, ?, ?, ?, ?,
        ?, ?, ?, ?, ?
      )`
    )
    .bind(
      ev.ts,
      ev.anonId,
      ev.sessionId,
      ev.runId,
      ev.eventType,
      ev.appVersion,
      ev.buildId,
      ev.os,
      ev.browser,
      ev.standalone,
      ev.country,
      ev.lang,
      ev.mediaType,
      ev.container,
      ev.sizeBytes,
      ev.outputSizeBytes,
      ev.durationSec,
      ev.videoCodec,
      ev.audioCodec,
      ev.videoWidth,
      ev.videoHeight,
      ev.audioChannels,
      ev.audioSampleRate,
      ev.target,
      ev.cloudProvider,
      ev.model,
      ev.backend,
      ev.threads,
      ev.preset,
      ev.quality,
      ev.elapsedMs,
      ev.rtf,
      ev.loadMs,
      ev.decodeMs,
      ev.inferMs,
      ev.muxMs,
      ev.wakeMs,
      ev.uploadMs,
      ev.downloadMs,
      ev.chunks,
      ev.silentSkipped,
      ev.fallbacks,
      ev.errorMsg,
      ev.extraJson
    );

  return [userUpsert, eventInsert];
}
