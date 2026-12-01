import { SENSITIVE_KEY_RE, redactSecrets } from "./redact.ts";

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
  ): Promise<Array<{ results?: T[]; success?: boolean }>>;
}

export interface AnalyticsEnv {
  ANALYTICS_DB?: D1DatabaseLike;
  ANALYTICS_ADMIN_KEY?: string;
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
const MAX_TELEMETRY_BODY_BYTES = 16384;
const MAX_BATCH_EVENTS = 10;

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

function jsonResp(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

function constantTimeEquals(a: string, b: string): boolean {
  const maxLen = Math.max(a.length, b.length);
  let diff = a.length ^ b.length;
  for (let i = 0; i < maxLen; i++) {
    const ca = i < a.length ? a.charCodeAt(i) : 0;
    const cb = i < b.length ? b.charCodeAt(i) : 0;
    diff |= ca ^ cb;
  }
  return diff === 0;
}

function verifyAnalyticsAdmin(
  request: Request,
  _url: URL,
  env: AnalyticsEnv
): Response | null {
  const configured = env.ANALYTICS_ADMIN_KEY?.trim();
  if (!configured) {
    return jsonResp({ error: "ANALYTICS_ADMIN_KEY is not configured." }, 503);
  }
  const provided = request.headers.get("x-analytics-key")?.trim() || "";
  if (!provided || !constantTimeEquals(provided, configured)) {
    return jsonResp({ error: "Unauthorized analytics key." }, 401);
  }
  return null;
}

export type AnalyticsRange = "24h" | "7d" | "30d" | "all";

function parseRange(raw: string | null): { range: AnalyticsRange; sinceIso: string } {
  const now = Date.now();
  if (raw === "7d") {
    return { range: "7d", sinceIso: new Date(now - 7 * 86400_000).toISOString() };
  }
  if (raw === "30d") {
    return { range: "30d", sinceIso: new Date(now - 30 * 86400_000).toISOString() };
  }
  if (raw === "all") {
    return { range: "all", sinceIso: "1970-01-01T00:00:00.000Z" };
  }
  return { range: "24h", sinceIso: new Date(now - 86400_000).toISOString() };
}

function buildStatementsForEvent(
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

async function handleTelemetryIngest(
  request: Request,
  env: AnalyticsEnv
): Promise<Response> {
  const lenHeader = Number(request.headers.get("content-length") || 0);
  if (Number.isFinite(lenHeader) && lenHeader > MAX_TELEMETRY_BODY_BYTES) {
    return jsonResp({ error: "Payload too large" }, 413);
  }

  let rawText = "";
  try {
    rawText = await request.text();
  } catch {
    return jsonResp({ error: "Invalid request body" }, 400);
  }
  if (rawText.length > MAX_TELEMETRY_BODY_BYTES) {
    return jsonResp({ error: "Payload too large" }, 413);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return jsonResp({ error: "Invalid JSON" }, 400);
  }

  const rawItems: unknown[] =
    parsed &&
    typeof parsed === "object" &&
    !Array.isArray(parsed) &&
    Array.isArray((parsed as { events?: unknown[] }).events)
      ? (parsed as { events: unknown[] }).events.slice(0, MAX_BATCH_EVENTS)
      : [parsed];

  const cfCountry =
    (request as Request & { cf?: { country?: string } }).cf?.country ||
    request.headers.get("cf-ipcountry") ||
    null;

  const validEvents: SanitizedTelemetryEvent[] = [];
  for (const item of rawItems) {
    const sanitized = sanitizeTelemetryEvent(item, cfCountry);
    if (sanitized) validEvents.push(sanitized);
  }

  if (validEvents.length === 0) {
    return jsonResp({ ok: true, stored: false, accepted: 0 }, 202);
  }

  if (!env.ANALYTICS_DB) {
    return jsonResp({ ok: true, stored: false, accepted: validEvents.length }, 202);
  }

  try {
    const stmts: D1PreparedStatementLike[] = [];
    for (const ev of validEvents) {
      stmts.push(...buildStatementsForEvent(env.ANALYTICS_DB, ev));
    }
    await env.ANALYTICS_DB.batch(stmts);
    return jsonResp({ ok: true, stored: true, accepted: validEvents.length }, 202);
  } catch (err) {
    return jsonResp(
      {
        ok: false,
        stored: false,
        error: err instanceof Error ? err.message.slice(0, 120) : "D1 write error",
      },
      500
    );
  }
}

async function querySummary(
  db: D1DatabaseLike,
  range: AnalyticsRange,
  sinceIso: string
): Promise<Record<string, unknown>> {
  const active15mIso = new Date(Date.now() - 15 * 60_000).toISOString();

  const [
    userTotalsRow,
    eventTotalsRow,
    versionsRes,
    platformsRes,
    modelsRes,
    mediaTypesRes,
    containersRes,
    codecsRes,
    resolutionsRes,
    sizeBucketsRes,
    countriesRes,
    hourlyRes,
    recentErrorsRes,
    recentUsersRes,
    recentEventsRes,
  ] = await Promise.all([
    db
      .prepare(
        `SELECT
          COUNT(*) AS totalUsers,
          SUM(CASE WHEN last_seen_at >= ? THEN 1 ELSE 0 END) AS activeUsers,
          SUM(CASE WHEN last_seen_at >= ? THEN 1 ELSE 0 END) AS activeNow15m,
          SUM(sessions_count) AS totalSessions
        FROM telemetry_users`
      )
      .bind(sinceIso, active15mIso)
      .first<Record<string, number | null>>(),
    db
      .prepare(
        `SELECT
          SUM(CASE WHEN event_type = 'media_selected' THEN 1 ELSE 0 END) AS mediaSelected,
          SUM(CASE WHEN event_type = 'job_started' THEN 1 ELSE 0 END) AS jobsStarted,
          SUM(CASE WHEN event_type = 'job_completed' THEN 1 ELSE 0 END) AS jobsCompleted,
          SUM(CASE WHEN event_type = 'job_failed' THEN 1 ELSE 0 END) AS jobsFailed,
          SUM(CASE WHEN event_type = 'job_cancelled' THEN 1 ELSE 0 END) AS jobsCancelled,
          SUM(CASE WHEN event_type = 'media_selected' THEN COALESCE(size_bytes, 0) ELSE 0 END) AS totalInputBytes,
          SUM(CASE WHEN event_type = 'media_selected' THEN COALESCE(duration_sec, 0) ELSE 0 END) AS totalDurationSec,
          AVG(CASE WHEN event_type = 'job_completed' AND rtf IS NOT NULL THEN rtf END) AS avgRtf,
          AVG(CASE WHEN event_type = 'job_completed' AND infer_ms IS NOT NULL THEN infer_ms END) AS avgInferMs
        FROM telemetry_events
        WHERE ts >= ?`
      )
      .bind(sinceIso)
      .first<Record<string, number | null>>(),
    db
      .prepare(
        `SELECT COALESCE(app_version, 'unknown') AS name, COUNT(DISTINCT anon_id) AS users, COUNT(*) AS events
        FROM telemetry_events
        WHERE ts >= ?
        GROUP BY COALESCE(app_version, 'unknown')
        ORDER BY users DESC, events DESC
        LIMIT 12`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT COALESCE(os, 'Other') AS os, COALESCE(browser, 'Other') AS browser,
          COUNT(DISTINCT anon_id) AS users,
          SUM(CASE WHEN standalone = 1 THEN 1 ELSE 0 END) AS pwaEvents,
          COUNT(*) AS events
        FROM telemetry_events
        WHERE ts >= ?
        GROUP BY COALESCE(os, 'Other'), COALESCE(browser, 'Other')
        ORDER BY users DESC, events DESC
        LIMIT 12`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT COALESCE(model, target, 'unknown') AS model,
          COALESCE(backend, target, 'unknown') AS backend,
          COUNT(*) AS total,
          SUM(CASE WHEN event_type = 'job_completed' THEN 1 ELSE 0 END) AS completed,
          SUM(CASE WHEN event_type = 'job_failed' THEN 1 ELSE 0 END) AS failed,
          AVG(CASE WHEN event_type = 'job_completed' AND rtf IS NOT NULL THEN rtf END) AS avgRtf,
          AVG(CASE WHEN event_type = 'job_completed' AND elapsed_ms IS NOT NULL THEN elapsed_ms END) AS avgElapsedMs
        FROM telemetry_events
        WHERE ts >= ? AND event_type IN ('job_completed', 'job_failed', 'job_cancelled')
        GROUP BY COALESCE(model, target, 'unknown'), COALESCE(backend, target, 'unknown')
        ORDER BY total DESC
        LIMIT 12`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT COALESCE(media_type, 'unknown') AS name, COUNT(*) AS count
        FROM telemetry_events
        WHERE ts >= ? AND event_type = 'media_selected'
        GROUP BY COALESCE(media_type, 'unknown')
        ORDER BY count DESC`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT COALESCE(container, 'unknown') AS name, COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS totalBytes
        FROM telemetry_events
        WHERE ts >= ? AND event_type = 'media_selected'
        GROUP BY COALESCE(container, 'unknown')
        ORDER BY count DESC
        LIMIT 10`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT COALESCE(video_codec, 'audio-only') AS videoCodec,
          COALESCE(audio_codec, 'unknown') AS audioCodec,
          COUNT(*) AS count
        FROM telemetry_events
        WHERE ts >= ? AND event_type = 'media_selected'
        GROUP BY COALESCE(video_codec, 'audio-only'), COALESCE(audio_codec, 'unknown')
        ORDER BY count DESC
        LIMIT 10`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT
          CASE
            WHEN media_type = 'audio' OR video_height IS NULL THEN 'Audio-only'
            WHEN MAX(COALESCE(video_width, 0), COALESCE(video_height, 0)) >= 3840 THEN '4K'
            WHEN MAX(COALESCE(video_width, 0), COALESCE(video_height, 0)) >= 2560 THEN '1440p'
            WHEN MAX(COALESCE(video_width, 0), COALESCE(video_height, 0)) >= 1920 THEN '1080p'
            WHEN MAX(COALESCE(video_width, 0), COALESCE(video_height, 0)) >= 1280 THEN '720p'
            ELSE '<=480p'
          END AS name,
          COUNT(*) AS count
        FROM telemetry_events
        WHERE ts >= ? AND event_type = 'media_selected'
        GROUP BY name
        ORDER BY count DESC`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT
          CASE
            WHEN COALESCE(size_bytes, 0) < 10485760 THEN '<10MB'
            WHEN size_bytes < 52428800 THEN '10-50MB'
            WHEN size_bytes < 209715200 THEN '50-200MB'
            ELSE '200MB+'
          END AS name,
          COUNT(*) AS count
        FROM telemetry_events
        WHERE ts >= ? AND event_type = 'media_selected'
        GROUP BY name
        ORDER BY count DESC`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT COALESCE(country, '??') AS name, COUNT(DISTINCT anon_id) AS users, COUNT(*) AS events
        FROM telemetry_events
        WHERE ts >= ?
        GROUP BY COALESCE(country, '??')
        ORDER BY users DESC, events DESC
        LIMIT 12`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT substr(ts, 1, 13) || ':00' AS bucket,
          COUNT(*) AS events,
          SUM(CASE WHEN event_type = 'media_selected' THEN 1 ELSE 0 END) AS uploads,
          SUM(CASE WHEN event_type = 'job_completed' THEN 1 ELSE 0 END) AS completed,
          SUM(CASE WHEN event_type = 'job_failed' THEN 1 ELSE 0 END) AS failed
        FROM telemetry_events
        WHERE ts >= ?
        GROUP BY substr(ts, 1, 13)
        ORDER BY bucket ASC
        LIMIT 72`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT ts, anon_id AS anonId, event_type AS eventType, app_version AS appVersion,
          os, browser, model, backend, fallbacks, error_msg AS errorMsg
        FROM telemetry_events
        WHERE ts >= ? AND (
          event_type IN ('job_failed', 'file_inspect_error', 'player_media_error')
          OR (fallbacks IS NOT NULL AND fallbacks != '')
        )
        ORDER BY ts DESC
        LIMIT 25`
      )
      .bind(sinceIso)
      .all(),
    db
      .prepare(
        `SELECT anon_id AS anonId, first_seen_at AS firstSeenAt, last_seen_at AS lastSeenAt,
          sessions_count AS sessionsCount, uploads_count AS uploadsCount,
          jobs_done_count AS jobsDoneCount, jobs_failed_count AS jobsFailedCount,
          total_bytes AS totalBytes, total_duration_sec AS totalDurationSec,
          app_version AS appVersion, os, browser, standalone,
          has_webgpu AS hasWebGpu, cores, device_memory_gb AS deviceMemoryGb,
          lang, country
        FROM telemetry_users
        ORDER BY last_seen_at DESC
        LIMIT 30`
      )
      .all(),
    db
      .prepare(
        `SELECT ts, anon_id AS anonId, event_type AS eventType, app_version AS appVersion,
          os, browser, country, media_type AS mediaType, container,
          size_bytes AS sizeBytes, output_size_bytes AS outputSizeBytes,
          duration_sec AS durationSec, video_width AS videoWidth, video_height AS videoHeight,
          video_codec AS videoCodec, audio_codec AS audioCodec,
          target, model, backend, elapsed_ms AS elapsedMs, rtf, error_msg AS errorMsg
        FROM telemetry_events
        WHERE ts >= ?
        ORDER BY ts DESC
        LIMIT 60`
      )
      .bind(sinceIso)
      .all(),
  ]);

  const jobsCompleted = Number(eventTotalsRow?.jobsCompleted ?? 0);
  const jobsFailed = Number(eventTotalsRow?.jobsFailed ?? 0);
  const finishedTotal = jobsCompleted + jobsFailed;
  const successRatePct =
    finishedTotal > 0 ? Number(((jobsCompleted / finishedTotal) * 100).toFixed(1)) : 100;

  return {
    range,
    generatedAt: new Date().toISOString(),
    totals: {
      totalUsers: Number(userTotalsRow?.totalUsers ?? 0),
      activeUsers: Number(userTotalsRow?.activeUsers ?? 0),
      activeNow15m: Number(userTotalsRow?.activeNow15m ?? 0),
      totalSessions: Number(userTotalsRow?.totalSessions ?? 0),
      mediaSelected: Number(eventTotalsRow?.mediaSelected ?? 0),
      jobsStarted: Number(eventTotalsRow?.jobsStarted ?? 0),
      jobsCompleted,
      jobsFailed,
      jobsCancelled: Number(eventTotalsRow?.jobsCancelled ?? 0),
      successRatePct,
      totalInputBytes: Number(eventTotalsRow?.totalInputBytes ?? 0),
      totalDurationSec: Number((eventTotalsRow?.totalDurationSec ?? 0).toFixed(1)),
      avgRtf:
        eventTotalsRow?.avgRtf != null ? Number(Number(eventTotalsRow.avgRtf).toFixed(2)) : null,
      avgInferMs:
        eventTotalsRow?.avgInferMs != null ? Math.round(Number(eventTotalsRow.avgInferMs)) : null,
    },
    versions: versionsRes.results ?? [],
    platforms: platformsRes.results ?? [],
    models: modelsRes.results ?? [],
    mediaTypes: mediaTypesRes.results ?? [],
    containers: containersRes.results ?? [],
    codecs: codecsRes.results ?? [],
    resolutions: resolutionsRes.results ?? [],
    sizeBuckets: sizeBucketsRes.results ?? [],
    countries: countriesRes.results ?? [],
    hourlySeries: hourlyRes.results ?? [],
    recentErrors: recentErrorsRes.results ?? [],
    recentUsers: recentUsersRes.results ?? [],
    recentEvents: recentEventsRes.results ?? [],
  };
}

function csvEscape(val: unknown): string {
  if (val === null || val === undefined) return "";
  const str = String(val);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

async function handleExport(
  db: D1DatabaseLike,
  range: AnalyticsRange,
  sinceIso: string,
  format: string
): Promise<Response> {
  const res = await db
    .prepare(
      `SELECT id, ts, anon_id, session_id, run_id, event_type, app_version, build_id,
        os, browser, standalone, country, lang, media_type, container,
        size_bytes, output_size_bytes, duration_sec, video_codec, audio_codec,
        video_width, video_height, audio_channels, audio_sample_rate,
        target, cloud_provider, model, backend, threads, preset, quality,
        elapsed_ms, rtf, load_ms, decode_ms, infer_ms, mux_ms,
        wake_ms, upload_ms, download_ms, chunks, silent_skipped,
        fallbacks, error_msg, extra_json
      FROM telemetry_events
      WHERE ts >= ?
      ORDER BY ts DESC
      LIMIT 1000`
    )
    .bind(sinceIso)
    .all<Record<string, unknown>>();

  const rows = res.results ?? [];

  if (format === "csv") {
    const cols = [
      "id",
      "ts",
      "anon_id",
      "session_id",
      "run_id",
      "event_type",
      "app_version",
      "build_id",
      "os",
      "browser",
      "standalone",
      "country",
      "lang",
      "media_type",
      "container",
      "size_bytes",
      "output_size_bytes",
      "duration_sec",
      "video_codec",
      "audio_codec",
      "video_width",
      "video_height",
      "audio_channels",
      "audio_sample_rate",
      "target",
      "cloud_provider",
      "model",
      "backend",
      "threads",
      "preset",
      "quality",
      "elapsed_ms",
      "rtf",
      "load_ms",
      "decode_ms",
      "infer_ms",
      "mux_ms",
      "wake_ms",
      "upload_ms",
      "download_ms",
      "chunks",
      "silent_skipped",
      "fallbacks",
      "error_msg",
      "extra_json",
    ];
    const lines = [cols.join(",")];
    for (const row of rows) {
      lines.push(cols.map((c) => csvEscape(row[c])).join(","));
    }
    return new Response(lines.join("\n"), {
      status: 200,
      headers: {
        "Content-Type": "text/csv; charset=utf-8",
        "Content-Disposition": `attachment; filename="ytclean-analytics-${range}.csv"`,
        "Cache-Control": "no-store",
      },
    });
  }

  return new Response(
    JSON.stringify(
      {
        range,
        exportedAt: new Date().toISOString(),
        count: rows.length,
        events: rows,
      },
      null,
      2
    ),
    {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Disposition": `attachment; filename="ytclean-analytics-${range}.json"`,
        "Cache-Control": "no-store",
      },
    }
  );
}

export function renderAnalyticsDashboardHtml(): string {
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>YT Clean · Live Analytics</title>
<style>
  :root {
    --bg: #f6f4ef;
    --card: #ffffff;
    --subtle: #eeebe3;
    --border: #e3ded4;
    --ink: #1a1915;
    --muted: #6e695f;
    --accent: #c85a32;
    --sage: #246a45;
    --sage-bg: #e7f4ec;
    --err: #b3362c;
    --err-bg: #fbeceb;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #141310;
      --card: #1d1b17;
      --subtle: #282520;
      --border: #322e28;
      --ink: #f3efe6;
      --muted: #a69f91;
      --accent: #e06d44;
      --sage: #6ad196;
      --sage-bg: #183224;
      --err: #f2847b;
      --err-bg: #361c1a;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 20px 16px 48px; }
  .top {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  .sub { font-size: 12px; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pills {
    display: inline-flex; background: var(--subtle); padding: 3px; border-radius: 10px;
    border: 1px solid var(--border);
  }
  .btn, .pill {
    border: 1px solid var(--border); background: var(--card); color: var(--ink);
    border-radius: 9px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .pill { border: none; background: transparent; color: var(--muted); }
  .pill.active { background: var(--card); color: var(--ink); box-shadow: 0 1px 2px rgba(0,0,0,.08); }
  .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  .live-dot {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px;
    border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--sage-bg); color: var(--sage);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .auth-box {
    max-width: 420px; margin: 64px auto; background: var(--card);
    border: 1px solid var(--border); border-radius: 18px; padding: 24px;
  }
  .auth-box input {
    width: 100%; padding: 10px 12px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--bg); color: var(--ink); font-family: monospace; margin: 12px 0;
  }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
  .kpi-val { font-size: 24px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px; margin-bottom: 14px;
  }
  .card h2 { margin: 0 0 10px; font-size: 13px; font-weight: 700; }
  .bar-row { margin-bottom: 8px; font-size: 12px; }
  .bar-top { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 3px; }
  .bar-track { height: 6px; border-radius: 999px; background: var(--subtle); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; background: var(--accent); }
  .spark {
    display: flex; align-items: flex-end; gap: 3px; height: 70px; padding-top: 8px;
  }
  .spark-col {
    flex: 1; min-width: 4px; background: var(--accent); border-radius: 3px 3px 0 0; opacity: .85;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td {
    text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border);
    white-space: nowrap; max-width: 260px; overflow: hidden; text-overflow: ellipsis;
  }
  th { font-size: 11px; color: var(--muted); font-weight: 600; }
  .table-wrap { overflow-x: auto; }
  .tag {
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--subtle);
  }
  .tag.ok { background: var(--sage-bg); color: var(--sage); }
  .tag.err { background: var(--err-bg); color: var(--err); }
  .err-banner {
    padding: 10px 14px; border-radius: 10px; background: var(--err-bg); color: var(--err);
    font-size: 12px; margin-bottom: 12px; display: none;
  }
</style>
</head>
<body>
<div class="wrap">
  <div id="authView" class="auth-box" style="display:none">
    <h2>YT Clean Analytics</h2>
    <p class="sub">Enter your Cloudflare Worker <code>ANALYTICS_ADMIN_KEY</code> to view live telemetry.</p>
    <input id="keyInput" type="password" placeholder="Admin key" autocomplete="off" />
    <div style="display:flex;gap:8px;justify-content:flex-end">
      <button id="loginBtn" class="btn primary">Unlock Dashboard</button>
    </div>
    <p id="authErr" class="sub" style="color:var(--err);margin-top:10px"></p>
  </div>

  <div id="dashView" style="display:none">
    <div class="top">
      <div>
        <h1>YT Clean · Live Analytics</h1>
        <div id="metaLine" class="sub">Loading…</div>
      </div>
      <div class="controls">
        <span class="live-dot"><span class="dot"></span><span id="liveLabel">Live 10s</span></span>
        <div class="pills" id="rangePills">
          <button class="pill active" data-range="24h">24h</button>
          <button class="pill" data-range="7d">7d</button>
          <button class="pill" data-range="30d">30d</button>
          <button class="pill" data-range="all">All</button>
        </div>
        <button id="autoBtn" class="btn">Auto: ON</button>
        <button id="refreshBtn" class="btn">Refresh</button>
        <button id="csvBtn" class="btn">CSV</button>
        <button id="jsonBtn" class="btn">JSON</button>
        <button id="logoutBtn" class="btn">Lock</button>
      </div>
    </div>

    <div id="errBanner" class="err-banner"></div>
    <div id="kpis" class="kpis"></div>

    <div class="card" style="margin-bottom:14px">
      <h2>Activity Timeline</h2>
      <div id="spark" class="spark"></div>
    </div>

    <div id="breakdowns" class="grid"></div>

    <div class="card" style="margin-bottom:14px">
      <h2>Recent Errors &amp; Fallbacks</h2>
      <div class="table-wrap"><table id="errTable"></table></div>
    </div>

    <div class="card" style="margin-bottom:14px">
      <h2>Active Users (Latest 30)</h2>
      <div class="table-wrap"><table id="usersTable"></table></div>
    </div>

    <div class="card">
      <h2>Live Event Feed (Latest 60)</h2>
      <div class="table-wrap"><table id="eventsTable"></table></div>
    </div>
  </div>
</div>

<script>
(function(){
  var KEY_STORAGE = "ytclean_analytics_key";
  var state = { range: "24h", auto: true, timer: null };

  function esc(s){
    return String(s == null ? "" : s)
      .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
  }
  function fmtBytes(b){
    b = Number(b || 0);
    if (b >= 1073741824) return (b/1073741824).toFixed(2) + " GB";
    if (b >= 1048576) return (b/1048576).toFixed(1) + " MB";
    if (b >= 1024) return (b/1024).toFixed(0) + " KB";
    return b + " B";
  }
  function fmtDur(s){
    s = Number(s || 0);
    if (s >= 3600) return (s/3600).toFixed(1) + " h";
    if (s >= 60) return (s/60).toFixed(1) + " min";
    return s.toFixed(0) + " s";
  }
  function getKey(){ return sessionStorage.getItem(KEY_STORAGE) || ""; }
  function setKey(k){ sessionStorage.setItem(KEY_STORAGE, k); }

  function showAuth(msg){
    document.getElementById("authView").style.display = "block";
    document.getElementById("dashView").style.display = "none";
    document.getElementById("authErr").textContent = msg || "";
  }
  function showDash(){
    document.getElementById("authView").style.display = "none";
    document.getElementById("dashView").style.display = "block";
  }

  function renderBars(title, items, labelFn, valFn){
    var max = 1;
    for (var i=0;i<items.length;i++){
      var v = valFn(items[i]);
      if (v > max) max = v;
    }
    var html = '<div class="card"><h2>' + esc(title) + '</h2>';
    if (!items.length) return html + '<div class="sub">No data yet</div></div>';
    for (var j=0;j<items.length;j++){
      var it = items[j];
      var val = valFn(it);
      var pct = Math.max(4, Math.round((val / max) * 100));
      html += '<div class="bar-row"><div class="bar-top"><span>' + esc(labelFn(it)) + '</span><span>' + esc(val) + '</span></div>' +
        '<div class="bar-track"><div class="bar-fill" style="width:' + pct + '%"></div></div></div>';
    }
    return html + '</div>';
  }

  function renderData(d){
    var t = d.totals || {};
    document.getElementById("metaLine").textContent =
      "Range: " + d.range + " · Updated: " + (d.generatedAt || "").replace("T"," ").slice(0,19) + " UTC";

    var kpis = [
      ["Total Users", t.totalUsers, "Active now (15m): " + (t.activeNow15m || 0) + " · Range: " + (t.activeUsers || 0)],
      ["Sessions", t.totalSessions, "All-time opens"],
      ["Files Picked", t.mediaSelected, fmtBytes(t.totalInputBytes) + " · " + fmtDur(t.totalDurationSec)],
      ["Jobs Done / Failed", (t.jobsCompleted||0) + " / " + (t.jobsFailed||0), "Success rate: " + (t.successRatePct||100) + "%"],
      ["Avg Speed (RTF)", t.avgRtf != null ? t.avgRtf + "x" : "—", t.avgInferMs != null ? "Avg infer " + (t.avgInferMs/1000).toFixed(1) + "s" : "Lower RTF = faster"],
      ["Jobs Cancelled", t.jobsCancelled || 0, "Started: " + (t.jobsStarted || 0)],
    ];
    document.getElementById("kpis").innerHTML = kpis.map(function(k){
      return '<div class="card"><div class="kpi-label">' + esc(k[0]) + '</div><div class="kpi-val">' + esc(k[1]) + '</div><div class="kpi-sub">' + esc(k[2]) + '</div></div>';
    }).join("");

    var series = d.hourlySeries || [];
    var sMax = 1;
    series.forEach(function(s){ if (s.events > sMax) sMax = s.events; });
    document.getElementById("spark").innerHTML = series.length
      ? series.map(function(s){
          var h = Math.max(6, Math.round((s.events / sMax) * 60));
          return '<div class="spark-col" title="' + esc(s.bucket + ": " + s.events + " events, " + s.completed + " done") + '" style="height:' + h + 'px"></div>';
        }).join("")
      : '<span class="sub">No timeline events in range</span>';

    var bHtml = "";
    bHtml += renderBars("App Versions", d.versions || [], function(x){ return "v" + x.name + " (" + x.events + " ev)"; }, function(x){ return x.users; });
    bHtml += renderBars("Platforms & Browsers", d.platforms || [], function(x){ return x.os + " · " + x.browser + " (PWA:" + x.pwaEvents + ")"; }, function(x){ return x.users; });
    bHtml += renderBars("Models & Backends", d.models || [], function(x){
      return x.model + " [" + x.backend + "] · " + (x.avgRtf != null ? Number(x.avgRtf).toFixed(2) + "x" : "—") + " · err:" + x.failed;
    }, function(x){ return x.total; });
    bHtml += renderBars("Resolutions", d.resolutions || [], function(x){ return x.name; }, function(x){ return x.count; });
    bHtml += renderBars("Containers", d.containers || [], function(x){ return x.name + " (" + fmtBytes(x.totalBytes) + ")"; }, function(x){ return x.count; });
    bHtml += renderBars("Codecs", d.codecs || [], function(x){ return x.videoCodec + " / " + x.audioCodec; }, function(x){ return x.count; });
    bHtml += renderBars("File Size Buckets", d.sizeBuckets || [], function(x){ return x.name; }, function(x){ return x.count; });
    bHtml += renderBars("Countries", d.countries || [], function(x){ return x.name + " (" + x.events + " ev)"; }, function(x){ return x.users; });
    document.getElementById("breakdowns").innerHTML = bHtml;

    var errs = d.recentErrors || [];
    document.getElementById("errTable").innerHTML =
      "<tr><th>Time</th><th>User</th><th>Event</th><th>Ver</th><th>Device</th><th>Model</th><th>Details</th></tr>" +
      (errs.length ? errs.map(function(e){
        return "<tr><td>" + esc((e.ts||"").slice(0,19).replace("T"," ")) + "</td><td><code>" + esc(e.anonId) + "</code></td>" +
          "<td><span class=\\"tag err\\">" + esc(e.eventType) + "</span></td><td>" + esc(e.appVersion) + "</td>" +
          "<td>" + esc((e.os||"") + "/" + (e.browser||"")) + "</td><td>" + esc((e.model||"") + " " + (e.backend||"")) + "</td>" +
          "<td title=\\"" + esc(e.errorMsg || e.fallbacks) + "\\">" + esc(e.errorMsg || e.fallbacks || "—") + "</td></tr>";
      }).join("") : "<tr><td colspan=\\"7\\" class=\\"sub\\">No errors or fallbacks in this range</td></tr>");

    var users = d.recentUsers || [];
    document.getElementById("usersTable").innerHTML =
      "<tr><th>Anon ID</th><th>Last Seen</th><th>Ver</th><th>Device</th><th>PWA</th><th>WebGPU</th><th>Country</th><th>Uploads</th><th>Data</th><th>Done/Fail</th></tr>" +
      (users.length ? users.map(function(u){
        return "<tr><td><code>" + esc(u.anonId) + "</code></td><td>" + esc((u.lastSeenAt||"").slice(0,19).replace("T"," ")) + "</td>" +
          "<td>" + esc(u.appVersion) + "</td><td>" + esc((u.os||"?") + " · " + (u.browser||"?")) + "</td>" +
          "<td>" + (u.standalone ? "Yes" : "No") + "</td><td>" + (u.hasWebGpu ? "Yes" : "No") + "</td>" +
          "<td>" + esc(u.country || "—") + "</td><td>" + esc(u.uploadsCount) + "</td>" +
          "<td>" + esc(fmtBytes(u.totalBytes) + " · " + fmtDur(u.totalDurationSec)) + "</td>" +
          "<td>" + esc(u.jobsDoneCount + " / " + u.jobsFailedCount) + "</td></tr>";
      }).join("") : "<tr><td colspan=\\"10\\" class=\\"sub\\">No users recorded yet</td></tr>");

    var evs = d.recentEvents || [];
    document.getElementById("eventsTable").innerHTML =
      "<tr><th>Time</th><th>User</th><th>Event</th><th>Ver</th><th>Device</th><th>Media</th><th>Engine</th><th>Perf</th></tr>" +
      (evs.length ? evs.map(function(e){
        var media = [e.mediaType, e.container, e.sizeBytes ? fmtBytes(e.sizeBytes) : "", e.durationSec ? fmtDur(e.durationSec) : "", e.videoHeight ? (e.videoWidth+"x"+e.videoHeight) : ""].filter(Boolean).join(" · ");
        var eng = [e.target, e.model, e.backend].filter(Boolean).join(" · ");
        var perf = [e.elapsedMs != null ? (e.elapsedMs/1000).toFixed(1)+"s" : "", e.rtf != null ? e.rtf+"x" : "", e.errorMsg].filter(Boolean).join(" · ");
        var cls = e.eventType === "job_completed" ? "ok" : (e.eventType.indexOf("fail")>=0 || e.eventType.indexOf("error")>=0 ? "err" : "");
        return "<tr><td>" + esc((e.ts||"").slice(0,19).replace("T"," ")) + "</td><td><code>" + esc(e.anonId) + "</code></td>" +
          "<td><span class=\\"tag " + cls + "\\">" + esc(e.eventType) + "</span></td><td>" + esc(e.appVersion) + "</td>" +
          "<td>" + esc((e.os||"?") + " · " + (e.browser||"?")) + "</td><td>" + esc(media || "—") + "</td>" +
          "<td>" + esc(eng || "—") + "</td><td title=\\"" + esc(perf) + "\\">" + esc(perf || "—") + "</td></tr>";
      }).join("") : "<tr><td colspan=\\"8\\" class=\\"sub\\">No events yet</td></tr>");
  }

  async function loadSummary(){
    var k = getKey();
    if (!k) { showAuth(); return; }
    var banner = document.getElementById("errBanner");
    try {
      var res = await fetch("/api/analytics/summary?range=" + encodeURIComponent(state.range), {
        headers: { "x-analytics-key": k }
      });
      if (res.status === 401 || res.status === 503) {
        sessionStorage.removeItem(KEY_STORAGE);
        showAuth(res.status === 401 ? "Invalid admin key." : "ANALYTICS_ADMIN_KEY not set on server.");
        return;
      }
      if (!res.ok) throw new Error("HTTP " + res.status);
      var data = await res.json();
      banner.style.display = "none";
      showDash();
      renderData(data);
    } catch (err) {
      banner.textContent = "Failed to refresh: " + (err && err.message ? err.message : err);
      banner.style.display = "block";
    }
  }

  async function downloadExport(fmt){
    var k = getKey();
    if (!k) return;
    var res = await fetch("/api/analytics/export?range=" + encodeURIComponent(state.range) + "&format=" + fmt, {
      headers: { "x-analytics-key": k }
    });
    if (!res.ok) return;
    var blob = await res.blob();
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = "ytclean-analytics-" + state.range + "." + fmt;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function(){ URL.revokeObjectURL(url); }, 4000);
  }

  function resetTimer(){
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    if (state.auto) { state.timer = setInterval(loadSummary, 10000); }
    document.getElementById("autoBtn").textContent = "Auto: " + (state.auto ? "ON" : "OFF");
    document.getElementById("liveLabel").textContent = state.auto ? "Live 10s" : "Paused";
  }

  document.getElementById("loginBtn").onclick = function(){
    var v = document.getElementById("keyInput").value.trim();
    if (!v) return;
    setKey(v);
    loadSummary();
  };
  document.getElementById("keyInput").onkeydown = function(e){
    if (e.key === "Enter") document.getElementById("loginBtn").click();
  };
  document.getElementById("logoutBtn").onclick = function(){
    sessionStorage.removeItem(KEY_STORAGE);
    showAuth();
  };
  document.getElementById("refreshBtn").onclick = loadSummary;
  document.getElementById("autoBtn").onclick = function(){ state.auto = !state.auto; resetTimer(); };
  document.getElementById("csvBtn").onclick = function(){ downloadExport("csv"); };
  document.getElementById("jsonBtn").onclick = function(){ downloadExport("json"); };
  document.getElementById("rangePills").onclick = function(e){
    var btn = e.target.closest("[data-range]");
    if (!btn) return;
    state.range = btn.getAttribute("data-range");
    var all = document.querySelectorAll("#rangePills .pill");
    for (var i=0;i<all.length;i++) all[i].classList.toggle("active", all[i] === btn);
    loadSummary();
  };

  resetTimer();
  loadSummary();
})();
</script>
</body>
</html>`;
}

export async function handleAnalyticsRoutes(
  request: Request,
  url: URL,
  env: AnalyticsEnv,
  _ctx?: { waitUntil?(promise: Promise<unknown>): void }
): Promise<Response> {
  if (url.pathname === "/api/telemetry/event") {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204 });
    }
    if (request.method !== "POST") {
      return jsonResp({ error: "Method Not Allowed" }, 405);
    }
    return handleTelemetryIngest(request, env);
  }

  if (url.pathname === "/analytics" || url.pathname === "/analytics/") {
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("Method Not Allowed", { status: 405 });
    }
    return new Response(request.method === "HEAD" ? null : renderAnalyticsDashboardHtml(), {
      status: 200,
      headers: {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy":
          "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
      },
    });
  }

  if (url.pathname === "/api/analytics/summary" || url.pathname === "/api/analytics/export") {
    if (request.method !== "GET") {
      return jsonResp({ error: "Method Not Allowed" }, 405);
    }
    const authErr = verifyAnalyticsAdmin(request, url, env);
    if (authErr) return authErr;
    if (!env.ANALYTICS_DB) {
      return jsonResp({ error: "ANALYTICS_DB binding not configured." }, 503);
    }

    const { range, sinceIso } = parseRange(url.searchParams.get("range"));
    try {
      if (url.pathname === "/api/analytics/summary") {
        const summary = await querySummary(env.ANALYTICS_DB, range, sinceIso);
        return jsonResp(summary, 200);
      }
      const format = url.searchParams.get("format") === "csv" ? "csv" : "json";
      return await handleExport(env.ANALYTICS_DB, range, sinceIso, format);
    } catch (err) {
      return jsonResp(
        { error: err instanceof Error ? err.message.slice(0, 160) : "Analytics query failed." },
        500
      );
    }
  }

  return jsonResp({ error: "Not Found" }, 404);
}
