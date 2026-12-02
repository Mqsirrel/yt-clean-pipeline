import type { D1DatabaseLike } from "./sanitize.ts";

export type AnalyticsRange = "24h" | "7d" | "30d" | "all";

/**
 * Parse a query range parameter into a normalized key and ISO-8601 lower bound.
 */
export function parseRange(raw: string | null): { range: AnalyticsRange; sinceIso: string } {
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

/**
 * Execute all summary dashboard queries against D1 in parallel.
 */
export async function querySummary(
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

const EXPORT_COLUMNS = [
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
] as const;

/**
 * Export up to 1,000 recent telemetry events in CSV or JSON format.
 */
export async function handleExport(
  db: D1DatabaseLike,
  range: AnalyticsRange,
  sinceIso: string,
  format: string
): Promise<Response> {
  const res = await db
    .prepare(
      `SELECT ${EXPORT_COLUMNS.join(", ")}
      FROM telemetry_events
      WHERE ts >= ?
      ORDER BY ts DESC
      LIMIT 1000`
    )
    .bind(sinceIso)
    .all<Record<string, unknown>>();

  const rows = res.results ?? [];

  if (format === "csv") {
    const lines = [EXPORT_COLUMNS.join(",")];
    for (const row of rows) {
      lines.push(EXPORT_COLUMNS.map((c) => csvEscape(row[c])).join(","));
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
