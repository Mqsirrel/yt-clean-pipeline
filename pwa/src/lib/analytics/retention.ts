import type { D1DatabaseLike } from "./sanitize.ts";

export const DEFAULT_EVENT_RETENTION_DAYS = 90;
export const DEFAULT_USER_RETENTION_DAYS = 365;

/**
 * Parse retention day configuration safely, clamping to [7, 365].
 */
export function parseRetentionDays(
  raw: string | undefined,
  fallback = DEFAULT_EVENT_RETENTION_DAYS
): number {
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed <= 0) return fallback;
  return Math.min(365, Math.max(7, Math.round(parsed)));
}

export interface PruneTelemetryResult {
  eventCutoffIso: string;
  userCutoffIso: string;
  deletedEvents: number;
  deletedUsers: number;
}

/**
 * Delete D1 telemetry events older than `eventRetentionDays` and inactive user summaries
 * older than `userRetentionDays`. Intended for the daily Cloudflare Worker cron trigger.
 */
export async function pruneOldTelemetry(
  db: D1DatabaseLike,
  opts: {
    eventRetentionDays?: number;
    userRetentionDays?: number;
    nowMs?: number;
  } = {}
): Promise<PruneTelemetryResult> {
  const nowMs = opts.nowMs ?? Date.now();
  const eventDays = Math.min(
    365,
    Math.max(7, Math.round(opts.eventRetentionDays ?? DEFAULT_EVENT_RETENTION_DAYS))
  );
  const userDays = Math.min(
    730,
    Math.max(eventDays, Math.round(opts.userRetentionDays ?? DEFAULT_USER_RETENTION_DAYS))
  );

  const eventCutoffIso = new Date(nowMs - eventDays * 86400_000).toISOString();
  const userCutoffIso = new Date(nowMs - userDays * 86400_000).toISOString();

  const results = await db.batch([
    db.prepare("DELETE FROM telemetry_events WHERE ts < ?").bind(eventCutoffIso),
    db.prepare("DELETE FROM telemetry_users WHERE last_seen_at < ?").bind(userCutoffIso),
  ]);

  const deletedEvents = Number(results[0]?.meta?.changes ?? 0);
  const deletedUsers = Number(results[1]?.meta?.changes ?? 0);

  return {
    eventCutoffIso,
    userCutoffIso,
    deletedEvents,
    deletedUsers,
  };
}
