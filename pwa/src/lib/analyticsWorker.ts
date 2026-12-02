import dashboardHtml from "./analytics/dashboard.html";
import { handleExport, parseRange, querySummary } from "./analytics/queries.ts";
import { parseRetentionDays, pruneOldTelemetry } from "./analytics/retention.ts";
import {
  ALLOWED_TELEMETRY_EVENTS,
  buildStatementsForEvent,
  sanitizeTelemetryEvent,
  type AnalyticsEnv,
  type D1DatabaseLike,
  type D1PreparedStatementLike,
  type SanitizedTelemetryEvent,
  type TelemetryEventType,
} from "./analytics/sanitize.ts";

export {
  ALLOWED_TELEMETRY_EVENTS,
  parseRetentionDays,
  pruneOldTelemetry,
  sanitizeTelemetryEvent,
  type AnalyticsEnv,
  type D1DatabaseLike,
  type D1PreparedStatementLike,
  type SanitizedTelemetryEvent,
  type TelemetryEventType,
};

const MAX_TELEMETRY_BODY_BYTES = 16384;
const MAX_BATCH_EVENTS = 10;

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

export function renderAnalyticsDashboardHtml(): string {
  return dashboardHtml;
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
