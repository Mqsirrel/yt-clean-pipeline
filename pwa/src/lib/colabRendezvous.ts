import type { D1DatabaseLike } from "./analytics/sanitize.ts";

/**
 * Worker-side rendezvous so a freshly started Colab runtime can publish its new Cloudflare
 * tunnel URL and the PWA can find it again with a one-time pairing code (no QR/link paste).
 *
 * The Worker only ever sees `pairId` (sha256 of the code) and `regKey`; the session token is
 * derived from the pairing code on both ends and never reaches the Worker. A tunnel URL
 * without that token is useless to anyone else.
 */
export const COLAB_RENDEZVOUS_TTL_MS = 13 * 60 * 60 * 1000;
const HEX64 = /^[0-9a-f]{64}$/;

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

async function sha256Hex(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

function normalizeTunnelUrl(raw: unknown): string | null {
  if (typeof raw !== "string" || raw.length > 200) return null;
  try {
    const u = new URL(raw);
    if (u.protocol !== "https:" || !/\.trycloudflare\.com$/i.test(u.hostname)) {
      return null;
    }
    return `${u.protocol}//${u.host}`;
  } catch {
    return null;
  }
}

async function ensureTable(db: D1DatabaseLike): Promise<void> {
  await db
    .prepare(
      "CREATE TABLE IF NOT EXISTS colab_rendezvous (pair_id TEXT PRIMARY KEY, reg_hash TEXT NOT NULL, tunnel_url TEXT NOT NULL, updated_at INTEGER NOT NULL)"
    )
    .run();
}

export async function handleColabRendezvous(
  request: Request,
  url: URL,
  env: { ANALYTICS_DB?: D1DatabaseLike },
  nowMs: number = Date.now()
): Promise<Response> {
  const db = env.ANALYTICS_DB;
  if (!db) return json({ error: "Rendezvous storage is not configured." }, 503);
  await ensureTable(db);

  if (url.pathname === "/api/colab/lookup" && request.method === "GET") {
    const pairId = (url.searchParams.get("pairId") || "").toLowerCase();
    if (!HEX64.test(pairId)) return json({ error: "Invalid pairId." }, 400);
    const row = await db
      .prepare("SELECT tunnel_url, updated_at FROM colab_rendezvous WHERE pair_id = ?")
      .bind(pairId)
      .first<{ tunnel_url: string; updated_at: number }>();
    if (!row || nowMs - Number(row.updated_at) > COLAB_RENDEZVOUS_TTL_MS) {
      return json({ found: false });
    }
    return json({ found: true, tunnelUrl: row.tunnel_url, updatedAt: Number(row.updated_at) });
  }

  if (url.pathname === "/api/colab/register" && request.method === "POST") {
    let body: { pairId?: string; regKey?: string; tunnelUrl?: string } | null = null;
    try {
      const raw = await request.text();
      if (raw.length > 2048) return json({ error: "Payload too large." }, 413);
      body = JSON.parse(raw);
    } catch {
      return json({ error: "Invalid JSON." }, 400);
    }
    const pairId = String(body?.pairId || "").toLowerCase();
    const regKey = String(body?.regKey || "").toLowerCase();
    const normalizedTunnel = normalizeTunnelUrl(body?.tunnelUrl);
    if (!HEX64.test(pairId) || !HEX64.test(regKey) || !normalizedTunnel) {
      return json({ error: "Invalid registration." }, 400);
    }
    const regHash = await sha256Hex(regKey);
    const existing = await db
      .prepare("SELECT reg_hash FROM colab_rendezvous WHERE pair_id = ?")
      .bind(pairId)
      .first<{ reg_hash: string }>();
    if (existing && existing.reg_hash !== regHash) {
      return json({ error: "Registration key mismatch." }, 403);
    }
    await db
      .prepare(
        "INSERT INTO colab_rendezvous (pair_id, reg_hash, tunnel_url, updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(pair_id) DO UPDATE SET tunnel_url = excluded.tunnel_url, updated_at = excluded.updated_at"
      )
      .bind(pairId, regHash, normalizedTunnel, nowMs)
      .run();
    await db
      .prepare("DELETE FROM colab_rendezvous WHERE updated_at < ?")
      .bind(nowMs - COLAB_RENDEZVOUS_TTL_MS)
      .run();
    return json({ ok: true });
  }

  return json({ error: "Not Found" }, 404);
}
