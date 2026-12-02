import type { ColabControllerStatus } from "./colabClient.ts";

export const DEFAULT_COLAB_NOTEBOOK_URL =
  "https://colab.research.google.com/github/Mqsirrel/yt-clean-pipeline/blob/main/colab-controller/YT_Clean_Colab_GPU.ipynb";

export const COLAB_NOTEBOOK_URL: string =
  (typeof import.meta !== "undefined" &&
    (import.meta as { env?: Record<string, string | undefined> }).env?.VITE_COLAB_NOTEBOOK_URL) ||
  DEFAULT_COLAB_NOTEBOOK_URL;

export const LS_COLAB_DIRECT_URL = "ytclean_colab_direct_url";
export const LS_COLAB_DIRECT_TOKEN = "ytclean_colab_direct_token";

export interface ParsedColabConnect {
  tunnelUrl: string;
  token: string;
}

export interface ExtractedColabDeepLink extends ParsedColabConnect {
  cleanedUrl: string;
}

/**
 * Validate and normalize a Colab tunnel origin URL (HTTPS in prod, localhost HTTP allowed for dev).
 */
export function isAllowedTunnelUrl(raw: string): string | null {
  const trimmed = (raw || "").trim();
  if (!trimmed) return null;
  const candidate =
    trimmed.startsWith("http://") || trimmed.startsWith("https://")
      ? trimmed
      : trimmed.includes(".")
        ? `https://${trimmed}`
        : "";
  if (!candidate) return null;
  try {
    const parsed = new URL(candidate);
    const isLocalhost =
      parsed.hostname === "localhost" ||
      parsed.hostname === "127.0.0.1" ||
      parsed.hostname === "[::1]";
    if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && isLocalhost)) {
      return null;
    }
    return `${parsed.protocol}//${parsed.host}`;
  } catch {
    return null;
  }
}

function readTokenFromHash(hash: string): string {
  const cleanHash = (hash || "").replace(/^#/, "");
  if (!cleanHash) return "";
  if (cleanHash.includes("=")) {
    const params = new URLSearchParams(cleanHash);
    return (params.get("token") || "").trim();
  }
  return "";
}

/**
 * Parse any user-pasted Colab connection string:
 * - Full PWA deep-link (`https://yt-clean.mqrin.workers.dev/?colab=https%3A%2F%2F...#token=...`)
 * - Tunnel URL with `#token=...` or `?token=...`
 * - Space/pipe separated `https://...trycloudflare.com TOKEN`
 * - Bare valid tunnel URL (`token: ""`)
 */
export function parseColabConnectInput(raw: string): ParsedColabConnect | null {
  const trimmed = (raw || "").trim();
  if (!trimmed) return null;

  // Space, newline, or pipe separated pair: "<url> <token>"
  const pairMatch = trimmed.match(/^(https?:\/\/[^\s|#?]+)\s*[|\s]\s*([A-Za-z0-9._-]{6,})$/);
  if (pairMatch) {
    const tunnelUrl = isAllowedTunnelUrl(pairMatch[1]);
    return tunnelUrl ? { tunnelUrl, token: pairMatch[2].trim() } : null;
  }

  const withScheme =
    trimmed.startsWith("http://") || trimmed.startsWith("https://")
      ? trimmed
      : `https://${trimmed}`;

  try {
    const parsed = new URL(withScheme);
    const colabParam = parsed.searchParams.get("colab");
    const hashToken = readTokenFromHash(parsed.hash);
    const queryToken = (parsed.searchParams.get("token") || "").trim();
    const token = hashToken || queryToken;

    if (colabParam) {
      const nestedUrl = isAllowedTunnelUrl(colabParam);
      if (!nestedUrl) return null;
      return { tunnelUrl: nestedUrl, token };
    }

    const tunnelUrl = isAllowedTunnelUrl(`${parsed.protocol}//${parsed.host}`);
    if (!tunnelUrl) return null;
    return { tunnelUrl, token };
  } catch {
    return null;
  }
}

/**
 * Extract `?colab=<tunnel>#token=<secret>` from the browser location and return a cleaned URL
 * so tokens never remain in address bar history or diagnostic snapshots.
 */
export function extractColabDeepLinkFromLocation(loc: {
  pathname: string;
  search: string;
  hash: string;
}): ExtractedColabDeepLink | null {
  const params = new URLSearchParams(loc.search || "");
  const rawColab = params.get("colab");
  if (!rawColab) return null;

  const tunnelUrl = isAllowedTunnelUrl(rawColab);
  const hashParams = new URLSearchParams((loc.hash || "").replace(/^#/, ""));
  const token = (hashParams.get("token") || params.get("token") || "").trim();

  params.delete("colab");
  params.delete("token");
  hashParams.delete("token");

  const nextSearch = params.toString();
  const nextHash = hashParams.toString();
  const cleanedUrl = `${loc.pathname || "/"}${nextSearch ? `?${nextSearch}` : ""}${nextHash ? `#${nextHash}` : ""}`;

  if (!tunnelUrl) return null;
  return { tunnelUrl, token, cleanedUrl };
}

export function inferColabGpuTier(gpuName?: string | null): string {
  const upper = (gpuName || "").toUpperCase();
  if (upper.includes("A100")) return "A100";
  if (upper.includes("L4")) return "L4";
  if (upper.includes("V100")) return "V100";
  if (upper.includes("T4")) return "T4";
  return gpuName?.trim() || "GPU";
}

/**
 * Verify a direct Google Colab tunnel + session token via authenticated `GET /auth`
 * (falling back to `GET /health` only if the tunnel runs an older server without `/auth`).
 */
export async function checkDirectColabHealth(
  tunnelUrl: string,
  token: string,
  signal?: AbortSignal
): Promise<ColabControllerStatus> {
  const base = isAllowedTunnelUrl(tunnelUrl);
  const cleanToken = (token || "").trim();
  if (!base || !cleanToken) {
    return {
      status: "sleeping",
      lastError: "Enter your Colab tunnel link and session token.",
    };
  }

  const headers: Record<string, string> = {
    Authorization: `Bearer ${cleanToken}`,
    "X-Session-Token": cleanToken,
  };

  try {
    let res = await fetch(`${base}/auth`, {
      method: "GET",
      headers,
      signal,
    });
    if (res.status === 404) {
      res = await fetch(`${base}/health`, { method: "GET", signal });
    }
    if (res.status === 401 || res.status === 403) {
      return {
        status: "error",
        lastError: "Invalid or expired Colab session token.",
      };
    }
    if (res.status === 503) {
      return {
        status: "error",
        lastError: "Colab server token is not configured.",
      };
    }
    if (!res.ok) {
      return {
        status: "error",
        lastError: `Colab GPU unreachable (HTTP ${res.status}).`,
      };
    }
    const data = (await res.json()) as {
      ok?: boolean;
      gpuName?: string;
      modelReady?: boolean;
      activeJobs?: number;
      queueDepth?: number;
    };
    const gpuName = data.gpuName || "Colab GPU";
    return {
      status: "ready",
      tunnelUrl: base,
      sessionToken: cleanToken,
      gpuName,
      gpuTier: inferColabGpuTier(gpuName),
      modelReady: Boolean(data.modelReady),
      activeJobs: Number(data.activeJobs ?? 0),
      queueDepth: Number(data.queueDepth ?? 0),
    };
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    return {
      status: "error",
      lastError: "Colab GPU disconnected — re-run the Colab cell to reconnect.",
    };
  }
}

const TRANSIENT_TUNNEL_STATUSES = new Set([502, 503, 504, 530]);

/**
 * Retry a direct Colab tunnel request through transient Cloudflare Quick Tunnel hiccups
 * (502/503/504/530 or network blips, e.g. iOS briefly suspending the tab) before giving up.
 * 401 is never retried: it means the session token is wrong or expired.
 */
export async function retryTunnelRequest(
  send: () => Promise<Response>,
  opts: { attempts?: number; baseDelayMs?: number; signal?: AbortSignal } = {}
): Promise<Response> {
  const attempts = Math.max(1, opts.attempts ?? 4);
  const baseDelayMs = opts.baseDelayMs ?? 1500;
  let lastErr: unknown = null;
  let lastRes: Response | null = null;
  for (let i = 0; i < attempts; i++) {
    if (opts.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    try {
      const res = await send();
      if (!TRANSIENT_TUNNEL_STATUSES.has(res.status)) return res;
      lastRes = res;
      lastErr = null;
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") throw err;
      lastErr = err;
      lastRes = null;
    }
    if (i < attempts - 1) {
      await new Promise((r) => setTimeout(r, baseDelayMs * (i + 1)));
    }
  }
  if (lastRes) return lastRes;
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

/** Specific, actionable message for a failed direct Colab submit (keeps status for diagnostics). */
export function describeDirectColabFailure(status: number | null, err?: unknown): string {
  if (status === 401) {
    return "Colab token is invalid or expired (HTTP 401) — re-run the Colab cell and scan the new QR code.";
  }
  const detail = status ? `HTTP ${status}` : err instanceof Error ? err.message : "network error";
  return `Colab GPU tunnel unreachable (${detail}) after retries — keep the Colab tab open; re-run the cell only if it keeps failing.`;
}
