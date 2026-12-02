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

export interface TunnelJobSnapshot {
  jobId: string;
  status: "queued" | "running" | "done" | "error";
  pct: number;
  detail: string;
  queuePosition: number;
  elapsedSec: number;
  modelUsed: string;
  gpuName: string;
  error?: string | null;
}

const POLL_INTERVAL_MS = 1500;
const JOB_MAX_WAIT_MS = 15 * 60 * 1000;

function mapSnapProgress(snap: TunnelJobSnapshot): { mappedPct: number; detail: string } {
  const mappedPct = Math.min(89, Math.max(30, Math.round(30 + (snap.pct / 100) * 58)));
  const detail =
    snap.status === "queued" && snap.queuePosition > 0
      ? `Queued (#${snap.queuePosition + 1} on Colab GPU)...`
      : snap.detail || "Separating music on Colab GPU...";
  return { mappedPct, detail };
}

function waitWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function readChunkWithTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  timeoutMs: number
): Promise<ReadableStreamReadResult<Uint8Array> | "timeout"> {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        resolve("timeout");
      }
    }, timeoutMs);
    reader.read().then(
      (chunk) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          resolve(chunk);
        }
      },
      (err) => {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          reject(err);
        }
      }
    );
  });
}

function cancelColabJobBestEffort(
  base: string,
  jobId: string,
  authHeaders: Record<string, string>
): void {
  try {
    void fetch(`${base}/jobs/${jobId}`, {
      method: "DELETE",
      headers: authHeaders,
    }).catch(() => {});
  } catch {
    // Best-effort cancellation on abort
  }
}

export async function pollColabJobToCompletion(params: {
  tunnelUrl: string;
  authHeaders: Record<string, string>;
  jobId: string;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<TunnelJobSnapshot> {
  const { tunnelUrl, authHeaders, jobId, onProgress, signal } = params;
  const startedAt = Date.now();
  try {
    while (Date.now() - startedAt < JOB_MAX_WAIT_MS) {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      const res = await retryTunnelRequest(
        () => fetch(`${tunnelUrl}/jobs/${jobId}`, { method: "GET", headers: authHeaders, signal }),
        { attempts: 4, baseDelayMs: 1200, signal }
      );
      if (res.status === 404 || res.status === 401 || res.status === 530) {
        throw new Error(`Colab job expired or tunnel unavailable (${res.status}).`);
      }
      if (!res.ok) throw new Error(`Colab job status error (${res.status}).`);
      const snap = (await res.json()) as TunnelJobSnapshot;
      const { mappedPct, detail } = mapSnapProgress(snap);
      onProgress?.(mappedPct, detail);
      if (snap.status === "done") return snap;
      if (snap.status === "error") throw new Error(snap.error || "Colab GPU separation failed.");
      await waitWithAbort(POLL_INTERVAL_MS, signal);
    }
    throw new Error("Colab GPU job timed out.");
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      cancelColabJobBestEffort(tunnelUrl, jobId, authHeaders);
    }
    throw err;
  }
}

/**
 * Watch a Colab tunnel job via SSE first, but cancel and switch to JSON polling if the stream
 * stalls/buffers (e.g., iOS Safari WebKit holding small HTTP/2 SSE chunks).
 */
export async function awaitTunnelJobProgress(params: {
  base: string;
  jobId: string;
  authHeaders: Record<string, string>;
  isTerminalError: (err: unknown) => boolean;
  sseIdleTimeoutMs?: number;
  onProgress?: (pct: number, detail: string) => void;
  signal?: AbortSignal;
}): Promise<TunnelJobSnapshot> {
  const { base, jobId, authHeaders, isTerminalError, onProgress, signal } = params;
  const sseIdleTimeoutMs = params.sseIdleTimeoutMs ?? 6000;
  let serverFailed = false;
  try {
    const sseRes = await fetch(`${base}/jobs/${jobId}/events`, {
      method: "GET",
      headers: authHeaders,
      signal,
    });
    if (sseRes.status === 404 || sseRes.status === 401 || sseRes.status === 530) {
      throw new Error(`Colab job expired (${sseRes.status}).`);
    }
    if (sseRes.ok && sseRes.body) {
      const reader = sseRes.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      let finalSnap: TunnelJobSnapshot | null = null;
      try {
        while (true) {
          const next = await readChunkWithTimeout(reader, sseIdleTimeoutMs);
          if (next === "timeout") {
            await reader.cancel().catch(() => {});
            break;
          }
          if (next.done) break;
          buf += decoder.decode(next.value, { stream: true }).replace(/\r\n/g, "\n");
          const blocks = buf.split("\n\n");
          buf = blocks.pop() ?? "";
          for (const block of blocks) {
            if (!block.trim() || block.trim().startsWith(":")) continue;
            const dataLine = block
              .split("\n")
              .find((ln) => ln.trim().startsWith("data:"))
              ?.trim()
              .slice(5)
              .trim();
            if (!dataLine) continue;
            try {
              const snap = JSON.parse(dataLine) as TunnelJobSnapshot;
              const { mappedPct, detail } = mapSnapProgress(snap);
              onProgress?.(mappedPct, detail);
              if (snap.status === "done") {
                finalSnap = snap;
                break;
              }
              if (snap.status === "error") {
                serverFailed = true;
                throw new Error(snap.error || "Colab GPU separation failed.");
              }
            } catch (err) {
              if (err instanceof Error && !err.message.includes("JSON")) throw err;
            }
          }
          if (finalSnap) return finalSnap;
        }
      } finally {
        reader.releaseLock();
      }
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      cancelColabJobBestEffort(base, jobId, authHeaders);
      throw err;
    }
    if (serverFailed || isTerminalError(err)) throw err;
  }
  return pollColabJobToCompletion({ tunnelUrl: base, authHeaders, jobId, onProgress, signal });
}
