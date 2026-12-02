import { checkDirectColabHealth, isAllowedTunnelUrl } from "./colabConnect.ts";
import type { ColabControllerStatus } from "./colabClient.ts";

export const LS_COLAB_PAIR_CODE = "ytclean_colab_pair_code";
export const COLAB_KEEPALIVE_MS = 4 * 60 * 1000;

export interface ColabPairing {
  pairId: string;
  regKey: string;
  token: string;
}

const enc = new TextEncoder();
const hex = (buf: ArrayBuffer) =>
  Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

async function sha256Hex(text: string): Promise<string> {
  return hex(await crypto.subtle.digest("SHA-256", enc.encode(text)));
}

/** New random one-time pairing code (paste it once into the Colab notebook form). */
export function generatePairingCode(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(18));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function isValidPairingCode(code: string): boolean {
  return /^[A-Za-z0-9_-]{16,128}$/.test((code || "").trim());
}

/**
 * Derive the public pair id, registration key, and session token from the pairing code.
 * Must match the derivation in the Colab notebook (sha256 "id:"/"reg:" and HMAC-SHA256 "session").
 */
export async function deriveColabPairing(code: string): Promise<ColabPairing> {
  const clean = code.trim();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(clean),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const token = hex(await crypto.subtle.sign("HMAC", key, enc.encode("session")));
  return {
    pairId: await sha256Hex(`id:${clean}`),
    regKey: await sha256Hex(`reg:${clean}`),
    token,
  };
}

/** Ask the Worker for the newest tunnel URL registered by the paired Colab notebook. */
export async function lookupPairedTunnel(
  code: string,
  baseUrl = "",
  signal?: AbortSignal
): Promise<{ tunnelUrl: string; token: string } | null> {
  if (!isValidPairingCode(code)) return null;
  const { pairId, token } = await deriveColabPairing(code);
  const prefix = (baseUrl || "").replace(/\/+$/, "");
  try {
    const res = await fetch(`${prefix}/api/colab/lookup?pairId=${pairId}`, {
      cache: "no-store",
      signal,
    });
    if (!res.ok) return null;
    const data = (await res.json()) as { found?: boolean; tunnelUrl?: string };
    const tunnelUrl = data.found ? isAllowedTunnelUrl(data.tunnelUrl || "") : null;
    return tunnelUrl ? { tunnelUrl, token } : null;
  } catch {
    return null;
  }
}

/**
 * Find the paired Colab runtime and verify it is alive. Returns null when nothing is registered
 * or the registered tunnel is dead (Colab runtime stopped).
 */
export async function reconnectPairedColab(
  code: string,
  baseUrl = "",
  signal?: AbortSignal
): Promise<{ tunnelUrl: string; token: string; status: ColabControllerStatus } | null> {
  const found = await lookupPairedTunnel(code, baseUrl, signal);
  if (!found) return null;
  const status = await checkDirectColabHealth(found.tunnelUrl, found.token, signal);
  return status.status === "ready" ? { ...found, status } : null;
}
