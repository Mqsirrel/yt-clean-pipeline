import type { Language } from "./i18n.ts";

export type HFPresetQuota = "speech_sfx" | "speech_sfx_turbo" | "speech_only";

export const LS_HF_QUOTA_LEDGER = "ytclean_hf_quota_ledger_v1";
const LEDGER_WINDOW_MS = 24 * 60 * 60 * 1000;
const DEFAULT_FREE_QUOTA_SEC = 300;
const PRO_QUOTA_SEC = 2400;

export interface PoolQuotaSummary {
  remainingSec: number;
  totalBaseSec: number;
  accountsCount: number;
  activeAccounts: number;
  resetsAt: string | null;
  source: "live" | "estimated";
  updatedAt: number;
}

export interface QuotaCapacityEstimate {
  remainingGpuSec: number;
  totalVideoMin: number;
  estVideos5Min: number;
  estVideos10Min: number;
  estCurrentClipRuns: number | null;
  currentClipCostSec: number | null;
}

interface LedgerEntry {
  usedSec: number;
  windowStartMs: number;
  exhaustedUntilMs?: number;
  baseSec?: number;
}

export function parseHfTokens(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of (raw || "").split(/[\s,;]+/)) {
    const t = part.trim();
    if (t && !seen.has(t)) {
      seen.add(t);
      out.push(t);
    }
  }
  return out;
}

export function normalizeSingleSpaceUrl(raw: string): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";

  const hfSpacesMatch = trimmed.match(
    /^https?:\/\/huggingface\.co\/spaces\/([^/]+)\/([^/?#]+)/i
  );
  if (hfSpacesMatch) {
    const owner = hfSpacesMatch[1].toLowerCase().replace(/[^a-z0-9-]/g, "-");
    const space = hfSpacesMatch[2].toLowerCase().replace(/[^a-z0-9-]/g, "-");
    return `https://${owner}-${space}.hf.space`;
  }

  if (!trimmed.includes("://") && trimmed.includes("/")) {
    const parts = trimmed.split("/").filter(Boolean);
    if (parts.length === 2) {
      const owner = parts[0].toLowerCase().replace(/[^a-z0-9-]/g, "-");
      const space = parts[1].toLowerCase().replace(/[^a-z0-9-]/g, "-");
      return `https://${owner}-${space}.hf.space`;
    }
  }

  const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
  return withProto.replace(/\/+$/, "");
}

export function parseSpaceUrls(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of (raw || "").split(/[\s,;]+/)) {
    const norm = normalizeSingleSpaceUrl(part);
    if (norm && !seen.has(norm)) {
      seen.add(norm);
      out.push(norm);
    }
  }
  return out;
}

/**
 * Mirrors hf-space/app.py estimate_gpu_duration() so the PWA predicts exact
 * ZeroGPU reservation costs and available video capacity.
 */
export function estimateCloudQuotaSec(
  durationSec: number,
  preset: HFPresetQuota,
  restoreVoice = false,
  warm = true
): number {
  const dur = Math.max(1, Number.isFinite(durationSec) ? durationSec : 60);
  const warmPad = warm ? 6 : 12;
  let rate: number;
  let floorSec: number;
  if (preset === "speech_sfx_turbo") {
    rate = 0.04;
    floorSec = 10;
  } else if (preset === "speech_only") {
    rate = 0.08;
    floorSec = 15;
  } else {
    rate = 0.065;
    floorSec = 14;
  }
  const restorePad = restoreVoice ? 20 : 0;
  const est = Math.round(dur * rate + warmPad + restorePad);
  return Math.max(floorSec, Math.min(180, est));
}

export function computeQuotaCapacity(
  remainingGpuSec: number,
  preset: HFPresetQuota,
  currentClipDurationSec?: number | null,
  restoreVoice = false
): QuotaCapacityEstimate {
  const rem = Math.max(0, Math.round(remainingGpuSec));
  const rate =
    preset === "speech_sfx_turbo" ? 0.04 : preset === "speech_only" ? 0.08 : 0.065;
  const minFloor =
    (preset === "speech_sfx_turbo" ? 10 : preset === "speech_only" ? 15 : 14) +
    (restoreVoice ? 20 : 0);
  const fixedPad = 6 + (restoreVoice ? 20 : 0);

  const cost5 = estimateCloudQuotaSec(300, preset, restoreVoice, true);
  const cost10 = estimateCloudQuotaSec(600, preset, restoreVoice, true);
  const estVideos5Min = rem >= cost5 ? Math.floor(rem / cost5) : 0;
  const estVideos10Min = rem >= cost10 ? Math.floor(rem / cost10) : 0;

  let totalVideoMin = 0;
  if (rem >= minFloor) {
    if (rem >= cost10) {
      totalVideoMin = Math.max(1, Math.floor((rem / cost10) * 10));
    } else {
      const approxSec = Math.max(60, (rem - fixedPad) / rate);
      totalVideoMin = Math.max(1, Math.floor(approxSec / 60));
    }
  }

  let estCurrentClipRuns: number | null = null;
  let currentClipCostSec: number | null = null;
  if (
    typeof currentClipDurationSec === "number" &&
    Number.isFinite(currentClipDurationSec) &&
    currentClipDurationSec > 0
  ) {
    currentClipCostSec = estimateCloudQuotaSec(
      currentClipDurationSec,
      preset,
      restoreVoice,
      true
    );
    estCurrentClipRuns = rem >= currentClipCostSec ? Math.floor(rem / currentClipCostSec) : 0;
  }

  return {
    remainingGpuSec: rem,
    totalVideoMin,
    estVideos5Min,
    estVideos10Min,
    estCurrentClipRuns,
    currentClipCostSec,
  };
}

function hashTokenKey(token: string): string {
  // Non-reversible 32-bit FNV-1a key so raw HF tokens are never persisted in the quota ledger.
  let h = 0x811c9dc5;
  for (let i = 0; i < token.length; i++) {
    h ^= token.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return `t_${(h >>> 0).toString(36)}`;
}

function readLedger(): Record<string, LedgerEntry> {
  try {
    if (typeof localStorage === "undefined") return {};
    const raw = localStorage.getItem(LS_HF_QUOTA_LEDGER);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, LedgerEntry>) : {};
  } catch {
    return {};
  }
}

function writeLedger(ledger: Record<string, LedgerEntry>): void {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(LS_HF_QUOTA_LEDGER, JSON.stringify(ledger));
  } catch {
    // Ignore storage quota errors
  }
}

export function recordLocalQuotaUsage(
  token: string,
  reservedSec: number,
  nowMs = Date.now()
): void {
  const clean = token.trim();
  if (!clean || !(reservedSec > 0)) return;
  const key = hashTokenKey(clean);
  const ledger = readLedger();
  const prev = ledger[key];
  const expired = !prev || nowMs - prev.windowStartMs > LEDGER_WINDOW_MS;
  ledger[key] = {
    usedSec: (expired ? 0 : prev.usedSec) + Math.round(reservedSec),
    windowStartMs: expired ? nowMs : prev.windowStartMs,
    baseSec: prev?.baseSec,
  };
  writeLedger(ledger);
}

export function markTokenQuotaExhausted(
  token: string,
  nowMs = Date.now()
): void {
  const clean = token.trim();
  if (!clean) return;
  const key = hashTokenKey(clean);
  const ledger = readLedger();
  const prev = ledger[key];
  ledger[key] = {
    usedSec: prev?.baseSec ?? DEFAULT_FREE_QUOTA_SEC,
    windowStartMs: prev?.windowStartMs ?? nowMs,
    exhaustedUntilMs: nowMs + LEDGER_WINDOW_MS,
    baseSec: prev?.baseSec,
  };
  writeLedger(ledger);
}

interface SingleQuotaProbe {
  current: number;
  base: number;
  resetsAt: string | null;
  live: boolean;
}

async function probeSingleTokenQuota(
  token: string,
  nowMs: number
): Promise<SingleQuotaProbe> {
  const key = hashTokenKey(token);
  const headers = { Authorization: `Bearer ${token}` };

  try {
    const qRes = await fetch("https://huggingface.co/api/spaces/zero-gpu/quota", {
      method: "GET",
      mode: "cors",
      headers,
    });
    if (qRes.ok) {
      const data = (await qRes.json()) as {
        current?: unknown;
        base?: unknown;
        resetsAt?: unknown;
      };
      if (typeof data?.current === "number" && Number.isFinite(data.current)) {
        const current = Math.max(0, Math.round(data.current));
        const base =
          typeof data.base === "number" && Number.isFinite(data.base) && data.base > 0
            ? Math.round(data.base)
            : Math.max(current, DEFAULT_FREE_QUOTA_SEC);
        const resetsAt = typeof data.resetsAt === "string" ? data.resetsAt : null;
        return { current, base, resetsAt, live: true };
      }
    }
  } catch {
    // Fall through to whoami-v2 + local ledger fallback
  }

  let base = DEFAULT_FREE_QUOTA_SEC;
  try {
    const wRes = await fetch("https://huggingface.co/api/whoami-v2", {
      method: "GET",
      mode: "cors",
      headers,
    });
    if (wRes.ok) {
      const who = (await wRes.json()) as { isPro?: boolean };
      if (who?.isPro) {
        base = PRO_QUOTA_SEC;
      }
    }
  } catch {
    // Offline or blocked; stick with conservative free tier baseline + ledger
  }

  const ledger = readLedger();
  const entry = ledger[key];
  if (entry && nowMs - entry.windowStartMs <= LEDGER_WINDOW_MS) {
    entry.baseSec = base;
    ledger[key] = entry;
    writeLedger(ledger);
    if (entry.exhaustedUntilMs && nowMs < entry.exhaustedUntilMs) {
      return {
        current: 0,
        base,
        resetsAt: new Date(entry.windowStartMs + LEDGER_WINDOW_MS).toISOString(),
        live: false,
      };
    }
    return {
      current: Math.max(0, base - Math.max(0, entry.usedSec)),
      base,
      resetsAt: new Date(entry.windowStartMs + LEDGER_WINDOW_MS).toISOString(),
      live: false,
    };
  }

  return { current: base, base, resetsAt: null, live: false };
}

export async function fetchPoolQuota(
  rawTokens: string,
  nowMs = Date.now()
): Promise<PoolQuotaSummary | null> {
  const tokens = parseHfTokens(rawTokens).slice(0, 6);
  if (tokens.length === 0) return null;

  const probes = await Promise.all(tokens.map((tok) => probeSingleTokenQuota(tok, nowMs)));
  let remainingSec = 0;
  let totalBaseSec = 0;
  let activeAccounts = 0;
  let earliestResetMs = Number.POSITIVE_INFINITY;
  let resetsAt: string | null = null;
  let allLive = true;

  for (const p of probes) {
    remainingSec += p.current;
    totalBaseSec += p.base;
    if (p.current > 0) activeAccounts += 1;
    if (!p.live) allLive = false;
    if (p.resetsAt) {
      const parsed = Date.parse(p.resetsAt);
      if (!Number.isNaN(parsed) && parsed < earliestResetMs) {
        earliestResetMs = parsed;
        resetsAt = p.resetsAt;
      }
    }
  }

  return {
    remainingSec,
    totalBaseSec,
    accountsCount: tokens.length,
    activeAccounts,
    resetsAt,
    source: allLive ? "live" : "estimated",
    updatedAt: nowMs,
  };
}

export function formatGpuSecondsShort(sec: number, lang: Language = "en"): string {
  const s = Math.max(0, Math.round(sec));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  if (lang === "ar") {
    if (mins === 0) return `${rem} ث`;
    if (rem === 0) return `${mins} د`;
    return `${mins} د ${rem} ث`;
  }
  if (mins === 0) return `${rem}s`;
  if (rem === 0) return `${mins}m`;
  return `${mins}m ${rem}s`;
}

export function formatResetCountdown(
  resetsAt: string | null,
  lang: Language = "en",
  nowMs = Date.now()
): string | null {
  if (!resetsAt) return null;
  const ts = Date.parse(resetsAt);
  if (Number.isNaN(ts)) return null;
  const diffMin = Math.max(1, Math.round((ts - nowMs) / 60000));
  if (diffMin < 60) {
    return lang === "ar" ? `خلال ${diffMin} د` : `in ${diffMin}m`;
  }
  const diffHrs = Math.round(diffMin / 60);
  return lang === "ar" ? `خلال ${diffHrs} س` : `in ${diffHrs}h`;
}
