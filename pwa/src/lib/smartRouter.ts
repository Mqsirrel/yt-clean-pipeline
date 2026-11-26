import type { HFPreset } from "./hfSpace.ts";
import type { CacheCheckResult, OfflineModelId } from "../workers/separator.worker.ts";

export type ProcessingPreference = "auto" | "device" | "cloud";
export type QualityPreference = "balanced" | "high";
export type SfxLevel = "subtle" | "natural" | "louder";
export type ThemePreference = "light" | "dark" | "system";
export type AudioPreset = "speech_sfx" | "speech_only";

export const SFX_GAIN_MAP: Record<SfxLevel, number> = {
  subtle: 0.6,
  natural: 1.0,
  louder: 1.25,
};

export const LONG_CLIP_THRESHOLD_SEC = 90;

export interface RoutingPlan {
  target: "device" | "cloud";
  offlineModel: OfflineModelId;
  fallbackOfflineModel: OfflineModelId;
  hfPreset: HFPreset;
  estimatedSec: number;
  humanEngineLabel: "On-device" | "Cloud boost";
  summaryNote: string;
  needsFirstTimeDownload: boolean;
  blockedOffline: boolean;
}

export interface RoutingInput {
  mode: ProcessingPreference;
  quality: QualityPreference;
  preset: AudioPreset;
  durationSec: number;
  isOnline: boolean;
  hasCloudSpace: boolean;
  cacheStatus: CacheCheckResult;
}

/**
 * Pick the best local neural separation model for this phone's capabilities and cache state.
 */
export function pickRecommendedOfflineModel(
  cacheStatus: CacheCheckResult,
  quality: QualityPreference = "balanced",
  isOnline = true
): OfflineModelId {
  if (!isOnline) {
    if (cacheStatus.tiger && !cacheStatus.mrx) return "tiger";
    if (cacheStatus.mrx && !cacheStatus.tiger) return "mrx";
  }

  if (quality === "high" || cacheStatus.webgpu) {
    return "tiger";
  }
  return "mrx";
}

/**
 * Automatically route a clip between on-device separation and optional Cloud boost
 * without forcing normal users to understand models or GPU backends.
 */
export function resolveProcessingPlan(input: RoutingInput): RoutingPlan {
  const { mode, quality, preset, durationSec, isOnline, hasCloudSpace, cacheStatus } = input;
  const fallbackOfflineModel = pickRecommendedOfflineModel(cacheStatus, quality, isOnline);
  const hfPreset: HFPreset =
    preset === "speech_only"
      ? "speech_only"
      : quality === "high"
        ? "speech_sfx"
        : "speech_sfx_turbo";

  let target: "device" | "cloud";
  if (mode === "device") {
    target = "device";
  } else if (mode === "cloud") {
    target = "cloud";
  } else {
    if (!isOnline || !hasCloudSpace) {
      target = "device";
    } else if (durationSec > LONG_CLIP_THRESHOLD_SEC || quality === "high") {
      target = "cloud";
    } else {
      target = "device";
    }
  }

  const needsFirstTimeDownload = target === "device" && !cacheStatus[fallbackOfflineModel];
  const blockedOffline =
    !isOnline && target === "device" && !cacheStatus.mrx && !cacheStatus.tiger;

  let estimatedSec: number;
  if (target === "cloud") {
    estimatedSec = Math.max(8, Math.round(durationSec * 0.08 + 8));
  } else if (fallbackOfflineModel === "tiger" && cacheStatus.webgpu) {
    estimatedSec = Math.max(4, Math.round(durationSec * 0.18 + 3));
  } else if (fallbackOfflineModel === "mrx") {
    estimatedSec = Math.max(5, Math.round(durationSec * 0.35 + 3));
  } else {
    estimatedSec = Math.max(8, Math.round(durationSec * 0.8 + 4));
  }

  const humanEngineLabel: "On-device" | "Cloud boost" =
    target === "cloud" ? "Cloud boost" : "On-device";

  let summaryNote: string;
  if (blockedOffline) {
    summaryNote = "Offline engine not saved yet";
  } else if (target === "cloud") {
    if (mode === "auto" && durationSec > LONG_CLIP_THRESHOLD_SEC) {
      summaryNote = "Long video — using Cloud boost";
    } else if (mode === "auto" && quality === "high") {
      summaryNote = "Best quality — using Cloud boost";
    } else {
      summaryNote = "Using Cloud boost for faster processing";
    }
  } else if (needsFirstTimeDownload) {
    summaryNote = "Runs privately on your phone (caches once for offline)";
  } else {
    summaryNote = "Runs privately on your phone";
  }

  return {
    target,
    offlineModel: fallbackOfflineModel,
    fallbackOfflineModel,
    hfPreset,
    estimatedSec,
    humanEngineLabel,
    summaryNote,
    needsFirstTimeDownload,
    blockedOffline,
  };
}

/**
 * Translate internal worker/mediabunny progress messages into 3 calm steps + plain English.
 */
export function humanizeStageDetail(
  rawDetail: string,
  pct: number
): { step: 1 | 2 | 3; label: string } {
  const lower = (rawDetail || "").toLowerCase();

  if (
    pct >= 88 ||
    lower.includes("swap") ||
    lower.includes("remux") ||
    lower.includes("encoding clean") ||
    lower.includes("finaliz") ||
    lower.includes("downloading cleaned") ||
    lower.includes("done!")
  ) {
    return { step: 3, label: "Saving clean audio back to video…" };
  }

  if (
    pct < 22 ||
    lower.includes("inspect") ||
    lower.includes("extract") ||
    lower.includes("decod") ||
    lower.includes("reading")
  ) {
    return { step: 1, label: "Reading your video…" };
  }

  if (lower.includes("download") || lower.includes("caching") || lower.includes("cached after")) {
    return { step: 2, label: "Preparing offline engine (one-time setup)…" };
  }

  if (lower.includes("upload") || lower.includes("waking") || lower.includes("sending audio")) {
    return { step: 2, label: "Sending audio to Cloud boost…" };
  }

  return { step: 2, label: "Removing background music…" };
}

/**
 * Normalize legacy or internal engine badges for calm library display.
 */
export function formatEngineDisplay(rawEngine: string): string {
  const lower = (rawEngine || "").toLowerCase();
  if (lower.includes("zerogpu") || lower.includes("cloud") || lower.includes("hf")) {
    return "Cloud boost";
  }
  return "On-device";
}

/**
 * Normalize legacy preset strings to everyday language.
 */
export function formatPresetDisplay(rawPreset: string): string {
  const lower = (rawPreset || "").toLowerCase();
  if (lower.includes("only") && !lower.includes("sfx")) {
    return "Voice Only";
  }
  return "Voice + Sound Effects";
}

/**
 * Format an ISO timestamp as a concise relative date for saved videos.
 */
export function formatRelativeTime(isoDate: string, nowMs: number = Date.now()): string {
  const ts = Date.parse(isoDate);
  if (Number.isNaN(ts)) return "";
  const diffSec = Math.max(0, Math.floor((nowMs - ts) / 1000));
  if (diffSec < 60) return "Just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) return `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / 24);
  if (diffDays === 1) return "Yesterday";
  return new Date(ts).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/**
 * Convert technical exceptions into clear, actionable messages.
 */
export function humanizeErrorMessage(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err || "Something went wrong.");
  const lower = raw.toLowerCase();

  if (lower.includes("no audio track") || lower.includes("no primary audio")) {
    return "This file doesn't seem to have an audio track.";
  }
  if (lower.includes("quota")) {
    return "Free Cloud boost is busy right now. You can run this directly on your phone instead.";
  }
  if (lower.includes("hf ") || lower.includes("space") || lower.includes("sse stream")) {
    return "Couldn't reach Cloud boost right now. Make sure your Space URL is running or switch to on-device processing.";
  }
  if (lower.includes("webcodecs") || lower.includes("aac/opus")) {
    return "Your browser couldn't encode the clean audio back into video. Try updating iOS Safari or picking a standard MP4/MOV.";
  }
  if (lower.includes("failed to fetch") || lower.includes("networkerror")) {
    return "No internet connection was available for that step. If you're offline, make sure Offline Mode is prepared in Settings.";
  }
  return raw;
}
