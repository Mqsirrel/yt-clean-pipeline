import type { HFPreset } from "./hfSpace.ts";
import type { Language } from "./i18n.ts";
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
  humanEngineLabel: string;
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
  lang?: Language;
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
  const {
    mode,
    quality,
    preset,
    durationSec,
    isOnline,
    hasCloudSpace,
    cacheStatus,
    lang = "en",
  } = input;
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

  const isAr = lang === "ar";
  const humanEngineLabel =
    target === "cloud"
      ? isAr
        ? "التسريع السحابي"
        : "Cloud boost"
      : isAr
        ? "على الجهاز"
        : "On-device";

  let summaryNote: string;
  if (blockedOffline) {
    summaryNote = isAr
      ? "محرك التشغيل بدون إنترنت غير محفوظ بعد"
      : "Offline engine not saved yet";
  } else if (target === "cloud") {
    if (mode === "auto" && durationSec > LONG_CLIP_THRESHOLD_SEC) {
      summaryNote = isAr
        ? "فيديو طويل — سيتم استخدام التسريع السحابي"
        : "Long video — using Cloud boost";
    } else if (mode === "auto" && quality === "high") {
      summaryNote = isAr
        ? "أعلى جودة — سيتم استخدام التسريع السحابي"
        : "Best quality — using Cloud boost";
    } else {
      summaryNote = isAr
        ? "استخدام التسريع السحابي لسرعة أعلى"
        : "Using Cloud boost for faster processing";
    }
  } else if (needsFirstTimeDownload) {
    summaryNote = isAr
      ? "يعمل بخصوصية على هاتفك (يُحفظ مرة واحدة بدون نت)"
      : "Runs privately on your phone (caches once for offline)";
  } else {
    summaryNote = isAr ? "يعمل بخصوصية على هاتفك" : "Runs privately on your phone";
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
 * Translate internal worker/mediabunny progress messages into 3 calm steps + plain language.
 */
export function humanizeStageDetail(
  rawDetail: string,
  pct: number,
  lang: Language = "en"
): { step: 1 | 2 | 3; label: string } {
  const lower = (rawDetail || "").toLowerCase();
  const isAr = lang === "ar";

  if (
    pct >= 88 ||
    lower.includes("swap") ||
    lower.includes("remux") ||
    lower.includes("encoding clean") ||
    lower.includes("finaliz") ||
    lower.includes("downloading cleaned") ||
    lower.includes("done!")
  ) {
    return {
      step: 3,
      label: isAr ? "جارٍ حفظ الصوت النظيف داخل الفيديو…" : "Saving clean audio back to video…",
    };
  }

  if (
    pct < 22 ||
    lower.includes("inspect") ||
    lower.includes("extract") ||
    lower.includes("decod") ||
    lower.includes("reading")
  ) {
    return {
      step: 1,
      label: isAr ? "جارٍ قراءة الفيديو…" : "Reading your video…",
    };
  }

  if (lower.includes("download") || lower.includes("caching") || lower.includes("cached after")) {
    return {
      step: 2,
      label: isAr
        ? "تجهيز المحرك للعمل بدون نت (لأول مرة فقط)…"
        : "Preparing offline engine (one-time setup)…",
    };
  }

  if (lower.includes("upload") || lower.includes("waking") || lower.includes("sending audio")) {
    return {
      step: 2,
      label: isAr ? "إرسال الصوت إلى التسريع السحابي…" : "Sending audio to Cloud boost…",
    };
  }

  return {
    step: 2,
    label: isAr ? "جارٍ إزالة الموسيقى الخلفية…" : "Removing background music…",
  };
}

/**
 * Normalize legacy or internal engine badges for calm library display.
 */
export function formatEngineDisplay(rawEngine: string, lang: Language = "en"): string {
  const lower = (rawEngine || "").toLowerCase();
  const isAr = lang === "ar";
  if (lower.includes("zerogpu") || lower.includes("cloud") || lower.includes("hf") || lower.includes("سحاب")) {
    return isAr ? "التسريع السحابي" : "Cloud boost";
  }
  return isAr ? "على الجهاز" : "On-device";
}

/**
 * Normalize legacy preset strings to everyday language.
 */
export function formatPresetDisplay(rawPreset: string, lang: Language = "en"): string {
  const lower = (rawPreset || "").toLowerCase();
  const isAr = lang === "ar";
  if ((lower.includes("only") && !lower.includes("sfx")) || lower.includes("البشري فقط")) {
    return isAr ? "الصوت البشري فقط" : "Voice Only";
  }
  return isAr ? "الصوت + المؤثرات" : "Voice + Sound Effects";
}

/**
 * Format an ISO timestamp as a concise relative date for saved videos.
 */
export function formatRelativeTime(
  isoDate: string,
  nowMs: number = Date.now(),
  lang: Language = "en"
): string {
  const ts = Date.parse(isoDate);
  if (Number.isNaN(ts)) return "";
  const isAr = lang === "ar";
  const diffSec = Math.max(0, Math.floor((nowMs - ts) / 1000));
  if (diffSec < 60) return isAr ? "الآن" : "Just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return isAr ? `منذ ${diffMin} د` : `${diffMin}m ago`;
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) return isAr ? `منذ ${diffHours} س` : `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / 24);
  if (diffDays === 1) return isAr ? "أمس" : "Yesterday";
  return new Date(ts).toLocaleDateString(isAr ? "ar-EG" : undefined, {
    month: "short",
    day: "numeric",
  });
}

/**
 * Convert technical exceptions into clear, actionable messages.
 */
export function humanizeErrorMessage(err: unknown, lang: Language = "en"): string {
  const raw = err instanceof Error ? err.message : String(err || "Something went wrong.");
  const lower = raw.toLowerCase();
  const isAr = lang === "ar";

  if (lower.includes("no audio track") || lower.includes("no primary audio")) {
    return isAr
      ? "يبدو أن هذا الملف لا يحتوي على مسار صوتي."
      : "This file doesn't seem to have an audio track.";
  }
  if (lower.includes("quota")) {
    return isAr
      ? "التسريع السحابي المجاني مشغول حاليًا. يمكنك تشغيل المعالجة على جهازك بدلًا من ذلك."
      : "Free Cloud boost is busy right now. You can run this directly on your phone instead.";
  }
  if (lower.includes("hf ") || lower.includes("space") || lower.includes("sse stream")) {
    return isAr
      ? "تعذر الاتصال بالتسريع السحابي حاليًا. تأكد من تشغيل مساحتك أو بدّل إلى المعالجة على الجهاز."
      : "Couldn't reach Cloud boost right now. Make sure your Space URL is running or switch to on-device processing.";
  }
  if (lower.includes("webcodecs") || lower.includes("aac/opus")) {
    return isAr
      ? "تعذر على المتصفح حفظ الصوت داخل الفيديو. جرّب تحديث Safari أو اختيار ملف MP4 / MOV قياسي."
      : "Your browser couldn't encode the clean audio back into video. Try updating iOS Safari or picking a standard MP4/MOV.";
  }
  if (lower.includes("failed to fetch") || lower.includes("networkerror")) {
    return isAr
      ? "لا يوجد اتصال بالإنترنت لهذه الخطوة. تأكد من تفعيل الوضع بدون نت في الإعدادات."
      : "No internet connection was available for that step. If you're offline, make sure Offline Mode is prepared in Settings.";
  }
  return raw;
}
