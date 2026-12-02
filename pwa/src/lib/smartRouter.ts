import type { HFPreset } from "./hfSpace.ts";
import type { Language } from "./i18n.ts";
import { MODEL_IDS, estimateModelDurationSec } from "./modelsManifest.ts";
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
export const LS_INFLIGHT_SEP = "ytclean_inflight_sep";
export const LS_SAFE_LOW_RAM = "ytclean_safe_low_ram";
export const LS_SAFE_LOW_RAM_VER = "ytclean_safe_low_ram_ver";
export const LS_SAFE_LOW_RAM_AT = "ytclean_safe_low_ram_at";
export const SAFE_LOW_RAM_TTL_MS = 24 * 60 * 60 * 1000;

export function markSeparationGracefulExit(
  storage?: Pick<Storage, "removeItem">
): void {
  try {
    (storage ?? globalThis.localStorage)?.removeItem(LS_INFLIGHT_SEP);
  } catch {
    // Ignore storage access errors
  }
}

export function clearSafeLowRamState(
  storage?: Pick<Storage, "removeItem">
): void {
  try {
    const s = storage ?? globalThis.localStorage;
    if (!s) return;
    s.removeItem(LS_SAFE_LOW_RAM);
    s.removeItem(LS_SAFE_LOW_RAM_VER);
    s.removeItem(LS_SAFE_LOW_RAM_AT);
    s.removeItem(LS_INFLIGHT_SEP);
  } catch {
    // Ignore storage access errors
  }
}

export function resolveSafeLowRamBootState(
  storage?: Pick<Storage, "getItem" | "setItem" | "removeItem">,
  currentVersion?: string,
  nowMs: number = Date.now()
): { safeLowRam: boolean; showNotice: boolean } {
  try {
    const s = storage ?? globalThis.localStorage;
    if (!s) return { safeLowRam: false, showNotice: false };
    const crashed = s.getItem(LS_INFLIGHT_SEP) === "1";
    if (crashed) {
      s.removeItem(LS_INFLIGHT_SEP);
      s.setItem(LS_SAFE_LOW_RAM, "1");
      s.setItem(LS_SAFE_LOW_RAM_AT, String(nowMs));
      if (currentVersion) {
        s.setItem(LS_SAFE_LOW_RAM_VER, currentVersion);
      }
      return { safeLowRam: true, showNotice: true };
    }
    if (s.getItem(LS_SAFE_LOW_RAM) === "1") {
      const storedVer = s.getItem(LS_SAFE_LOW_RAM_VER);
      const rawAt = Number(s.getItem(LS_SAFE_LOW_RAM_AT) || 0);
      const expired = rawAt > 0 && nowMs - rawAt > SAFE_LOW_RAM_TTL_MS;
      if ((currentVersion && storedVer !== currentVersion) || expired) {
        clearSafeLowRamState(s);
        return { safeLowRam: false, showNotice: false };
      }
      return { safeLowRam: true, showNotice: false };
    }
    return { safeLowRam: false, showNotice: false };
  } catch {
    return { safeLowRam: false, showNotice: false };
  }
}

export interface RoutingPlan {
  target: "device" | "cloud";
  cloudProvider: "colab" | "hf" | null;
  offlineModel: OfflineModelId;
  fallbackOfflineModel: OfflineModelId;
  cascadeSpleeter: boolean;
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
  hasColabController?: boolean;
  hasColabDirect?: boolean;
  colabWarm?: boolean;
  cacheStatus: CacheCheckResult;
  lang?: Language;
  isMobile?: boolean;
  safeLowRam?: boolean;
}

/**
 * Pick the best local neural separation model for speed, quality, preset, and cache state.
 * - speech_only (WebGPU + !safeLowRam + balanced): selects `mdx` (MDX-9703 n_fft=6144 + Knee Wiener, 14 MB, fast & crash-free).
 * - speech_only (WebGPU + !safeLowRam + high): selects `kim` (Kim Vocal 2 FP16, dynamic T=128 on mobile).
 * - speech_only (WebGPU + safeLowRam): steps down to low-RAM `mdx` (14.8 MB, 2.97s tiles) instead of muddy `spleeter`.
 * - speech_only (no WebGPU / offline fallback): falls back to `spleeter` -> `mrx` -> `tiger`.
 * - speech_sfx: keeps 3-stem `mrx` for dialogue + sound effects mixing.
 */
export function pickRecommendedOfflineModel(
  cacheStatus: CacheCheckResult,
  quality: QualityPreference = "balanced",
  isOnline = true,
  preset: AudioPreset = "speech_only",
  safeLowRam = false
): OfflineModelId {
  if (preset === "speech_sfx") {
    if (!isOnline && !cacheStatus.mrx) {
      if (cacheStatus.spleeter) return "spleeter";
      if (cacheStatus.mdx && cacheStatus.webgpu) return "mdx";
      if (cacheStatus.kim && cacheStatus.webgpu && !safeLowRam) return "kim";
      if (cacheStatus.tiger) return "tiger";
    }
    return "mrx";
  }

  if (cacheStatus.webgpu) {
    if (safeLowRam) {
      if (isOnline || cacheStatus.mdx) return "mdx";
      if (cacheStatus.spleeter) return "spleeter";
    } else if (quality === "high") {
      if (isOnline || cacheStatus.kim) return "kim";
      if (cacheStatus.mdx) return "mdx";
    } else {
      if (isOnline || cacheStatus.mdx) return "mdx";
      if (cacheStatus.spleeter) return "spleeter";
      if (cacheStatus.kim) return "kim";
    }
  }

  if (!isOnline) {
    if (cacheStatus.mdx && cacheStatus.webgpu) return "mdx";
    if (cacheStatus.spleeter) return "spleeter";
    if (cacheStatus.kim && cacheStatus.webgpu && !safeLowRam) return "kim";
    if (cacheStatus.mrx) return "mrx";
    if (cacheStatus.tiger) return "tiger";
  }

  return "spleeter";
}

/**
 * Automatically route a clip between on-device separation and optional Cloud boost
 * (strictly gated on hasCloudSpace).
 */
export function resolveProcessingPlan(input: RoutingInput): RoutingPlan {
  const {
    mode,
    quality,
    preset,
    durationSec,
    isOnline,
    hasCloudSpace,
    hasColabController = false,
    hasColabDirect = false,
    colabWarm = false,
    cacheStatus,
    lang = "en",
    isMobile = false,
    safeLowRam = false,
  } = input;
  const forceSafeMrx = Boolean(isMobile || safeLowRam);
  let offlineModel = pickRecommendedOfflineModel(
    cacheStatus,
    quality,
    isOnline,
    preset,
    safeLowRam
  );
  if (safeLowRam && preset === "speech_sfx") {
    offlineModel = "mrx";
  } else if (safeLowRam && !cacheStatus.webgpu) {
    offlineModel = "spleeter";
  } else if (isMobile && offlineModel === "tiger") {
    offlineModel = preset === "speech_sfx" ? "mrx" : "spleeter";
  }
  const fallbackOfflineModel: OfflineModelId = offlineModel;
  const hfPreset: HFPreset =
    preset === "speech_only"
      ? "speech_only"
      : quality === "high"
        ? "speech_sfx"
        : "speech_sfx_turbo";

  const hasColab = Boolean(hasColabDirect || hasColabController);
  const hasAnyCloud = Boolean(hasColab || hasCloudSpace);
  let target: "device" | "cloud";
  let cloudProvider: "colab" | "hf" | null = null;

  if (!hasAnyCloud || mode === "device" || !isOnline) {
    target = "device";
  } else if (hasColab) {
    target = "cloud";
    cloudProvider = "colab";
  } else if (mode === "cloud") {
    target = "cloud";
    cloudProvider = "hf";
  } else if (durationSec > LONG_CLIP_THRESHOLD_SEC || (quality === "high" && !forceSafeMrx)) {
    target = "cloud";
    cloudProvider = "hf";
  } else {
    target = "device";
  }

  const anyLocalCached = MODEL_IDS.some((id) => Boolean(cacheStatus[id]));
  const cascadeSpleeter = false;
  const needsFirstTimeDownload = target === "device" && !cacheStatus[offlineModel];
  const blockedOffline = !isOnline && target === "device" && !anyLocalCached;

  let estimatedSec: number;
  if (target === "cloud" && cloudProvider === "colab") {
    estimatedSec =
      colabWarm || hasColabDirect
        ? Math.max(4, Math.round(durationSec * 0.028 + 3))
        : Math.max(22, Math.round(durationSec * 0.028 + 25));
  } else if (target === "cloud") {
    estimatedSec = Math.max(8, Math.round(durationSec * 0.08 + 8));
  } else {
    estimatedSec = estimateModelDurationSec(
      offlineModel,
      durationSec,
      cacheStatus.webgpu,
      safeLowRam
    );
  }

  const isAr = lang === "ar";
  const humanEngineLabel =
    target === "cloud"
      ? cloudProvider === "colab"
        ? isAr
          ? "كولاب GPU"
          : "Colab GPU"
        : isAr
          ? "سحابي"
          : "Cloud boost"
      : isAr
        ? "على الجهاز"
        : "On device";

  let summaryNote: string;
  if (blockedOffline) {
    summaryNote = isAr ? "بدون نت — نزّل المحرك من الإعدادات" : "Offline — download engine in Settings";
  } else if (target === "cloud" && cloudProvider === "colab") {
    summaryNote = colabWarm
      ? isAr
        ? "كولاب GPU جاهز · سريع جدًا"
        : "Colab GPU ready · ultra-fast"
      : hasColabDirect
        ? isAr
          ? "كولاب GPU · متصل"
          : "Colab GPU · connected"
        : isAr
          ? "كولاب GPU · يوقظ تلقائيًا"
          : "Colab GPU · auto-wake";
  } else if (target === "cloud") {
    summaryNote = isAr ? "التسريع السحابي" : "Cloud boost";
  } else if (needsFirstTimeDownload) {
    summaryNote = isAr ? "على جهازك · تنزيل مرة واحدة" : "On device · first-time download";
  } else {
    summaryNote = isAr ? "على جهازك" : "On device";
  }

  return {
    target,
    cloudProvider,
    offlineModel,
    fallbackOfflineModel,
    cascadeSpleeter,
    hfPreset,
    estimatedSec,
    humanEngineLabel,
    summaryNote,
    needsFirstTimeDownload,
    blockedOffline,
  };
}

/**
 * Translate internal worker/mediabunny progress messages into 3 short steps.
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
      label: isAr ? "حفظ الفيديو…" : "Saving video…",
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
      label: isAr ? "قراءة الصوت…" : "Reading audio…",
    };
  }

  if (lower.includes("download") || lower.includes("caching") || lower.includes("cached after")) {
    return {
      step: 2,
      label: isAr ? "تنزيل المحرك (مرة واحدة)…" : "Downloading engine (once)…",
    };
  }

  if (lower.includes("queued")) {
    return {
      step: 2,
      label: isAr ? "في انتظار طابور كولاب GPU…" : "Waiting in Colab GPU queue…",
    };
  }

  if (lower.includes("loading mel-band") || lower.includes("loading roformer")) {
    return {
      step: 2,
      label: isAr ? "تحميل نموذج كولاب (أول مرة)…" : "Loading Colab AI model (first run)…",
    };
  }

  if (lower.includes("loading ai engine") || lower.includes("loading engine")) {
    return {
      step: 2,
      label: isAr ? "تحميل محرك العزل…" : "Loading AI engine…",
    };
  }

  if (lower.includes("resuming cloud")) {
    return {
      step: 2,
      label: isAr ? "استئناف المعالجة السحابية…" : "Resuming cloud job…",
    };
  }

  if (lower.includes("upload") || lower.includes("waking") || lower.includes("re-waking") || lower.includes("sending audio")) {
    return {
      step: 2,
      label: lower.includes("waking")
        ? isAr
          ? "تشغيل معالج GPU السحابي…"
          : "Waking Colab GPU…"
        : isAr
          ? "الرفع إلى السحابة…"
          : "Uploading to cloud…",
    };
  }

  return {
    step: 2,
    label: isAr ? "إزالة الموسيقى…" : "Removing music…",
  };
}

/**
 * Normalize legacy or internal engine badges for compact library display.
 */
export function formatEngineDisplay(rawEngine: string, lang: Language = "en"): string {
  const lower = (rawEngine || "").toLowerCase();
  const isAr = lang === "ar";
  if (lower.includes("colab") || lower.includes("كولاب")) {
    return isAr ? "كولاب GPU" : "Colab GPU";
  }
  if (lower.includes("zerogpu") || lower.includes("cloud") || lower.includes("hf") || lower.includes("سحاب")) {
    return isAr ? "سحابي" : "Cloud";
  }
  return isAr ? "على الجهاز" : "On device";
}

/**
 * Normalize legacy preset strings to short everyday labels.
 */
export function formatPresetDisplay(rawPreset: string, lang: Language = "en"): string {
  const lower = (rawPreset || "").toLowerCase();
  const isAr = lang === "ar";
  if ((lower.includes("only") && !lower.includes("sfx")) || lower.includes("فقط")) {
    return isAr ? "صوت فقط" : "Voice only";
  }
  return isAr ? "صوت + مؤثرات" : "Voice + SFX";
}

/**
 * Format an ISO timestamp as a concise relative date for saved files.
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
 * Convert technical exceptions into clear, short messages.
 */
export function humanizeErrorMessage(err: unknown, lang: Language = "en"): string {
  const raw = err instanceof Error ? err.message : String(err || "Something went wrong.");
  const lower = raw.toLowerCase();
  const isAr = lang === "ar";

  if (lower.includes("no audio track") || lower.includes("no primary audio")) {
    return isAr ? "لا يوجد صوت في هذا الملف." : "No audio track found in this file.";
  }
  if (lower.includes("quota")) {
    return isAr
      ? "نفد الرصيد السحابي اليومي الآن. جرّب المعالجة على جهازك أو أضف رمز HF إضافيًا."
      : "Cloud daily quota reached. Run on device or add another HF token in Settings.";
  }
  if (lower.includes("stalled") || lower.includes("expired")) {
    return isAr
      ? "انتهت مهلة المهمة السحابية السابقة. أعد إرسال المقطع أو عالجه على جهازك."
      : "Previous cloud job stalled or expired. Re-run the clip or process on device.";
  }
  if (lower.includes("hf ") || lower.includes("space") || lower.includes("sse stream")) {
    return isAr
      ? "تعذر الاتصال بالسحابة. تأكد من الرابط أو عالج الملف على جهازك."
      : "Could not reach Cloud Boost. Check settings or run on device.";
  }
  if (lower.includes("webcodecs") || lower.includes("aac/opus")) {
    return isAr
      ? "هذا المتصفح لا يدعم ترميز الصوت للفيديو محليًا (يتطلب Safari 26+ على iPhone أو التسريع السحابي)."
      : "This browser lacks WebCodecs MP4 audio encoding (needs Safari 26+ on iPhone or Cloud Boost).";
  }
  if (lower.includes("failed to fetch") || lower.includes("networkerror")) {
    return isAr
      ? "لا يوجد اتصال بالإنترنت. للعمل بدون نت احفظ المحرك من الإعدادات أولًا."
      : "No connection. Save Offline Mode in Settings before going offline.";
  }
  return raw;
}
