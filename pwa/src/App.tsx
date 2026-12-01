import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bug,
  Check,
  CheckCircle2,
  ChevronDown,
  Cloud,
  Copy,
  Cpu,
  FileDown,
  Film,
  Loader2,
  Moon,
  Music,
  Play,
  Radio,
  RotateCcw,
  Settings,
  SlidersHorizontal,
  Sun,
  Upload,
  VolumeX,
  WifiOff,
  X,
  XCircle,
  Zap,
} from "lucide-react";
import { OfflineLibrary, formatBytes, formatDuration } from "./components/OfflineLibrary.tsx";

const LiveWatchModal = lazy(() =>
  import("./components/LiveWatchModal.tsx").then((m) => ({ default: m.LiveWatchModal }))
);
const PlayerModal = lazy(() =>
  import("./components/PlayerModal.tsx").then((m) => ({ default: m.PlayerModal }))
);
const SettingsModal = lazy(() =>
  import("./components/SettingsModal.tsx").then((m) => ({ default: m.SettingsModal }))
);
import { encodeWavBlob, sanitizeStem } from "./lib/audioMath.ts";
import {
  getColabStatus,
  isColabTerminalError,
  normalizeControllerUrl,
  resumeColabJob,
  submitAndAwaitColabJob,
  wakeColab,
  type ColabControllerStatus,
} from "./lib/colabClient.ts";
import {
  createDiagRunId,
  formatAgentDiagnosticReportAsync,
  getDiagRuns,
  logDiag,
  primeDiagnosticsEnv,
  saveDiagnosticReportTxt,
  shareOrCopyDiagnosticReport,
} from "./lib/diagnostics.ts";
import {
  getAppBuildId,
  getAppVersion,
  isTelemetryEnabled,
  setTelemetryEnabled,
  trackTelemetry,
} from "./lib/telemetry.ts";
import {
  computeQuotaCapacity,
  estimateCloudQuotaSec,
  fetchPoolQuota,
  formatGpuSecondsShort,
  formatResetCountdown,
  markTokenQuotaExhausted,
  parseHfTokens,
  recordLocalQuotaUsage,
  type HFPresetQuota,
  type PoolQuotaSummary,
} from "./lib/hfQuota.ts";
import {
  isQuotaError,
  isTerminalCloudError,
  normalizeSpaceUrl,
  resumeHFSpaceJob,
  separateOnHFSpace,
} from "./lib/hfSpace.ts";
import {
  clearLocalCheckpoint,
  loadLocalCheckpoint,
  readCheckpointOriginalFile,
  type LocalCheckpoint,
} from "./lib/localCheckpoint.ts";
import { ensurePushToken, notifyJobFinished } from "./lib/notifications.ts";
import {
  clearPendingCloudJob,
  loadPendingCloudJob,
  readPendingOriginalFile,
  savePendingCloudJob,
  stageOriginalFileInOpfs,
  type PendingCloudJob,
} from "./lib/pendingCloudJob.ts";
import {
  LS_LANG,
  MESSAGES,
  detectInitialLanguage,
  type Language,
} from "./lib/i18n.ts";
import {
  decodeAudioToPcm,
  extractCompressedAudio,
  inspectMediaFile,
  isMobileOrIos,
  remuxWithCleanM4a,
  streamSeparateAndRemux,
  type MediaInspection,
  type RemuxResult,
} from "./lib/media.ts";
import { checkOfflineCacheStatus, prefetchOfflineBundle } from "./lib/offlineCache.ts";
import { offlineClient } from "./lib/offlineClient.ts";
import {
  clearLibrary,
  deleteLibraryItem,
  getLibraryItem,
  listLibraryItems,
  renameLibraryItem,
  saveLibraryItem,
  materializeBlobForStorage,
  type OfflineLibraryItem,
} from "./lib/offlineLibrary.ts";
import {
  LS_INFLIGHT_SEP,
  LS_SAFE_LOW_RAM,
  LS_SAFE_LOW_RAM_VER,
  SFX_GAIN_MAP,
  humanizeErrorMessage,
  humanizeStageDetail,
  pickRecommendedOfflineModel,
  resolveProcessingPlan,
  resolveSafeLowRamBootState,
  type AudioPreset,
  type ProcessingPreference,
  type QualityPreference,
  type SfxLevel,
  type ThemePreference,
} from "./lib/smartRouter.ts";
import type { CacheCheckResult, OfflineModelId } from "./workers/separator.worker.ts";

const LS_COLAB_URL = "ytclean_colab_controller_url";
const LS_COLAB_KEY = "ytclean_colab_access_key";
const LS_HF_URL = "ytclean_hf_space_url";
const LS_HF_TOKEN = "ytclean_hf_token";
const LS_THEME = "ytclean_theme";
const LS_PRESET = "ytclean_preset";
const LS_PROC_PREF = "ytclean_proc_pref";
const LS_QUALITY_PREF = "ytclean_quality_pref";
const LS_SFX_LEVEL = "ytclean_sfx_level";
const LS_LOUDNORM = "ytclean_loudnorm";
const LS_DUAL_TRACK = "ytclean_dual_track";
const LS_RESTORE_VOICE = "ytclean_restore_voice";

function readEnum<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  try {
    const val = localStorage.getItem(key);
    return val && (allowed as readonly string[]).includes(val) ? (val as T) : fallback;
  } catch {
    return fallback;
  }
}

function resolveActualTheme(pref: ThemePreference): "light" | "dark" {
  if (pref === "system") {
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  return pref;
}

interface StagedClip {
  file: File;
  info: MediaInspection;
  title: string;
}

export default function App() {
  const [lang, setLang] = useState<Language>(() => detectInitialLanguage());
  const t = MESSAGES[lang];

  const [preset, setPreset] = useState<AudioPreset>(() =>
    readEnum(LS_PRESET, ["speech_only", "speech_sfx"], "speech_only")
  );
  const [processingPref, setProcessingPref] = useState<ProcessingPreference>(() =>
    readEnum(LS_PROC_PREF, ["auto", "device", "cloud"], "auto")
  );
  const [qualityPref, setQualityPref] = useState<QualityPreference>(() =>
    readEnum(LS_QUALITY_PREF, ["balanced", "high"], "balanced")
  );
  const [sfxLevel, setSfxLevel] = useState<SfxLevel>(() =>
    readEnum(LS_SFX_LEVEL, ["subtle", "natural", "louder"], "natural")
  );
  const [loudnorm, setLoudnorm] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(LS_LOUDNORM);
      return saved === null ? true : saved === "true";
    } catch {
      return true;
    }
  });
  const [dualTrack, setDualTrack] = useState<boolean>(() => {
    try {
      return localStorage.getItem(LS_DUAL_TRACK) === "true";
    } catch {
      return false;
    }
  });
  const [restoreVoice, setRestoreVoice] = useState<boolean>(() => {
    try {
      return localStorage.getItem(LS_RESTORE_VOICE) === "true";
    } catch {
      return false;
    }
  });
  const [initialBootRam] = useState(() =>
    resolveSafeLowRamBootState(
      undefined,
      typeof __APP_VERSION__ !== "undefined" ? __APP_VERSION__ : undefined
    )
  );
  const [safeLowRam, setSafeLowRam] = useState<boolean>(initialBootRam.safeLowRam);
  const [safeLowRamNotice, setSafeLowRamNotice] = useState<boolean>(initialBootRam.showNotice);
  const [liveWatchOpen, setLiveWatchOpen] = useState(false);
  const [themePref, setThemePref] = useState<ThemePreference>(() =>
    readEnum(LS_THEME, ["light", "dark", "system"], "light")
  );
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">(() =>
    resolveActualTheme(readEnum(LS_THEME, ["light", "dark", "system"], "light"))
  );

  const [colabUrl, setColabUrl] = useState(() => localStorage.getItem(LS_COLAB_URL) || "");
  const [colabAccessKey, setColabAccessKey] = useState(
    () => localStorage.getItem(LS_COLAB_KEY) || ""
  );
  const [colabState, setColabState] = useState<ColabControllerStatus>({ status: "sleeping" });
  const [hfSpaceUrl, setHfSpaceUrl] = useState(() => localStorage.getItem(LS_HF_URL) || "");
  const [hfToken, setHfToken] = useState(() => localStorage.getItem(LS_HF_TOKEN) || "");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [telemetryEnabled, setTelemetryEnabledState] = useState<boolean>(() =>
    isTelemetryEnabled()
  );
  const appVersion = useMemo(() => getAppVersion(), []);
  const appBuildId = useMemo(() => getAppBuildId(), []);
  const handleChangeTelemetry = useCallback((next: boolean) => {
    setTelemetryEnabled(next);
    setTelemetryEnabledState(next);
  }, []);
  const changePreset = (next: AudioPreset) => {
    setPreset(next);
    try {
      localStorage.setItem(LS_PRESET, next);
    } catch {
      // Non-fatal
    }
  };

  const hasColabController = Boolean(colabUrl.trim() && colabAccessKey.trim());
  const hasCloudBoost = Boolean(hfSpaceUrl.trim() && hfToken.trim());
  const hasAnyCloud = hasColabController || hasCloudBoost;
  const isMobile = useMemo(() => isMobileOrIos(), []);

  const [isOnline, setIsOnline] = useState(() =>
    typeof navigator !== "undefined" ? navigator.onLine : true
  );

  const [cacheStatus, setCacheStatus] = useState<CacheCheckResult>({
    spleeter: false,
    mdx: false,
    kim: false,
    mrx: false,
    tiger: false,
    webgpu: false,
    webgpuF16: false,
  });
  const [prefetchState, setPrefetchState] = useState<{
    model: OfflineModelId | null;
    pct: number;
  }>({ model: null, pct: 0 });
  const [prefetchError, setPrefetchError] = useState<string | null>(null);

  const [stagedClip, setStagedClip] = useState<StagedClip | null>(null);
  const [inspectingFile, setInspectingFile] = useState(false);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewMode, setPreviewMode] = useState<"clean" | "original">("clean");
  const [previewAudio, setPreviewAudio] = useState<{
    cleanUrl: string;
    origUrl: string;
  } | null>(null);

  const [processing, setProcessing] = useState(false);
  const [activeTarget, setActiveTarget] = useState<"device" | "cloud" | null>(null);
  const [progressPct, setProgressPct] = useState(0);
  const [stageDetail, setStageDetail] = useState("");
  const [elapsedLive, setElapsedLive] = useState(0);
  const [fallbackNotice, setFallbackNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cloudErrorCanRetryLocal, setCloudErrorCanRetryLocal] = useState(false);

  const [libraryItems, setLibraryItems] = useState<OfflineLibraryItem[]>([]);
  const [storageSummary, setStorageSummary] = useState({ count: 0, totalBytes: 0 });
  const [playingItem, setPlayingItem] = useState<OfflineLibraryItem | null>(null);
  const [lastProcessed, setLastProcessed] = useState<{
    itemId: string;
    originalFile: File;
  } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [pendingCloudJob, setPendingCloudJob] = useState<PendingCloudJob | null>(() =>
    loadPendingCloudJob()
  );
  const [pendingLocalCkpt, setPendingLocalCkpt] = useState<LocalCheckpoint | null>(() =>
    loadLocalCheckpoint()
  );
  const [diagNotice, setDiagNotice] = useState<string | null>(null);
  const [quotaSummary, setQuotaSummary] = useState<PoolQuotaSummary | null>(null);
  const [quotaLoading, setQuotaLoading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const processingRef = useRef(false);
  const wakeLockRef = useRef<{ release: () => Promise<void> } | null>(null);
  const resumeCloudRef = useRef<(() => Promise<void>) | null>(null);
  const activeRunIdRef = useRef<string | null>(null);

  const refreshLibrary = useCallback(async () => {
    const items = await listLibraryItems().catch(() => [] as OfflineLibraryItem[]);
    const totalBytes = items.reduce((acc, it) => acc + (it.sizeBytes || it.blob?.size || 0), 0);
    setLibraryItems(items);
    setStorageSummary({ count: items.length, totalBytes });
  }, []);

  useEffect(() => {
    return () => {
      if (previewAudio) {
        URL.revokeObjectURL(previewAudio.cleanUrl);
        URL.revokeObjectURL(previewAudio.origUrl);
      }
    };
  }, [previewAudio]);

  const refreshCacheStatus = useCallback(async () => {
    try {
      const st = await checkOfflineCacheStatus();
      setCacheStatus(st);
    } catch {
      // Ignore cache API errors in restricted contexts
    }
  }, []);

  const refreshCloudQuota = useCallback(async () => {
    if (!hfToken.trim() || !isOnline) {
      if (!hfToken.trim()) setQuotaSummary(null);
      return;
    }
    setQuotaLoading(true);
    try {
      const summary = await fetchPoolQuota(hfToken);
      setQuotaSummary(summary);
    } catch {
      // Non-fatal
    } finally {
      setQuotaLoading(false);
    }
  }, [hfToken, isOnline]);

  const refreshColabStatus = useCallback(async () => {
    if (!hasColabController || !isOnline) return;
    try {
      const st = await getColabStatus(colabUrl, colabAccessKey);
      setColabState(st);
    } catch {
      // Non-fatal on mount
    }
  }, [hasColabController, isOnline, colabUrl, colabAccessKey]);

  const prewarmColab = useCallback(() => {
    if (!hasColabController || !isOnline || processingPref === "device") return;
    if (colabState.status === "ready" || colabState.status === "waking") return;
    setColabState((prev) => ({ ...prev, status: "waking" }));
    void wakeColab(colabUrl, colabAccessKey)
      .then((wk) => {
        setColabState({
          status: "ready",
          tunnelUrl: wk.tunnelUrl,
          sessionToken: wk.sessionToken,
          gpuTier: wk.gpuTier,
          gpuName: wk.gpuName,
          modelReady: wk.modelReady,
          activeJobs: wk.activeJobs,
          queueDepth: wk.queueDepth,
          idleTimeoutSec: wk.idleTimeoutSec,
          idleRemainingSec: wk.idleTimeoutSec,
          usageSummary: wk.usageSummary,
        });
      })
      .catch((err) => {
        setColabState((prev) => ({
          ...prev,
          status: "error",
          lastError: err instanceof Error ? err.message : String(err),
        }));
      });
  }, [hasColabController, isOnline, processingPref, colabState.status, colabUrl, colabAccessKey]);

  useEffect(() => {
    if (hasColabController && isOnline) {
      void refreshColabStatus();
    } else if (!hasColabController) {
      setColabState({ status: "sleeping" });
    }
  }, [hasColabController, isOnline, refreshColabStatus]);

  useEffect(() => {
    if (hasCloudBoost && isOnline) {
      void refreshCloudQuota();
    } else if (!hasCloudBoost) {
      setQuotaSummary(null);
    }
  }, [hasCloudBoost, isOnline, refreshCloudQuota]);

  useEffect(() => {
    void refreshLibrary();
    void refreshCacheStatus();
    logDiag("app_boot", {
      safeLowRam,
      hasPendingCloud: Boolean(pendingCloudJob),
    });
    if (pendingCloudJob) {
      logDiag("cloud_resume_found", { hasVideo: pendingCloudJob.hasVideo });
    }
    void primeDiagnosticsEnv().then((envExtras) => {
      logDiag("env_probe", {
        swCache: envExtras.swCache,
        usageMb: envExtras.storageUsageMb,
        quotaMb: envExtras.storageQuotaMb,
      });
      trackTelemetry("app_open", {
        lang,
        swCache: envExtras.swCache,
      });
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    processingRef.current = processing;
  }, [processing]);

  useEffect(() => {
    const onVisibility = () => {
      logDiag("app_visibility", {
        state: document.visibilityState,
        processing: processingRef.current,
        runId: activeRunIdRef.current ?? undefined,
      });
      if (document.visibilityState !== "visible") return;
      if (!processingRef.current) {
        setPendingCloudJob(loadPendingCloudJob());
        setPendingLocalCkpt(loadLocalCheckpoint());
        return;
      }
      const navWithWake = navigator as Navigator & {
        wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> };
      };
      if (navWithWake.wakeLock && !wakeLockRef.current) {
        void navWithWake.wakeLock
          .request("screen")
          .then((wl) => {
            wakeLockRef.current = wl;
          })
          .catch(() => {});
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, []);

  useEffect(() => {
    if (!diagNotice) return;
    const timer = window.setTimeout(() => setDiagNotice(null), 2600);
    return () => window.clearTimeout(timer);
  }, [diagNotice]);

  const handleShareDiag = () => {
    void formatAgentDiagnosticReportAsync({ cacheStatus, lastError: errorMsg })
      .then((report) => shareOrCopyDiagnosticReport(report))
      .then((res) => {
        if (res === "shared") setDiagNotice(t.diagShared);
        else if (res === "copied") setDiagNotice(t.diagCopied);
      });
  };

  const handleSaveDiagTxt = () => {
    void formatAgentDiagnosticReportAsync({ cacheStatus, lastError: errorMsg })
      .then((report) => saveDiagnosticReportTxt(report))
      .then((res) => {
        if (res === "shared") setDiagNotice(t.diagShared);
        else if (res === "downloaded") setDiagNotice(t.diagSavedTxt);
      });
  };

  const handleResetSafeLowRam = useCallback(() => {
    try {
      localStorage.removeItem(LS_SAFE_LOW_RAM);
      localStorage.removeItem(LS_SAFE_LOW_RAM_VER);
      localStorage.removeItem(LS_INFLIGHT_SEP);
    } catch {
      // Ignore storage errors
    }
    setSafeLowRam(false);
    setSafeLowRamNotice(false);
    logDiag("low_ram_reset");
  }, []);

  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    document.title = MESSAGES[lang].docTitle;
    try {
      localStorage.setItem(LS_LANG, lang);
    } catch {
      // Ignore storage quota errors
    }
  }, [lang]);

  useEffect(() => {
    const apply = () => {
      const next = resolveActualTheme(themePref);
      setResolvedTheme(next);
      document.documentElement.dataset.theme = next;
      const meta = document.getElementById("theme-color-meta");
      if (meta) {
        meta.setAttribute("content", next === "dark" ? "#1B1A18" : "#FAF9F5");
      }
    };
    apply();
    try {
      localStorage.setItem(LS_THEME, themePref);
    } catch {
      // Ignore storage quota errors
    }
    if (themePref === "system" && window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      mq.addEventListener("change", apply);
      return () => mq.removeEventListener("change", apply);
    }
  }, [themePref]);

  useEffect(() => {
    try {
      localStorage.setItem(LS_PROC_PREF, processingPref);
      localStorage.setItem(LS_QUALITY_PREF, qualityPref);
      localStorage.setItem(LS_SFX_LEVEL, sfxLevel);
      localStorage.setItem(LS_LOUDNORM, String(loudnorm));
      localStorage.setItem(LS_DUAL_TRACK, String(dualTrack));
      localStorage.setItem(LS_RESTORE_VOICE, String(restoreVoice));
    } catch {
      // Ignore storage quota errors
    }
  }, [processingPref, qualityPref, sfxLevel, loudnorm, dualTrack, restoreVoice]);

  useEffect(() => {
    if (!processing) return;
    const start = Date.now();
    const timer = setInterval(() => {
      setElapsedLive((Date.now() - start) / 1000);
    }, 250);
    return () => clearInterval(timer);
  }, [processing]);

  const handleSaveColab = (url: string, key: string) => {
    const normalized = normalizeControllerUrl(url);
    const cleanKey = key.trim();
    setColabUrl(normalized);
    setColabAccessKey(cleanKey);
    localStorage.setItem(LS_COLAB_URL, normalized);
    localStorage.setItem(LS_COLAB_KEY, cleanKey);
  };

  const handleSaveHf = (url: string, token: string) => {
    const normalized = normalizeSpaceUrl(url);
    setHfSpaceUrl(normalized);
    setHfToken(token);
    localStorage.setItem(LS_HF_URL, normalized);
    localStorage.setItem(LS_HF_TOKEN, token);
  };

  const handlePrefetch = async (model: OfflineModelId) => {
    setPrefetchError(null);
    setPrefetchState({ model, pct: 0 });
    try {
      const next = await prefetchOfflineBundle(model, (pct) => {
        setPrefetchState({ model, pct });
      });
      setCacheStatus(next);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      setPrefetchError(
        msg.toLowerCase().includes("private") ? msg : t.prefetchFailedMsg
      );
    } finally {
      setPrefetchState({ model: null, pct: 0 });
    }
  };

  const handleSelectFile = async (file: File) => {
    if (processing || inspectingFile || previewLoading) return;
    setErrorMsg(null);
    setSafeLowRamNotice(false);
    setCloudErrorCanRetryLocal(false);
    setFallbackNotice(null);
    setPreviewAudio(null);
    setLiveWatchOpen(false);
    setInspectingFile(true);
    const inspectT0 = performance.now();
    try {
      const info = await inspectMediaFile(file);
      const inspectMs = Math.round(performance.now() - inspectT0);
      logDiag("file_inspected", {
        hasVideo: info.hasVideo,
        hasAudio: info.hasAudio,
        durationSec: Number(info.durationSec.toFixed(1)),
        sizeMb: Number((file.size / 1048576).toFixed(1)),
      });
      trackTelemetry("media_selected", {
        mediaType: info.hasVideo ? "video" : "audio",
        container: info.container ?? null,
        sizeBytes: file.size,
        durationSec: Number(info.durationSec.toFixed(1)),
        videoCodec: info.videoCodec ?? null,
        audioCodec: info.audioCodec ?? null,
        videoWidth: info.videoWidth ?? null,
        videoHeight: info.videoHeight ?? null,
        audioChannels: info.audioChannels ?? null,
        audioSampleRate: info.audioSampleRate ?? null,
        inspectMs,
      });
      if (!info.hasAudio) {
        throw new Error("This file has no audio track.");
      }
      setStagedClip({
        file,
        info,
        title: sanitizeStem(file.name),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      logDiag("file_inspect_error", {
        msg,
      });
      trackTelemetry("file_inspect_error", {
        sizeBytes: file.size,
        errorMsg: msg,
      });
      setErrorMsg(humanizeErrorMessage(err, lang));
    } finally {
      setInspectingFile(false);
    }
  };

  const handleQuickPreview = async () => {
    if (!stagedClip || processing || previewLoading) return;
    setErrorMsg(null);
    setSafeLowRamNotice(false);
    setPreviewLoading(true);
    setPreviewMode("clean");
    try {
      const dur = stagedClip.info.durationSec || 20;
      const startSec = Math.min(Math.max(0, dur * 0.15), Math.max(0, dur - 10));
      const endSec = Math.min(dur, startSec + 10);
      const decoded = await decodeAudioToPcm(stagedClip.file, undefined, { startSec, endSec });
      const origBlob = encodeWavBlob(decoded.channelData, decoded.sampleRate);
      const previewModel = pickRecommendedOfflineModel(
        cacheStatus,
        qualityPref,
        isOnline,
        preset,
        safeLowRam
      );
      const safePreviewModel: OfflineModelId =
        safeLowRam ? (preset === "speech_sfx" ? "mrx" : "spleeter") : previewModel;
      const previewCascadeSpleeter =
        safePreviewModel === "kim" &&
        qualityPref === "high" &&
        (isOnline || Boolean(cacheStatus.spleeter));
      const sepRes = await offlineClient.separate({
        channelData: decoded.channelData,
        sampleRate: decoded.sampleRate,
        model: safePreviewModel,
        preset,
        sfxGain: SFX_GAIN_MAP[sfxLevel],
        loudnorm,
        cascadeSpleeter: previewCascadeSpleeter,
        lowRam: isMobile || safeLowRam,
        forceSingleThread: safeLowRam,
      });
      void refreshCacheStatus();
      const cleanBlob = encodeWavBlob(sepRes.channelData, sepRes.sampleRate);
      setPreviewAudio({
        cleanUrl: URL.createObjectURL(cleanBlob),
        origUrl: URL.createObjectURL(origBlob),
      });
    } catch (err) {
      setErrorMsg(humanizeErrorMessage(err, lang));
    } finally {
      setPreviewLoading(false);
    }
  };

  const stagedPlan = useMemo(() => {
    if (!stagedClip) return null;
    return resolveProcessingPlan({
      mode: processingPref,
      quality: qualityPref,
      preset,
      durationSec: stagedClip.info.durationSec,
      isOnline,
      hasCloudSpace: hasCloudBoost,
      hasColabController,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
    });
  }, [
    stagedClip,
    processingPref,
    qualityPref,
    preset,
    isOnline,
    hasCloudBoost,
    hasColabController,
    colabState.status,
    cacheStatus,
    lang,
    isMobile,
    safeLowRam,
  ]);

  const fastQualityEstSec = useMemo(() => {
    if (!stagedClip) return null;
    return resolveProcessingPlan({
      mode: processingPref,
      quality: "balanced",
      preset,
      durationSec: stagedClip.info.durationSec,
      isOnline,
      hasCloudSpace: hasCloudBoost,
      hasColabController,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
    }).estimatedSec;
  }, [
    stagedClip,
    processingPref,
    preset,
    isOnline,
    hasCloudBoost,
    hasColabController,
    colabState.status,
    cacheStatus,
    lang,
    isMobile,
    safeLowRam,
  ]);

  const bestQualityEstSec = useMemo(() => {
    if (!stagedClip) return null;
    return resolveProcessingPlan({
      mode: processingPref,
      quality: "high",
      preset,
      durationSec: stagedClip.info.durationSec,
      isOnline,
      hasCloudSpace: hasCloudBoost,
      hasColabController,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
    }).estimatedSec;
  }, [
    stagedClip,
    processingPref,
    preset,
    isOnline,
    hasCloudBoost,
    hasColabController,
    colabState.status,
    cacheStatus,
    lang,
    isMobile,
    safeLowRam,
  ]);

  const startProcessing = async (forceLocal = false) => {
    if (!stagedClip || processing) return;
    const { file, info, title } = stagedClip;
    const plan = resolveProcessingPlan({
      mode: forceLocal ? "device" : processingPref,
      quality: qualityPref,
      preset,
      durationSec: info.durationSec,
      isOnline,
      hasCloudSpace: hasCloudBoost,
      hasColabController,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
    });

    if (plan.target === "cloud" && !hasAnyCloud) {
      setSettingsOpen(true);
      setErrorMsg(t.connectCloudError);
      return;
    }

    if (plan.blockedOffline) {
      setErrorMsg(t.blockedOfflineError);
      return;
    }

    setErrorMsg(null);
    setSafeLowRamNotice(false);
    setCloudErrorCanRetryLocal(false);
    setFallbackNotice(null);
    setProcessing(true);
    setProgressPct(5);
    setElapsedLive(0);
    setStageDetail("Reading audio…");
    setActiveTarget(plan.target);

    const controller = new AbortController();
    abortRef.current = controller;
    const t0 = performance.now();
    const sfxGain = SFX_GAIN_MAP[sfxLevel];
    const runId = createDiagRunId();
    activeRunIdRef.current = runId;

    logDiag("job_start", {
      runId,
      target: plan.target,
      cloudProvider: plan.cloudProvider,
      requestedQuality: qualityPref,
      model: plan.target === "cloud" ? plan.hfPreset : plan.offlineModel,
      preset,
      safeLowRam,
      isMobile,
      dualTrack,
    });
    trackTelemetry("job_started", {
      runId,
      target: plan.target,
      cloudProvider: plan.cloudProvider ?? null,
      model: plan.target === "cloud" ? plan.hfPreset : plan.offlineModel,
      preset,
      quality: qualityPref,
      mediaType: info.hasVideo ? "video" : "audio",
      container: info.container ?? null,
      sizeBytes: file.size,
      durationSec: Number(info.durationSec.toFixed(1)),
      videoCodec: info.videoCodec ?? null,
      audioCodec: info.audioCodec ?? null,
      videoWidth: info.videoWidth ?? null,
      videoHeight: info.videoHeight ?? null,
      audioChannels: info.audioChannels ?? null,
      audioSampleRate: info.audioSampleRate ?? null,
    });

    try {
      const navWithWake = navigator as Navigator & {
        wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> };
      };
      if (navWithWake.wakeLock) {
        wakeLockRef.current = await navWithWake.wakeLock.request("screen").catch(() => null);
      }
    } catch {
      wakeLockRef.current = null;
    }

    const runDevicePipeline = async (modelToUse: OfflineModelId) => {
      setActiveTarget("device");
      setProgressPct(10);
      setStageDetail(
        cacheStatus[modelToUse] ? "Reading audio…" : "Downloading engine (once)…"
      );
      await clearLocalCheckpoint().catch(() => {});
      setPendingLocalCkpt(null);
      try {
        localStorage.setItem(LS_INFLIGHT_SEP, "1");
      } catch {
        // Ignore storage errors
      }
      const remuxed = await streamSeparateAndRemux({
        file,
        baseName: title,
        model: modelToUse,
        preset,
        sfxGain,
        loudnorm,
        dualTrack,
        cascadeSpleeter: modelToUse === "kim" && plan.cascadeSpleeter,
        safeLowRam,
        enableCheckpoint: true,
        runId,
        onProgress: (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        },
        signal: controller.signal,
      });

      void refreshCacheStatus();
      return { remuxed, engineLabel: "On-device" as const };
    };

    const runCloudPipeline = async () => {
      setActiveTarget("cloud");
      let cloudCompleted = false;
      const opfsStagePromise = info.hasVideo
        ? stageOriginalFileInOpfs(file, runId).catch(() => null)
        : Promise.resolve(null);
      const pushTokenPromise = ensurePushToken(
        new URL("./", window.location.href).href,
        lang
      ).catch(() => null);

      const wakePromise =
        plan.cloudProvider === "colab"
          ? wakeColab(colabUrl, colabAccessKey, { signal: controller.signal, runId }).then(
              (wk) => {
              setColabState({
                status: "ready",
                tunnelUrl: wk.tunnelUrl,
                sessionToken: wk.sessionToken,
                gpuTier: wk.gpuTier,
                gpuName: wk.gpuName,
                modelReady: wk.modelReady,
                activeJobs: wk.activeJobs,
                queueDepth: wk.queueDepth,
                idleTimeoutSec: wk.idleTimeoutSec,
                idleRemainingSec: wk.idleTimeoutSec,
                usageSummary: wk.usageSummary,
              });
              return wk;
            })
          : null;

      const extracted = await extractCompressedAudio(file, (pct, detail) => {
        setProgressPct(pct);
        setStageDetail(detail);
      });
      if (controller.signal.aborted) {
        await clearPendingCloudJob(await opfsStagePromise);
        throw new Error("Cancelled");
      }

      const pushToken = (await pushTokenPromise) || undefined;

      let cleanAudioBlob: Blob;
      let engineLabel: "Colab GPU" | "Cloud boost";

      if (plan.cloudProvider === "colab") {
        setStageDetail("Waking Colab GPU...");
        const wakeInfo = await wakePromise!;
        const colabRes = await submitAndAwaitColabJob({
          controllerUrl: colabUrl,
          accessKey: colabAccessKey,
          wakeInfo: {
            tunnelUrl: wakeInfo.tunnelUrl,
            sessionToken: wakeInfo.sessionToken,
          },
          audioBlob: extracted.audioBlob,
          filename: extracted.filename,
          preset,
          sfxGain,
          loudnorm,
          quality: qualityPref === "high" ? "studio" : "fast",
          title,
          pushToken,
          pushOrigin: typeof window !== "undefined" ? window.location.origin : undefined,
          runId,
          onJobCreated: (meta) => {
            const baseJob: PendingCloudJob = {
              provider: "colab",
              eventId: meta.jobId,
              spaceUrl: normalizeControllerUrl(colabUrl),
              jobId: meta.jobId,
              tunnelUrl: meta.tunnelUrl,
              sessionToken: meta.sessionToken,
              controllerUrl: normalizeControllerUrl(colabUrl),
              title,
              filename: file.name,
              mimeType: file.type || "video/mp4",
              hasVideo: info.hasVideo,
              durationSec: info.durationSec,
              preset,
              dualTrack,
              opfsFileName: null,
              createdAt: Date.now(),
            };
            savePendingCloudJob(baseJob);
            setPendingCloudJob(baseJob);
            logDiag("cloud_event_saved", {
              runId,
              provider: "colab",
              hasVideo: info.hasVideo,
              queuePos: meta.queuePosition,
            });
            void opfsStagePromise.then((opfsName) => {
              if (opfsName && !cloudCompleted) {
                const updated = { ...baseJob, opfsFileName: opfsName };
                savePendingCloudJob(updated);
                setPendingCloudJob(updated);
              }
            });
          },
          onProgress: (pct, detail) => {
            setProgressPct(pct);
            setStageDetail(detail);
          },
          signal: controller.signal,
        });
        cleanAudioBlob = colabRes.cleanBlob;
        engineLabel = "Colab GPU";
      } else {
        const hfRes = await separateOnHFSpace({
          spaceUrl: hfSpaceUrl,
          hfToken,
          audioBlob: extracted.audioBlob,
          filename: extracted.filename,
          preset: plan.hfPreset,
          sfxGain,
          loudnorm,
          restoreVoice: hasCloudBoost && restoreVoice,
          pushToken,
          durationSec: info.durationSec,
          onEventId: (eventId, meta) => {
            const baseJob: PendingCloudJob = {
              provider: "hf",
              eventId,
              spaceUrl: meta?.spaceUrl || normalizeSpaceUrl(hfSpaceUrl),
              title,
              filename: file.name,
              mimeType: file.type || "video/mp4",
              hasVideo: info.hasVideo,
              durationSec: info.durationSec,
              preset,
              dualTrack,
              opfsFileName: null,
              sessionHash: meta?.sessionHash,
              tokenIndex: meta?.tokenIndex ?? 0,
              createdAt: Date.now(),
            };
            savePendingCloudJob(baseJob);
            setPendingCloudJob(baseJob);
            logDiag("cloud_event_saved", {
              runId,
              provider: "hf",
              hasVideo: info.hasVideo,
              tokenIdx: meta?.tokenIndex ?? 0,
            });
            void opfsStagePromise.then((opfsName) => {
              if (opfsName && !cloudCompleted) {
                const updated = { ...baseJob, opfsFileName: opfsName };
                savePendingCloudJob(updated);
                setPendingCloudJob(updated);
              }
            });
          },
          onTokenRotate: (nextIndex, totalCount) => {
            logDiag("fallback", {
              runId,
              from: "hf_token",
              to: `hf_token_${nextIndex}`,
              total: totalCount,
            });
          },
          onProgress: (pct, detail) => {
            setProgressPct(pct);
            setStageDetail(detail);
          },
          signal: controller.signal,
        });

        const tokens = parseHfTokens(hfToken);
        const usedToken = tokens[hfRes.tokenIndexUsed ?? 0] ?? tokens[0];
        if (usedToken) {
          const spentSec =
            hfRes.reservedGpuSec ??
            estimateCloudQuotaSec(
              info.durationSec,
              plan.hfPreset,
              hasCloudBoost && restoreVoice,
              true
            );
          recordLocalQuotaUsage(usedToken, spentSec);
          void refreshCloudQuota();
        }
        cleanAudioBlob = hfRes.cleanBlob;
        engineLabel = "Cloud boost";
      }

      const remuxed = await remuxWithCleanM4a(
        file,
        cleanAudioBlob,
        title,
        (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        },
        { dualTrack, runId }
      );
      cloudCompleted = true;
      await clearPendingCloudJob(await opfsStagePromise);
      setPendingCloudJob(null);
      return { remuxed, engineLabel };
    };

    try {
      let outcome: {
        remuxed: RemuxResult;
        engineLabel: "On-device" | "Cloud boost" | "Colab GPU";
      };

      if (plan.target === "cloud") {
        try {
          outcome = await runCloudPipeline();
        } catch (cloudErr) {
          if (cloudErr instanceof Error && cloudErr.message === "Cancelled") {
            await clearPendingCloudJob();
            setPendingCloudJob(null);
            throw cloudErr;
          }
          if (isQuotaError(cloudErr)) {
            for (const tok of parseHfTokens(hfToken)) {
              markTokenQuotaExhausted(tok);
            }
            void refreshCloudQuota();
          }
          const isBackgroundNetworkInterrupt =
            processingPref === "cloud" &&
            !forceLocal &&
            !isTerminalCloudError(cloudErr) &&
            typeof document !== "undefined" &&
            document.visibilityState === "hidden";
          if (!isBackgroundNetworkInterrupt) {
            await clearPendingCloudJob();
            setPendingCloudJob(null);
          }
          if (processingPref === "auto" && !forceLocal) {
            logDiag("fallback", {
              runId,
              from: "cloud",
              to: "device",
              reason: cloudErr instanceof Error ? cloudErr.message : String(cloudErr),
            });
            setFallbackNotice(t.fallbackNotice);
            setProgressPct(8);
            outcome = await runDevicePipeline(plan.fallbackOfflineModel);
          } else {
            setCloudErrorCanRetryLocal(true);
            throw cloudErr;
          }
        }
      } else {
        outcome = await runDevicePipeline(plan.offlineModel);
      }

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      logDiag("job_done", { runId, elapsedSec, engine: outcome.engineLabel });
      const runSummary = getDiagRuns().find((r) => r.runId === runId);
      trackTelemetry("job_completed", {
        runId,
        target: runSummary?.target ?? plan.target,
        cloudProvider: runSummary?.cloudProvider ?? plan.cloudProvider ?? null,
        model:
          runSummary?.model ??
          (plan.target === "cloud" ? plan.hfPreset : plan.offlineModel),
        backend: runSummary?.backend ?? outcome.engineLabel,
        threads: runSummary?.threads ?? null,
        preset,
        quality: qualityPref,
        mediaType: outcome.remuxed.hasVideo ? "video" : "audio",
        container: info.container ?? null,
        sizeBytes: file.size,
        outputSizeBytes: outcome.remuxed.blob.size,
        durationSec: outcome.remuxed.durationSec,
        videoCodec: info.videoCodec ?? null,
        audioCodec: info.audioCodec ?? null,
        videoWidth: info.videoWidth ?? null,
        videoHeight: info.videoHeight ?? null,
        audioChannels: runSummary?.channels ?? info.audioChannels ?? null,
        audioSampleRate: info.audioSampleRate ?? null,
        elapsedMs: Math.round(elapsedSec * 1000),
        rtf:
          runSummary?.rtf ??
          (outcome.remuxed.durationSec > 0
            ? Number((elapsedSec / outcome.remuxed.durationSec).toFixed(2))
            : null),
        loadMs: runSummary?.loadMs ?? null,
        decodeMs: runSummary?.decodeMs ?? null,
        inferMs: runSummary?.inferMs ?? null,
        muxMs: runSummary?.muxMs ?? null,
        wakeMs: runSummary?.wakeMs ?? null,
        uploadMs: runSummary?.uploadMs ?? null,
        downloadMs: runSummary?.downloadMs ?? null,
        chunks: runSummary?.chunks ?? null,
        silentSkipped: runSummary?.silentSkipped ?? null,
        fallbacks: runSummary?.fallbacks ?? null,
      });
      // OPFS-backed File blobs can become unreadable (WebKit) once the temp file is removed or
      // when handed to <video>/share. Materialize into RAM (<= 256 MB) before persisting.
      const matMain = await materializeBlobForStorage(
        outcome.remuxed.blob,
        outcome.remuxed.mimeType
      );
      const finalBlob = matMain.blob;
      const materialized = matMain.materialized;
      try {
        const head = new Uint8Array(await finalBlob.slice(0, 12).arrayBuffer());
        const tail = new Uint8Array(await finalBlob.slice(Math.max(0, finalBlob.size - 8)).arrayBuffer());
        const brand = String.fromCharCode(head[4] ?? 0, head[5] ?? 0, head[6] ?? 0, head[7] ?? 0);
        logDiag("blob_probe", {
          runId,
          materialized,
          size: finalBlob.size,
          brand,
          headLen: head.length,
          tailLen: tail.length,
        });
      } catch (probeErr) {
        logDiag("blob_probe_failed", {
          runId,
          msg: probeErr instanceof Error ? probeErr.message : String(probeErr),
        });
      }

      const newItem: OfflineLibraryItem = {
        id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`,
        title,
        filename: outcome.remuxed.filename,
        mimeType: outcome.remuxed.mimeType,
        hasVideo: outcome.remuxed.hasVideo,
        sizeBytes: finalBlob.size,
        durationSec: outcome.remuxed.durationSec,
        engine: outcome.engineLabel,
        preset: preset === "speech_sfx" ? "Voice + SFX" : "Voice only",
        elapsedSec,
        createdAt: new Date().toISOString(),
        blob: finalBlob,
      };

      await saveLibraryItem(newItem);
      const persisted = await getLibraryItem(newItem.id).catch(() => null);
      if (materialized && persisted && persisted.blob.size > 0) {
        await outcome.remuxed.cleanupTemp?.();
      }
      try {
        localStorage.removeItem(LS_SAFE_LOW_RAM);
        localStorage.removeItem(LS_SAFE_LOW_RAM_VER);
      } catch {
        // Ignore
      }
      setSafeLowRam(false);
      setSafeLowRamNotice(false);
      await refreshLibrary();
      setProgressPct(100);
      setStageDetail("Done!");
      setLastProcessed({ itemId: newItem.id, originalFile: file });
      setPreviewAudio(null);
      setStagedClip(null);
      setPlayingItem(persisted && persisted.blob.size > 0 ? persisted : newItem);
      void notifyJobFinished(t.notifDoneTitle, t.notifDoneBody);
    } catch (err) {
      const runSummary = getDiagRuns().find((r) => r.runId === runId);
      if (!(err instanceof Error && err.message === "Cancelled")) {
        const msg = err instanceof Error ? err.message : String(err);
        logDiag("job_error", {
          runId,
          msg,
        });
        trackTelemetry("job_failed", {
          runId,
          target: runSummary?.target ?? plan.target,
          cloudProvider: runSummary?.cloudProvider ?? plan.cloudProvider ?? null,
          model:
            runSummary?.model ??
            (plan.target === "cloud" ? plan.hfPreset : plan.offlineModel),
          backend: runSummary?.backend ?? null,
          preset,
          quality: qualityPref,
          mediaType: info.hasVideo ? "video" : "audio",
          container: info.container ?? null,
          sizeBytes: file.size,
          durationSec: info.durationSec,
          elapsedMs: Math.round(performance.now() - t0),
          fallbacks: runSummary?.fallbacks ?? null,
          errorMsg: msg,
        });
        setErrorMsg(humanizeErrorMessage(err, lang));
        setPendingLocalCkpt(loadLocalCheckpoint());
      } else {
        logDiag("job_cancelled", { runId });
        trackTelemetry("job_cancelled", {
          runId,
          target: runSummary?.target ?? plan.target,
          model: runSummary?.model ?? null,
          elapsedMs: Math.round(performance.now() - t0),
        });
      }
    } finally {
      activeRunIdRef.current = null;
      void primeDiagnosticsEnv();
      try {
        localStorage.removeItem(LS_INFLIGHT_SEP);
      } catch {
        // Ignore
      }
      abortRef.current = null;
      setProcessing(false);
      setActiveTarget(null);
      setPendingLocalCkpt(loadLocalCheckpoint());
      await wakeLockRef.current?.release().catch(() => {});
      wakeLockRef.current = null;
    }
  };

  const handleResumeLocalCheckpoint = async () => {
    if (!pendingLocalCkpt || processing) return;
    const ckpt = pendingLocalCkpt;
    setErrorMsg(null);
    setSafeLowRamNotice(false);
    setCloudErrorCanRetryLocal(false);
    setFallbackNotice(null);
    setProcessing(true);
    const pctInit =
      ckpt.durationSec > 0
        ? Math.min(86, Math.max(18, Math.round(18 + (ckpt.resumeFromSec / ckpt.durationSec) * 70)))
        : 25;
    setProgressPct(pctInit);
    setElapsedLive(0);
    setStageDetail("Reading audio…");
    setActiveTarget("device");

    const controller = new AbortController();
    abortRef.current = controller;
    const t0 = performance.now();
    const runId = createDiagRunId();
    activeRunIdRef.current = runId;

    try {
      const origFile = await readCheckpointOriginalFile(ckpt);
      if (!origFile) {
        await clearLocalCheckpoint(ckpt);
        setPendingLocalCkpt(null);
        throw new Error("Original media for resume is no longer in offline storage.");
      }

      try {
        localStorage.setItem(LS_INFLIGHT_SEP, "1");
      } catch {
        // Ignore
      }

      const remuxed = await streamSeparateAndRemux({
        file: origFile,
        baseName: ckpt.title,
        model: "mrx",
        preset: ckpt.preset,
        sfxGain: ckpt.sfxGain,
        loudnorm: ckpt.loudnorm,
        dualTrack: ckpt.dualTrack,
        safeLowRam,
        enableCheckpoint: true,
        resumeCheckpoint: ckpt,
        runId,
        onProgress: (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        },
        signal: controller.signal,
      });

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const mat = await materializeBlobForStorage(remuxed.blob, remuxed.mimeType);
      const newItem: OfflineLibraryItem = {
        id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`,
        title: ckpt.title,
        filename: remuxed.filename,
        mimeType: remuxed.mimeType,
        hasVideo: remuxed.hasVideo,
        sizeBytes: mat.blob.size,
        durationSec: remuxed.durationSec,
        engine: "On-device",
        preset: ckpt.preset === "speech_sfx" ? "Voice + SFX" : "Voice only",
        elapsedSec,
        createdAt: new Date().toISOString(),
        blob: mat.blob,
      };
      await saveLibraryItem(newItem);
      const persisted = await getLibraryItem(newItem.id).catch(() => null);
      if (mat.materialized && persisted && persisted.blob.size > 0) {
        await remuxed.cleanupTemp?.();
      }
      try {
        localStorage.removeItem(LS_SAFE_LOW_RAM);
        localStorage.removeItem(LS_SAFE_LOW_RAM_VER);
      } catch {
        // Ignore
      }
      setSafeLowRam(false);
      setSafeLowRamNotice(false);
      setPendingLocalCkpt(null);
      await refreshLibrary();
      setProgressPct(100);
      setStageDetail("Done!");
      setPlayingItem(persisted && persisted.blob.size > 0 ? persisted : newItem);
      logDiag("ckpt_resume_done", { runId, elapsedSec });
      const ckptSummary = getDiagRuns().find((r) => r.runId === runId);
      trackTelemetry("job_completed", {
        runId,
        target: "device",
        model: ckptSummary?.model ?? "mrx",
        backend: ckptSummary?.backend ?? "On-device",
        preset: ckpt.preset,
        mediaType: remuxed.hasVideo ? "video" : "audio",
        sizeBytes: origFile.size,
        outputSizeBytes: remuxed.blob.size,
        durationSec: remuxed.durationSec,
        elapsedMs: Math.round(elapsedSec * 1000),
        rtf: ckptSummary?.rtf ?? null,
        resumed: true,
      });
      void notifyJobFinished(t.notifDoneTitle, t.notifDoneBody);
    } catch (err) {
      if (!(err instanceof Error && err.message === "Cancelled")) {
        const msg = err instanceof Error ? err.message : String(err);
        logDiag("ckpt_resume_error", {
          runId,
          msg,
        });
        trackTelemetry("job_failed", {
          runId,
          target: "device",
          model: "mrx",
          errorMsg: msg,
          resumed: true,
        });
        setErrorMsg(humanizeErrorMessage(err, lang));
      } else {
        trackTelemetry("job_cancelled", { runId, target: "device", resumed: true });
      }
    } finally {
      activeRunIdRef.current = null;
      void primeDiagnosticsEnv();
      try {
        localStorage.removeItem(LS_INFLIGHT_SEP);
      } catch {
        // Ignore
      }
      abortRef.current = null;
      setProcessing(false);
      setActiveTarget(null);
      setPendingLocalCkpt(loadLocalCheckpoint());
    }
  };

  const handleResumeCloudJob = async () => {
    if (!pendingCloudJob || processing) return;
    const job = pendingCloudJob;
    setErrorMsg(null);
    setSafeLowRamNotice(false);
    setCloudErrorCanRetryLocal(false);
    setFallbackNotice(null);
    setProcessing(true);
    setProgressPct(45);
    setElapsedLive(0);
    setStageDetail("Resuming cloud job…");
    setActiveTarget("cloud");

    const controller = new AbortController();
    abortRef.current = controller;
    const t0 = performance.now();
    const runId = createDiagRunId();
    activeRunIdRef.current = runId;
    logDiag("cloud_resume_start", {
      runId,
      hasVideo: job.hasVideo,
      hasOpfs: Boolean(job.opfsFileName),
    });

    try {
      let cleanBlob: Blob;
      let resumeEngineLabel: "Colab GPU" | "Cloud boost";

      if (job.provider === "colab" && job.jobId && job.tunnelUrl && job.sessionToken) {
        const colabRes = await resumeColabJob({
          jobId: job.jobId,
          tunnelUrl: job.tunnelUrl,
          sessionToken: job.sessionToken,
          runId,
          onProgress: (pct, detail) => {
            setProgressPct(pct);
            setStageDetail(detail);
          },
          signal: controller.signal,
        });
        cleanBlob = colabRes.cleanBlob;
        resumeEngineLabel = "Colab GPU";
      } else {
        const hfRes = await resumeHFSpaceJob({
          spaceUrl: job.spaceUrl,
          hfToken,
          eventId: job.eventId,
          preset: job.preset === "speech_only" ? "speech_only" : "speech_sfx",
          tokenIndex: job.tokenIndex,
          sessionHash: job.sessionHash,
          durationSec: job.durationSec,
          onProgress: (pct, detail) => {
            setProgressPct(pct);
            setStageDetail(detail);
          },
          signal: controller.signal,
        });

        const tokens = parseHfTokens(hfToken);
        const usedToken = tokens[hfRes.tokenIndexUsed ?? job.tokenIndex ?? 0] ?? tokens[0];
        if (usedToken) {
          const resumePreset: HFPresetQuota =
            job.preset === "speech_only" ? "speech_only" : "speech_sfx";
          const spentSec =
            hfRes.reservedGpuSec ??
            estimateCloudQuotaSec(job.durationSec, resumePreset, false, true);
          recordLocalQuotaUsage(usedToken, spentSec);
          void refreshCloudQuota();
        }
        cleanBlob = hfRes.cleanBlob;
        resumeEngineLabel = "Cloud boost";
      }

      const origFile = job.hasVideo ? await readPendingOriginalFile(job) : null;
      const remuxed: RemuxResult = origFile
        ? await remuxWithCleanM4a(
            origFile,
            cleanBlob,
            job.title,
            (pct, detail) => {
              setProgressPct(pct);
              setStageDetail(detail);
            },
            { dualTrack: job.dualTrack, runId }
          )
        : {
            blob: cleanBlob,
            filename: `${job.title} [clean].m4a`,
            mimeType: "audio/mp4",
            hasVideo: false,
            durationSec: job.durationSec,
          };

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const mat = await materializeBlobForStorage(remuxed.blob, remuxed.mimeType);
      const newItem: OfflineLibraryItem = {
        id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`,
        title: job.title,
        filename: remuxed.filename,
        mimeType: remuxed.mimeType,
        hasVideo: remuxed.hasVideo,
        sizeBytes: mat.blob.size,
        durationSec: remuxed.durationSec,
        engine: resumeEngineLabel,
        preset: job.preset === "speech_sfx" ? "Voice + SFX" : "Voice only",
        elapsedSec,
        createdAt: new Date().toISOString(),
        blob: mat.blob,
      };

      await saveLibraryItem(newItem);
      const persisted = await getLibraryItem(newItem.id).catch(() => null);
      if (mat.materialized && persisted && persisted.blob.size > 0) {
        await remuxed.cleanupTemp?.();
      }
      await clearPendingCloudJob(job.opfsFileName);
      setPendingCloudJob(null);
      await refreshLibrary();
      setProgressPct(100);
      setStageDetail("Done!");
      setPlayingItem(persisted && persisted.blob.size > 0 ? persisted : newItem);
      logDiag("cloud_resume_done", { runId, elapsedSec, remuxedVideo: remuxed.hasVideo });
      trackTelemetry("job_completed", {
        runId,
        target: "cloud",
        cloudProvider: job.provider ?? "hf",
        backend: resumeEngineLabel,
        preset: job.preset,
        mediaType: remuxed.hasVideo ? "video" : "audio",
        outputSizeBytes: remuxed.blob.size,
        durationSec: remuxed.durationSec,
        elapsedMs: Math.round(elapsedSec * 1000),
        resumed: true,
      });
      void notifyJobFinished(t.notifDoneTitle, t.notifDoneBody);
    } catch (err) {
      if (!(err instanceof Error && err.message === "Cancelled")) {
        const msg = err instanceof Error ? err.message : String(err);
        logDiag("cloud_resume_error", {
          runId,
          msg,
        });
        trackTelemetry("job_failed", {
          runId,
          target: "cloud",
          cloudProvider: job.provider ?? "hf",
          errorMsg: msg,
          resumed: true,
        });
        if (isQuotaError(err)) {
          const tok = parseHfTokens(hfToken)[job.tokenIndex ?? 0] ?? parseHfTokens(hfToken)[0];
          if (tok) markTokenQuotaExhausted(tok);
          void refreshCloudQuota();
        }
        if (isTerminalCloudError(err) || isColabTerminalError(err)) {
          await clearPendingCloudJob(job.opfsFileName);
          setPendingCloudJob(null);
        }
        setErrorMsg(humanizeErrorMessage(err, lang));
      }
    } finally {
      activeRunIdRef.current = null;
      void primeDiagnosticsEnv();
      abortRef.current = null;
      setProcessing(false);
      setActiveTarget(null);
    }
  };

  resumeCloudRef.current = handleResumeCloudJob;

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("resumeCloud") === "1") {
      params.delete("resumeCloud");
      const nextSearch = params.toString();
      const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
      window.history.replaceState(null, "", nextUrl);
      if (loadPendingCloudJob() && !processingRef.current) {
        void resumeCloudRef.current?.();
      }
    }

    if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
      const onSwMessage = (ev: MessageEvent) => {
        if (ev.data?.type === "resume_cloud_job" && loadPendingCloudJob() && !processingRef.current) {
          void resumeCloudRef.current?.();
        }
      };
      navigator.serviceWorker.addEventListener("message", onSwMessage);
      return () => navigator.serviceWorker.removeEventListener("message", onSwMessage);
    }
  }, []);

  const anyOfflineCached = Boolean(
    cacheStatus.spleeter ||
      cacheStatus.mdx ||
      cacheStatus.kim ||
      cacheStatus.mrx ||
      cacheStatus.tiger
  );
  const stageInfo = humanizeStageDetail(stageDetail, progressPct, lang);

  const etaSeconds =
    progressPct >= 26 && progressPct < 96 && elapsedLive >= 2
      ? Math.max(1, Math.round((elapsedLive / progressPct) * (100 - progressPct)))
      : null;

  const activeHfPreset: HFPresetQuota =
    preset === "speech_only"
      ? "speech_only"
      : qualityPref === "high"
        ? "speech_sfx"
        : "speech_sfx_turbo";

  const quotaCapacity = useMemo(() => {
    if (!quotaSummary) return null;
    return computeQuotaCapacity(
      quotaSummary.remainingSec,
      activeHfPreset,
      stagedClip?.info.durationSec,
      hasCloudBoost && restoreVoice
    );
  }, [quotaSummary, activeHfPreset, stagedClip?.info.durationSec, hasCloudBoost, restoreVoice]);

  const summaryParts: string[] = [];
  if (hasAnyCloud) {
    summaryParts.push(
      processingPref === "auto"
        ? t.summaryAuto
        : processingPref === "device"
          ? t.summaryDevice
          : t.summaryCloud
    );
  }
  summaryParts.push(qualityPref === "high" ? t.summaryHighQuality : t.summaryFast);
  if (loudnorm) summaryParts.push(t.summaryNormalize);
  if (dualTrack) summaryParts.push(t.summaryDualTrack);
  const optionsSummary = summaryParts.join(" · ");

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] pb-[calc(3rem+env(safe-area-inset-bottom))] text-[var(--ink-primary)]">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)]/92 backdrop-blur-md">
        <div className="mx-auto flex max-w-xl items-center justify-between px-4 py-3 pt-[calc(0.75rem+env(safe-area-inset-top))]">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--accent-soft)] text-[var(--accent)]">
              <VolumeX className="h-[18px] w-[18px]" />
            </div>
            <span
              dir="ltr"
              className="font-serif-editorial text-lg font-semibold tracking-tight text-[var(--ink-primary)]"
            >
              YT Clean
            </span>
          </div>

          <div className="flex items-center gap-2">
            {!isOnline ? (
              <button
                type="button"
                onClick={() => setSettingsOpen(true)}
                className="inline-flex min-h-[34px] items-center gap-1.5 rounded-full bg-[var(--bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--ink-secondary)]"
              >
                <WifiOff className="h-3.5 w-3.5" />
                <span>{t.offline}</span>
              </button>
            ) : (
              anyOfflineCached && (
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="inline-flex min-h-[34px] items-center gap-1.5 rounded-full bg-[var(--sage-soft)] px-2.5 py-1 text-xs font-medium text-[var(--sage-ink)]"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">{t.readyOffline}</span>
                  <span className="sm:hidden">{t.readyOfflineShort}</span>
                </button>
              )
            )}

            <button
              type="button"
              onClick={() => setLang((prev) => (prev === "ar" ? "en" : "ar"))}
              aria-label={t.switchLangAria}
              className="flex h-10 min-w-[44px] items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-2.5 text-xs font-semibold text-[var(--ink-primary)] transition hover:border-[var(--border-strong)]"
            >
              {t.switchLangLabel}
            </button>

            <button
              type="button"
              onClick={() => setThemePref(resolvedTheme === "dark" ? "light" : "dark")}
              aria-label={t.toggleThemeAria}
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] text-[var(--ink-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
            >
              {resolvedTheme === "dark" ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>

            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              aria-label={t.settingsAria}
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] text-[var(--ink-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]"
            >
              <Settings className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-xl space-y-6 px-4 pt-6 sm:pt-8">
        <section className="space-y-1.5 px-1">
          <h1 className="font-serif-editorial text-2xl font-semibold leading-snug tracking-tight text-[var(--ink-primary)] sm:text-[28px]">
            {t.headline}
          </h1>
          <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">{t.subtitle}</p>
        </section>

        {/* Main Workspace Card */}
        <section
          onDragOver={(e) => {
            e.preventDefault();
            if (!processing) setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped && !processing) {
              prewarmColab();
              void handleSelectFile(dropped);
            }
          }}
          className={`rounded-3xl border bg-[var(--bg-card)] p-5 shadow-[var(--shadow-card)] transition sm:p-6 ${
            dragOver
              ? "border-[var(--accent)] bg-[var(--accent-soft)]/40"
              : "border-[var(--border-hairline)]"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*,audio/*,.mp4,.mov,.m4a,.mp3,.wav,.webm"
            className="hidden"
            onChange={(e) => {
              const chosen = e.target.files?.[0];
              e.target.value = "";
              if (chosen) void handleSelectFile(chosen);
            }}
          />

          {safeLowRamNotice && !processing && (
            <div className="mb-3 space-y-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2.5 text-xs text-[var(--ink-secondary)]">
              <div className="flex items-center justify-between gap-2">
                <span>{t.safeLowRamNotice}</span>
                <button
                  type="button"
                  onClick={() => setSafeLowRamNotice(false)}
                  aria-label={t.closePlayerAria}
                  className="shrink-0 rounded-lg p-1 hover:bg-[var(--bg-hover)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleShareDiag}
                  className="inline-flex min-h-[32px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
                >
                  <Bug className="h-3 w-3 text-[var(--accent)]" />
                  <span>{t.diagShareCopy}</span>
                </button>
                <button
                  type="button"
                  onClick={handleSaveDiagTxt}
                  className="inline-flex min-h-[32px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
                >
                  <FileDown className="h-3 w-3 text-[var(--accent)]" />
                  <span>{t.diagSaveTxt}</span>
                </button>
                <button
                  type="button"
                  onClick={handleResetSafeLowRam}
                  className="inline-flex min-h-[32px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>{t.safeLowRamResetBtn}</span>
                </button>
                {diagNotice && (
                  <span className="text-[11px] font-medium text-[var(--sage-ink)]">
                    {diagNotice}
                  </span>
                )}
              </div>
            </div>
          )}

          {pendingLocalCkpt && !processing && (
            <div className="mb-3 space-y-2 rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-subtle)] px-3.5 py-3 text-xs">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="font-semibold text-[var(--ink-primary)]">
                    {t.pendingLocalTitle(
                      pendingLocalCkpt.durationSec > 0
                        ? Math.min(
                            99,
                            Math.max(
                              1,
                              Math.round(
                                (pendingLocalCkpt.resumeFromSec /
                                  pendingLocalCkpt.durationSec) *
                                  100
                              )
                            )
                          )
                        : 50
                    )}
                  </p>
                  <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                    {t.pendingLocalDesc}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    void clearLocalCheckpoint(pendingLocalCkpt);
                    setPendingLocalCkpt(null);
                  }}
                  aria-label={t.pendingCloudDismissBtn}
                  className="shrink-0 rounded-lg p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void handleResumeLocalCheckpoint()}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>{t.pendingLocalResumeBtn}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    void clearLocalCheckpoint(pendingLocalCkpt);
                    setPendingLocalCkpt(null);
                  }}
                  className="inline-flex min-h-[36px] items-center rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)]"
                >
                  {t.pendingCloudDismissBtn}
                </button>
              </div>
            </div>
          )}

          {pendingCloudJob && !processing && (
            <div className="mb-3 space-y-2 rounded-2xl border border-[var(--accent)]/30 bg-[var(--accent-soft)]/50 px-3.5 py-3 text-xs">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="font-semibold text-[var(--ink-primary)]">
                    {t.pendingCloudTitle}
                  </p>
                  <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                    {t.pendingCloudDesc}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    void clearPendingCloudJob(pendingCloudJob.opfsFileName);
                    setPendingCloudJob(null);
                  }}
                  aria-label={t.pendingCloudDismissBtn}
                  className="shrink-0 rounded-lg p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void handleResumeCloudJob()}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>{t.pendingCloudResumeBtn}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    void clearPendingCloudJob(pendingCloudJob.opfsFileName);
                    setPendingCloudJob(null);
                  }}
                  className="inline-flex min-h-[36px] items-center rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)]"
                >
                  {t.pendingCloudDismissBtn}
                </button>
              </div>
            </div>
          )}

          {processing ? (
            /* Active Processing */
            <div className="space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-[var(--ink-primary)]">
                    {stagedClip?.title || t.yourClip}
                  </p>
                  <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
                    {preset === "speech_sfx" ? t.voiceAndSfx : t.voiceOnly}
                  </p>
                </div>
                <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)]">
                  {activeTarget === "cloud" ? (
                    <>
                      <Cloud className="h-3 w-3 text-[var(--accent)]" />
                      {t.cloudBoost}
                    </>
                  ) : (
                    <>
                      <Cpu className="h-3 w-3 text-[var(--accent)]" />
                      {t.onYourPhone}
                    </>
                  )}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 pt-1">
                {(
                  [
                    { num: 1, label: t.stepRead },
                    { num: 2, label: t.stepRemove },
                    { num: 3, label: t.stepSave },
                  ] as const
                ).map((s) => {
                  const done = stageInfo.step > s.num;
                  const active = stageInfo.step === s.num;
                  return (
                    <div key={s.num} className="flex items-center gap-1.5">
                      <span
                        className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold transition ${
                          done
                            ? "bg-[var(--sage-soft)] text-[var(--sage-ink)]"
                            : active
                              ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                              : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                        }`}
                      >
                        {done ? <Check className="h-3 w-3" /> : s.num}
                      </span>
                      <span
                        className={`truncate text-xs ${
                          active
                            ? "font-semibold text-[var(--ink-primary)]"
                            : done
                              ? "font-medium text-[var(--sage-ink)]"
                              : "text-[var(--ink-muted)]"
                        }`}
                      >
                        {s.label}
                      </span>
                    </div>
                  );
                })}
              </div>

              <div className="space-y-2">
                <div className="h-2 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                    style={{ width: `${Math.max(4, progressPct)}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[var(--ink-primary)]">{stageInfo.label}</span>
                  <span className="tabular-nums text-[var(--ink-secondary)]">
                    {Math.round(progressPct)}% ·{" "}
                    {etaSeconds !== null
                      ? t.etaLeft(etaSeconds)
                      : t.elapsedSec(Math.round(elapsedLive))}
                  </span>
                </div>
              </div>

              {fallbackNotice && (
                <div className="rounded-xl bg-[var(--bg-subtle)] px-3 py-2 text-xs text-[var(--ink-secondary)]">
                  {fallbackNotice}
                </div>
              )}

              <p className="text-[11px] text-[var(--ink-muted)]">
                {activeTarget === "cloud" ? t.activeCloudLeaveHint : t.activeKeepOpenHint}
              </p>

              <div className="flex justify-end border-t border-[var(--border-hairline)] pt-3">
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
                >
                  <XCircle className="h-3.5 w-3.5" />
                  {t.cancel}
                </button>
              </div>
            </div>
          ) : (
            /* Pick File or Staged Clip */
            <div className="space-y-4">
              {hasColabController && isOnline && processingPref !== "device" && (
                <div className="flex items-center justify-between gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3.5 py-2 text-xs">
                  <div className="flex min-w-0 items-center gap-2">
                    {colabState.status === "waking" ? (
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent)]" />
                    ) : colabState.status === "ready" ? (
                      <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-500" />
                    ) : (
                      <Zap className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                    )}
                    <span className="truncate font-medium text-[var(--ink-primary)]">
                      {colabState.status === "waking"
                        ? t.colabPillWaking
                        : colabState.status === "ready"
                          ? t.colabPillReady(colabState.gpuTier || colabState.gpuName || "L4")
                          : colabState.status === "error"
                            ? t.colabPillError
                            : t.colabPillSleeping}
                    </span>
                    {colabState.status === "ready" && (colabState.queueDepth ?? 0) > 0 && (
                      <span className="rounded-md bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-secondary)]">
                        {t.colabPillQueue((colabState.queueDepth ?? 0) + 1)}
                      </span>
                    )}
                  </div>
                  {(colabState.status === "sleeping" || colabState.status === "error") && (
                    <button
                      type="button"
                      onClick={() => prewarmColab()}
                      className="shrink-0 rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
                    >
                      {t.colabPrewarmBtn}
                    </button>
                  )}
                </div>
              )}

              {!hasColabController && hasCloudBoost && isOnline && quotaSummary && quotaCapacity && (
                <div className="space-y-1.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3.5 py-2.5 text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-medium text-[var(--ink-primary)]">
                      <Cloud className="h-3.5 w-3.5 text-[var(--accent)]" />
                      <span>{t.cloudQuotaLabel}</span>
                      {quotaSummary.accountsCount > 1 && (
                        <span className="rounded-md bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)]">
                          {t.cloudQuotaAccounts(quotaSummary.accountsCount)}
                        </span>
                      )}
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="tabular-nums text-[var(--ink-secondary)]">
                        {quotaSummary.remainingSec > 0
                          ? quotaCapacity.estCurrentClipRuns !== null
                            ? t.cloudQuotaClipRuns(
                                formatGpuSecondsShort(quotaSummary.remainingSec, lang),
                                quotaCapacity.estCurrentClipRuns,
                                quotaCapacity.totalVideoMin
                              )
                            : t.cloudQuotaSummary(
                                formatGpuSecondsShort(quotaSummary.remainingSec, lang),
                                quotaCapacity.estVideos5Min,
                                quotaCapacity.totalVideoMin
                              )
                          : t.cloudQuotaEmpty(formatResetCountdown(quotaSummary.resetsAt, lang))}
                        {quotaSummary.source === "estimated" && ` (${t.cloudQuotaEstTag})`}
                      </span>
                      <button
                        type="button"
                        onClick={() => void refreshCloudQuota()}
                        disabled={quotaLoading}
                        aria-label={t.cloudQuotaRefreshAria}
                        className="rounded-md p-0.5 text-[var(--ink-muted)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)] disabled:opacity-50"
                      >
                        <RotateCcw className={`h-3 w-3 ${quotaLoading ? "animate-spin" : ""}`} />
                      </button>
                    </div>
                  </div>
                  <div className="h-1 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <div
                      className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                      style={{
                        width: `${
                          quotaSummary.totalBaseSec > 0
                            ? Math.min(
                                100,
                                Math.max(
                                  0,
                                  Math.round(
                                    (quotaSummary.remainingSec / quotaSummary.totalBaseSec) * 100
                                  )
                                )
                              )
                            : 0
                        }%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {stagedClip ? (
                <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-soft)] text-[var(--accent)]">
                        {stagedClip.info.hasVideo ? (
                          <Film className="h-5 w-5" />
                        ) : (
                          <Music className="h-5 w-5" />
                        )}
                      </div>
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-[var(--ink-primary)]">
                          {stagedClip.title}
                        </p>
                        <p className="mt-0.5 text-xs text-[var(--ink-secondary)] tabular-nums">
                          {formatDuration(stagedClip.info.durationSec) || t.audioOrVideo} ·{" "}
                          {formatBytes(stagedClip.file.size, lang)}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        prewarmColab();
                        fileInputRef.current?.click();
                      }}
                      className="shrink-0 rounded-lg px-2.5 py-1.5 text-xs font-medium text-[var(--accent)] transition hover:bg-[var(--accent-soft)]"
                    >
                      {t.change}
                    </button>
                  </div>

                  {stagedPlan && (
                    <div className="mt-3 flex items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2.5 text-xs">
                      <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                        {stagedPlan.target === "cloud" ? (
                          <Cloud className="h-3.5 w-3.5 text-[var(--accent)]" />
                        ) : (
                          <Cpu className="h-3.5 w-3.5 text-[var(--accent)]" />
                        )}
                        <span>{stagedPlan.summaryNote}</span>
                      </span>
                      {stagedClip.info.durationSec > 0 && !stagedPlan.blockedOffline && (
                        <span className="tabular-nums text-[var(--ink-muted)]">
                          {t.estSec(stagedPlan.estimatedSec)}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              ) : (
                <button
                  type="button"
                  disabled={inspectingFile}
                  onClick={() => {
                    prewarmColab();
                    fileInputRef.current?.click();
                  }}
                  className="inline-flex min-h-[54px] w-full items-center justify-center gap-2.5 rounded-2xl bg-[var(--accent)] px-5 py-3.5 text-base font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)] active:scale-[0.99] disabled:opacity-60"
                >
                  {inspectingFile ? (
                    <>
                      <Loader2 className="h-5 w-5 animate-spin" />
                      {t.checkingVideo}
                    </>
                  ) : (
                    <>
                      <Upload className="h-5 w-5" />
                      {t.chooseFile}
                    </>
                  )}
                </button>
              )}

              {/* Simple Preset Switcher */}
              <div className="grid grid-cols-2 gap-1.5 rounded-2xl bg-[var(--bg-subtle)] p-1">
                <button
                  type="button"
                  onClick={() => changePreset("speech_sfx")}
                  className={`min-h-[42px] rounded-xl px-3 text-xs font-semibold transition ${
                    preset === "speech_sfx"
                      ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {t.voiceAndSfx}
                </button>
                <button
                  type="button"
                  onClick={() => changePreset("speech_only")}
                  className={`min-h-[42px] rounded-xl px-3 text-xs font-semibold transition ${
                    preset === "speech_only"
                      ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {t.voiceOnly}
                </button>
              </div>

              {/* Self-Explanatory Options Drawer */}
              <div className="border-t border-[var(--border-hairline)] pt-3">
                <button
                  type="button"
                  onClick={() => setOptionsOpen((v) => !v)}
                  aria-expanded={optionsOpen}
                  className="flex min-h-[36px] w-full items-center justify-between gap-2 text-start text-xs transition"
                >
                  <span className="inline-flex items-center gap-1.5 font-medium text-[var(--ink-primary)]">
                    <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
                    {t.options}
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                    <span className="truncate">{optionsSummary}</span>
                    <ChevronDown
                      className={`h-4 w-4 shrink-0 transition-transform ${
                        optionsOpen ? "rotate-180" : ""
                      }`}
                    />
                  </span>
                </button>

                {optionsOpen && (
                  <div className="mt-3 space-y-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
                    {/* Processing Location — ONLY visible when Colab or HF is configured */}
                    {hasAnyCloud && (
                      <div className="space-y-2">
                        <p className="text-xs font-medium text-[var(--ink-primary)]">
                          {t.whereToProcess}
                        </p>
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                          {(
                            [
                              { id: "auto" as const, title: t.autoTitle, desc: t.autoDesc },
                              { id: "device" as const, title: t.deviceTitle, desc: t.deviceDesc },
                              { id: "cloud" as const, title: t.cloudTitle, desc: t.cloudDesc },
                            ] as const
                          ).map((opt) => (
                            <button
                              key={opt.id}
                              type="button"
                              onClick={() => setProcessingPref(opt.id)}
                              className={`rounded-xl border px-3 py-2 text-start transition ${
                                processingPref === opt.id
                                  ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                                  : "border-[var(--border-hairline)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]"
                              }`}
                            >
                              <p className="text-xs font-semibold text-[var(--ink-primary)]">
                                {opt.title}
                              </p>
                              <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                                {opt.desc}
                              </p>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Quality & Speed (with live time estimate when a clip is staged) */}
                    <div className="space-y-2">
                      <p className="text-xs font-medium text-[var(--ink-primary)]">{t.quality}</p>
                      <div className="grid grid-cols-2 gap-2">
                        <button
                          type="button"
                          onClick={() => setQualityPref("balanced")}
                          className={`rounded-xl border px-3 py-2 text-start transition ${
                            qualityPref === "balanced"
                              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                              : "border-[var(--border-hairline)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-xs font-semibold text-[var(--ink-primary)]">
                              {t.fastTitle}
                            </span>
                            {fastQualityEstSec !== null && (
                              <span className="tabular-nums text-[11px] font-medium text-[var(--accent)]">
                                {t.estSec(fastQualityEstSec)}
                              </span>
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                            {t.fastDesc}
                          </p>
                        </button>
                        <button
                          type="button"
                          onClick={() => setQualityPref("high")}
                          className={`rounded-xl border px-3 py-2 text-start transition ${
                            qualityPref === "high"
                              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                              : "border-[var(--border-hairline)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-xs font-semibold text-[var(--ink-primary)]">
                              {t.bestTitle}
                            </span>
                            {bestQualityEstSec !== null && (
                              <span className="tabular-nums text-[11px] font-medium text-[var(--accent)]">
                                {t.estSec(bestQualityEstSec)}
                              </span>
                            )}
                          </div>
                          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                            {cacheStatus.webgpu ? t.bestDesc : t.bestDescCpu}
                          </p>
                        </button>
                      </div>
                    </div>

                    {/* SFX level */}
                    {preset === "speech_sfx" && (
                      <div className="space-y-2">
                        <p className="text-xs font-medium text-[var(--ink-primary)]">
                          {t.sfxLevel}
                        </p>
                        <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-[var(--bg-subtle)] p-1">
                          {(
                            [
                              { id: "subtle" as const, label: t.sfxLow },
                              { id: "natural" as const, label: t.sfxNormal },
                              { id: "louder" as const, label: t.sfxHigh },
                            ] as const
                          ).map((lvl) => (
                            <button
                              key={lvl.id}
                              type="button"
                              onClick={() => setSfxLevel(lvl.id)}
                              className={`min-h-[34px] rounded-lg text-xs font-medium transition ${
                                sfxLevel === lvl.id
                                  ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                              }`}
                            >
                              {lvl.label}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Normalize volume */}
                    <label className="flex cursor-pointer items-center justify-between gap-3 pt-1">
                      <div>
                        <p className="text-xs font-medium text-[var(--ink-primary)]">
                          {t.evenVolume}
                        </p>
                        <p className="text-[11px] text-[var(--ink-secondary)]">
                          {t.evenVolumeDesc}
                        </p>
                      </div>
                      <input
                        type="checkbox"
                        checked={loudnorm}
                        onChange={(e) => setLoudnorm(e.target.checked)}
                        className="h-4 w-4 accent-[var(--accent)]"
                      />
                    </label>

                    {/* Dual-track MP4 */}
                    <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
                      <div>
                        <p className="text-xs font-medium text-[var(--ink-primary)]">
                          {t.dualTrackLabel}
                        </p>
                        <p className="text-[11px] text-[var(--ink-secondary)]">
                          {t.dualTrackDesc}
                        </p>
                      </div>
                      <input
                        type="checkbox"
                        checked={dualTrack}
                        onChange={(e) => setDualTrack(e.target.checked)}
                        className="h-4 w-4 accent-[var(--accent)]"
                      />
                    </label>

                    {/* Restore voice clarity — ONLY visible when HF token + Space URL are saved */}
                    {hasCloudBoost && (
                      <label className="flex cursor-pointer items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
                        <div>
                          <p className="text-xs font-medium text-[var(--ink-primary)]">
                            {t.restoreVoiceLabel}
                          </p>
                          <p className="text-[11px] text-[var(--ink-secondary)]">
                            {t.restoreVoiceDesc}
                          </p>
                        </div>
                        <input
                          type="checkbox"
                          checked={restoreVoice}
                          onChange={(e) => setRestoreVoice(e.target.checked)}
                          className="h-4 w-4 accent-[var(--accent)]"
                        />
                      </label>
                    )}
                  </div>
                )}
              </div>

              {previewAudio && stagedClip && (
                <div className="space-y-2.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex rounded-xl bg-[var(--bg-subtle)] p-0.5">
                      <button
                        type="button"
                        onClick={() => setPreviewMode("clean")}
                        className={`min-h-[30px] rounded-lg px-2.5 text-[11px] font-semibold transition ${
                          previewMode === "clean"
                            ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                            : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        {t.musicRemoved}
                      </button>
                      <button
                        type="button"
                        onClick={() => setPreviewMode("original")}
                        className={`min-h-[30px] rounded-lg px-2.5 text-[11px] font-semibold transition ${
                          previewMode === "original"
                            ? "bg-[var(--btn-dark)] text-[var(--btn-dark-ink)]"
                            : "text-[var(--ink-secondary)]"
                        }`}
                      >
                        {t.original}
                      </button>
                    </div>
                    <span className="text-[11px] text-[var(--ink-muted)]">{t.previewReady}</span>
                    <button
                      type="button"
                      onClick={() => setPreviewAudio(null)}
                      aria-label={t.closePlayerAria}
                      className="rounded-lg p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)]"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <audio
                    src={previewMode === "clean" ? previewAudio.cleanUrl : previewAudio.origUrl}
                    controls
                    className="h-9 w-full"
                  />
                </div>
              )}

              {stagedClip && (
                <div className="space-y-2.5">
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      disabled={previewLoading || Boolean(stagedPlan?.blockedOffline)}
                      onClick={() => {
                        trackTelemetry("job_started", {
                          target: "live",
                          model: preset === "speech_only" ? "spleeter" : "mrx",
                          preset,
                          mediaType: stagedClip.info.hasVideo ? "video" : "audio",
                          container: stagedClip.info.container ?? null,
                          sizeBytes: stagedClip.file.size,
                          durationSec: stagedClip.info.durationSec,
                        });
                        setLiveWatchOpen(true);
                      }}
                      className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2.5 text-xs font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)] disabled:opacity-50"
                    >
                      <Radio className="h-3.5 w-3.5 text-[var(--accent)]" />
                      <span>{t.watchLiveClean}</span>
                    </button>
                    {stagedClip.info.durationSec > 20 && (
                      <button
                        type="button"
                        disabled={previewLoading || Boolean(stagedPlan?.blockedOffline)}
                        onClick={() => void handleQuickPreview()}
                        className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2.5 text-xs font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)] disabled:opacity-50"
                      >
                        {previewLoading ? (
                          <>
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            <span>{t.previewing}</span>
                          </>
                        ) : (
                          <>
                            <Play className="h-3.5 w-3.5 fill-current" />
                            <span>{t.preview10s}</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>
                  <button
                    type="button"
                    disabled={Boolean(stagedPlan?.blockedOffline) || previewLoading}
                    onClick={() => void startProcessing(false)}
                    className="inline-flex min-h-[52px] w-full items-center justify-center rounded-2xl bg-[var(--accent)] px-5 py-3.5 text-base font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)] active:scale-[0.99] disabled:opacity-50"
                  >
                    {t.removeMusic}
                  </button>
                </div>
              )}
            </div>
          )}

          {errorMsg && (
            <div className="mt-4 space-y-2.5 rounded-2xl border border-[var(--error-border)] bg-[var(--error-soft)] p-3.5 text-start text-xs text-[var(--error-ink)]">
              <p className="leading-relaxed">{errorMsg}</p>
              <div className="flex flex-wrap items-center gap-2">
                {cloudErrorCanRetryLocal && stagedClip && (
                  <button
                    type="button"
                    onClick={() => void startProcessing(true)}
                    className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-semibold text-[var(--ink-primary)] shadow-xs"
                  >
                    <Cpu className="h-3.5 w-3.5 text-[var(--accent)]" />
                    {t.runLocalInstead}
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleShareDiag}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
                >
                  <Copy className="h-3.5 w-3.5 text-[var(--accent)]" />
                  <span>{t.diagShareCopy}</span>
                </button>
                <button
                  type="button"
                  onClick={handleSaveDiagTxt}
                  className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
                >
                  <FileDown className="h-3.5 w-3.5 text-[var(--accent)]" />
                  <span>{t.diagSaveTxt}</span>
                </button>
                {diagNotice && (
                  <span className="text-[11px] font-medium text-[var(--ink-primary)]">
                    {diagNotice}
                  </span>
                )}
              </div>
            </div>
          )}
        </section>

        {/* Saved Files */}
        <section className="space-y-3">
          <div className="flex items-center justify-between px-1">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
              {t.savedVideosTitle(libraryItems.length)}
            </h2>
          </div>
          <OfflineLibrary
            items={libraryItems}
            lang={lang}
            onPlay={(it) => setPlayingItem(it)}
            onDelete={(id) => {
              void deleteLibraryItem(id).then(() => refreshLibrary());
            }}
            onRename={(id, newTitle) => {
              void renameLibraryItem(id, newTitle).then(() => refreshLibrary());
            }}
          />
        </section>
      </main>

      <Suspense fallback={null}>
        {liveWatchOpen && (
          <LiveWatchModal
            open={liveWatchOpen}
            file={stagedClip?.file ?? null}
            title={stagedClip?.title ?? t.yourClip}
            hasVideo={Boolean(stagedClip?.info.hasVideo)}
            durationSec={stagedClip?.info.durationSec ?? 0}
            preset={preset}
            sfxGain={SFX_GAIN_MAP[sfxLevel]}
            loudnorm={loudnorm}
            lang={lang}
            onClose={() => setLiveWatchOpen(false)}
            onSaveCleanCopy={() => {
              setLiveWatchOpen(false);
              void startProcessing(false);
            }}
          />
        )}

        {playingItem && (
          <PlayerModal
            item={playingItem}
            originalFile={
              lastProcessed && playingItem && lastProcessed.itemId === playingItem.id
                ? lastProcessed.originalFile
                : null
            }
            lang={lang}
            onClose={() => setPlayingItem(null)}
            onCleanAnother={() => {
              setPlayingItem(null);
              fileInputRef.current?.click();
            }}
          />
        )}

        {settingsOpen && (
          <SettingsModal
            open={settingsOpen}
            onClose={() => setSettingsOpen(false)}
            colabUrl={colabUrl}
            colabKey={colabAccessKey}
            colabState={colabState}
            onSaveColab={handleSaveColab}
            onColabStateChange={setColabState}
            hfSpaceUrl={hfSpaceUrl}
            hfToken={hfToken}
            onSaveHf={handleSaveHf}
            cacheStatus={cacheStatus}
            onPrefetchModel={handlePrefetch}
            prefetchState={prefetchState}
            prefetchError={prefetchError}
            storageSummary={storageSummary}
            onClearLibrary={async () => {
              await clearLibrary();
              await refreshLibrary();
            }}
            themePref={themePref}
            onChangeTheme={setThemePref}
            lang={lang}
            onChangeLang={setLang}
            isOnline={isOnline}
            lastError={errorMsg}
            safeLowRam={safeLowRam}
            onResetSafeLowRam={handleResetSafeLowRam}
            quotaSummary={quotaSummary}
            quotaLoading={quotaLoading}
            onRefreshQuota={() => void refreshCloudQuota()}
            activeHfPreset={activeHfPreset}
            telemetryEnabled={telemetryEnabled}
            onChangeTelemetry={handleChangeTelemetry}
            appVersion={appVersion}
            appBuildId={appBuildId}
          />
        )}
      </Suspense>
    </div>
  );
}
