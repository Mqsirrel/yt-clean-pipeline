import { Suspense, lazy, useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ColabStatusBar } from "./components/ColabStatusBar.tsx";
import { DropzoneCard, type StagedClip } from "./components/DropzoneCard.tsx";
import { OfflineLibrary } from "./components/OfflineLibrary.tsx";
import { OptionsDrawer } from "./components/OptionsDrawer.tsx";
import { PresetCards } from "./components/PresetCards.tsx";
import { ProcessingCard } from "./components/ProcessingCard.tsx";
import { SnowOverlay } from "./components/SnowOverlay.tsx";
import { StagedActionBar } from "./components/StagedActionBar.tsx";
import { StudioHeader } from "./components/StudioHeader.tsx";
import { StudioHeroBand } from "./components/StudioHeroBand.tsx";
import {
  CloudQuotaBanner,
  WorkspaceErrorBanner,
  WorkspaceTopNotices,
} from "./components/WorkspaceNotices.tsx";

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
  wakeColab,
  type ColabControllerStatus,
} from "./lib/colabClient.ts";
import { useColabDirect } from "./lib/useColabDirect.ts";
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
  fetchPoolQuota,
  markTokenQuotaExhausted,
  parseHfTokens,
  type HFPresetQuota,
  type PoolQuotaSummary,
} from "./lib/hfQuota.ts";
import {
  isQuotaError,
  isTerminalCloudError,
  normalizeSpaceUrl,
} from "./lib/hfSpace.ts";
import { initialJobState, jobReducer } from "./lib/jobMachine.ts";
import {
  clearLocalCheckpoint,
  loadLocalCheckpoint,
  type LocalCheckpoint,
} from "./lib/localCheckpoint.ts";
import { ensurePushToken, notifyJobFinished } from "./lib/notifications.ts";
import {
  clearPendingCloudJob,
  loadPendingCloudJob,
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
  compactAudioForCloudUpload,
  decodeAudioToPcm,
  extractCompressedAudio,
  inspectMediaFile,
  isMobileOrIos,
} from "./lib/media.ts";
import { checkOfflineCacheStatus, prefetchOfflineBundle } from "./lib/offlineCache.ts";
import { offlineClient } from "./lib/offlineClient.ts";
import { gcBootOrphanOpfsTempFiles } from "./lib/opfsClient.ts";
import {
  clearLibrary,
  deleteLibraryItem,
  listLibraryItems,
  renameLibraryItem,
  type OfflineLibraryItem,
} from "./lib/offlineLibrary.ts";
import { resumeColabPendingJob, runColabJob } from "./lib/providers/colabProvider.ts";
import { resumeDeviceCheckpointJob, runDeviceJob } from "./lib/providers/deviceProvider.ts";
import { persistCleanedResult } from "./lib/providers/finalize.ts";
import { resumeHfPendingJob, runHfJob } from "./lib/providers/hfProvider.ts";
import type { ProviderOutcome } from "./lib/providers/types.ts";
import {
  LS_INFLIGHT_SEP,
  SFX_GAIN_MAP,
  clearSafeLowRamState,
  humanizeErrorMessage,
  humanizeStageDetail,
  markSeparationGracefulExit,
  pickRecommendedOfflineModel,
  resolveProcessingPlan,
  resolveSafeLowRamBootState,
  type AudioPreset,
} from "./lib/smartRouter.ts";
import { useCleanOptions } from "./lib/useCleanOptions.ts";
import { useTheme } from "./lib/useTheme.ts";
import type { CacheCheckResult, OfflineModelId } from "./workers/separator.worker.ts";

const LS_COLAB_URL = "ytclean_colab_controller_url";
const LS_COLAB_KEY = "ytclean_colab_access_key";
const LS_HF_URL = "ytclean_hf_space_url";
const LS_HF_TOKEN = "ytclean_hf_token";

export default function App() {
  const [lang, setLang] = useState<Language>(() => detectInitialLanguage());
  const t = MESSAGES[lang];

  const {
    preset,
    setPreset,
    processingPref,
    setProcessingPref,
    qualityPref,
    setQualityPref,
    sfxLevel,
    setSfxLevel,
    loudnorm,
    setLoudnorm,
    vadGate,
    setVadGate,
    dualTrack,
    setDualTrack,
    restoreVoice,
    setRestoreVoice,
    smartBypass,
    setSmartBypass,
    voicePolish,
    setVoicePolish,
    desktopRoformer,
    setDesktopRoformer,
  } = useCleanOptions();
  const [initialBootRam] = useState(() =>
    resolveSafeLowRamBootState(
      undefined,
      typeof __APP_VERSION__ !== "undefined" ? __APP_VERSION__ : undefined
    )
  );
  const [safeLowRam, setSafeLowRam] = useState<boolean>(initialBootRam.safeLowRam);
  const [safeLowRamNotice, setSafeLowRamNotice] = useState<boolean>(initialBootRam.showNotice);
  const [liveWatchOpen, setLiveWatchOpen] = useState(false);
  const {
    themePref,
    setThemePref,
    resolvedTheme,
    snowEnabled,
    setSnowEnabled,
    toggleTheme,
    toggleSnow,
  } = useTheme();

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
  };

  const hasColabController = Boolean(colabUrl.trim() && colabAccessKey.trim());
  const hasCloudBoost = Boolean(hfSpaceUrl.trim() && hfToken.trim());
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

  const [jobState, dispatchJob] = useReducer(jobReducer, initialJobState);
  const {
    processing,
    activeTarget,
    progressPct,
    stageDetail,
    elapsedLive,
    fallbackNotice,
    errorMsg,
    cloudErrorCanRetryLocal,
  } = jobState;

  const colabDirect = useColabDirect({
    isOnline,
    processing,
    hasColabController,
    setColabState,
    formatConnectedToast: t.colabAutoConnectedToast,
    onDeepLinkError: (msg) => dispatchJob({ type: "SET_ERROR", errorMsg: msg }),
  });
  const hasColabDirect = colabDirect.hasColabDirect;
  const hasAnyCloud = hasColabDirect || colabDirect.hasColabPair || hasColabController || hasCloudBoost;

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
    if (!isOnline || hasColabDirect) return;
    if (hasColabController) {
      void refreshColabStatus();
    } else if (!colabDirect.hasColabPair) {
      setColabState({ status: "sleeping" });
    }
  }, [hasColabDirect, colabDirect.hasColabPair, hasColabController, isOnline, refreshColabStatus]);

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
    void gcBootOrphanOpfsTempFiles([pendingCloudJob?.opfsFileName, pendingLocalCkpt?.origOpfsFileName, pendingLocalCkpt?.pcmOpfsFileName]);
    logDiag("app_boot", { safeLowRam, hasPendingCloud: Boolean(pendingCloudJob) });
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

  useEffect(() => {
    const onPageHide = () => {
      if (processingRef.current) {
        markSeparationGracefulExit();
      }
    };
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, []);

  const handleResetSafeLowRam = useCallback(() => {
    clearSafeLowRamState();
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
    if (!processing) return;
    const start = Date.now();
    const timer = setInterval(() => {
      dispatchJob({ type: "TICK_ELAPSED", elapsedSec: (Date.now() - start) / 1000 });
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
    dispatchJob({ type: "CLEAR_NOTICES" });
    setSafeLowRamNotice(false);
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
      dispatchJob({ type: "SET_ERROR", errorMsg: humanizeErrorMessage(err, lang) });
    } finally {
      setInspectingFile(false);
    }
  };

  const handleQuickPreview = async () => {
    if (!stagedClip || processing || previewLoading) return;
    dispatchJob({ type: "SET_ERROR", errorMsg: null });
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
        safeLowRam,
        desktopRoformer, isMobile
      );
      const previewCascadeSpleeter =
        previewModel === "kim" &&
        qualityPref === "high" &&
        (isOnline || Boolean(cacheStatus.spleeter));
      const sepRes = await offlineClient.separate({
        channelData: decoded.channelData,
        sampleRate: decoded.sampleRate,
        model: previewModel,
        preset,
        sfxGain: SFX_GAIN_MAP[sfxLevel],
        loudnorm,
        vadGate,
        smartBypass,
        voicePolish,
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
      dispatchJob({ type: "SET_ERROR", errorMsg: humanizeErrorMessage(err, lang) });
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
      hasColabDirect,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
      desktopRoformer,
    });
  }, [
    stagedClip,
    processingPref,
    qualityPref,
    preset,
    isOnline,
    hasCloudBoost,
    hasColabController,
    hasColabDirect,
    colabState.status,
    cacheStatus,
    lang,
    isMobile,
    safeLowRam,
    desktopRoformer,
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
      hasColabDirect,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
      desktopRoformer,
    }).estimatedSec;
  }, [
    stagedClip,
    processingPref,
    preset,
    isOnline,
    hasCloudBoost,
    hasColabController,
    hasColabDirect,
    colabState.status,
    cacheStatus,
    lang,
    isMobile,
    safeLowRam,
    desktopRoformer,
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
      hasColabDirect,
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
      desktopRoformer,
    }).estimatedSec;
  }, [
    stagedClip,
    processingPref,
    preset,
    isOnline,
    hasCloudBoost,
    hasColabController,
    hasColabDirect,
    colabState.status,
    cacheStatus,
    lang,
    isMobile,
    safeLowRam,
    desktopRoformer,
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
      hasColabDirect: hasColabDirect || (processingPref === "cloud" && colabDirect.hasColabPair),
      colabWarm: colabState.status === "ready",
      cacheStatus,
      lang,
      isMobile,
      safeLowRam,
      desktopRoformer,
    });

    if (plan.target === "cloud" && !hasAnyCloud) {
      setSettingsOpen(true);
      dispatchJob({ type: "SET_ERROR", errorMsg: t.connectCloudError });
      return;
    }

    if (plan.blockedOffline) {
      dispatchJob({ type: "SET_ERROR", errorMsg: t.blockedOfflineError });
      return;
    }

    setSafeLowRamNotice(false);
    dispatchJob({ type: "START", target: plan.target, initialPct: 5, stageDetail: "Reading audio…" });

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

    const onProgress = (pct: number, detail: string) => {
      dispatchJob({ type: "PROGRESS", pct, detail });
    };

    const runDevice = (modelToUse: OfflineModelId) => {
      dispatchJob({ type: "SWITCH_TARGET", target: "device", pct: 10 });
      return runDeviceJob({
        file,
        title,
        model: modelToUse,
        isModelCached: Boolean(cacheStatus[modelToUse]),
        preset,
        sfxGain,
        loudnorm,
        vadGate,
        smartBypass,
        voicePolish,
        dualTrack,
        cascadeSpleeter: modelToUse === "kim" && plan.cascadeSpleeter,
        safeLowRam,
        runId,
        signal: controller.signal,
        onProgress,
        onClearPendingCheckpoint: () => setPendingLocalCkpt(null),
        onRefreshCache: () => void refreshCacheStatus(),
      });
    };

    const runCloud = async (): Promise<ProviderOutcome> => {
      dispatchJob({ type: "SWITCH_TARGET", target: "cloud" });
      const opfsStagePromise = info.hasVideo
        ? stageOriginalFileInOpfs(file, runId).catch(() => null)
        : Promise.resolve(null);
      const pushTokenPromise = ensurePushToken(
        new URL("./", window.location.href).href,
        lang
      ).catch(() => null);

      const extracted = info.hasVideo
        ? await extractCompressedAudio(file, onProgress)
        : await compactAudioForCloudUpload(file, onProgress);
      if (controller.signal.aborted) {
        await clearPendingCloudJob(await opfsStagePromise);
        throw new Error("Cancelled");
      }

      const pushToken = (await pushTokenPromise) || undefined;
      if (plan.cloudProvider === "colab") {
        return runColabJob({
          controllerUrl: colabUrl,
          accessKey: colabAccessKey,
          directTunnelUrl: colabDirect.directUrl,
          directToken: colabDirect.directToken,
          pairCode: colabDirect.pairCode,
          file,
          title,
          hasVideo: info.hasVideo,
          durationSec: info.durationSec,
          audioBlob: extracted.audioBlob,
          audioFilename: extracted.filename,
          preset,
          sfxGain,
          loudnorm,
          vadGate,
          smartBypass,
          dualTrack,
          quality: qualityPref === "high" ? "studio" : "fast",
          pushToken,
          runId,
          signal: controller.signal,
          opfsStagePromise,
          onColabReady: (status) => setColabState(status),
          onDirectTunnelUpdated: colabDirect.saveDirect,
          onPendingJobChange: (job) => setPendingCloudJob(job),
          onProgress,
        });
      }

      return runHfJob({
        spaceUrl: hfSpaceUrl,
        hfToken,
        file,
        title,
        hasVideo: info.hasVideo,
        durationSec: info.durationSec,
        audioBlob: extracted.audioBlob,
        audioFilename: extracted.filename,
        preset,
        hfPreset: plan.hfPreset,
        sfxGain,
        loudnorm,
        dualTrack,
        restoreVoice: hasCloudBoost && restoreVoice,
        pushToken,
        runId,
        signal: controller.signal,
        opfsStagePromise,
        onPendingJobChange: (job) => setPendingCloudJob(job),
        onRefreshQuota: () => void refreshCloudQuota(),
        onProgress,
      });
    };

    let canRetryLocalOnFail = false;
    try {
      let outcome: ProviderOutcome;

      if (plan.target === "cloud") {
        try {
          outcome = await runCloud();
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
            dispatchJob({ type: "FALLBACK_NOTICE", notice: t.fallbackNotice });
            dispatchJob({ type: "PROGRESS", pct: 8, detail: "Reading audio…" });
            outcome = await runDevice(plan.fallbackOfflineModel);
          } else {
            canRetryLocalOnFail = true;
            throw cloudErr;
          }
        }
      } else {
        outcome = await runDevice(plan.offlineModel);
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

      const playTarget = await persistCleanedResult({
        remuxed: outcome.remuxed,
        title,
        engineLabel: outcome.engineLabel,
        preset,
        elapsedSec,
        runId,
        probeMp4Header: true,
      });
      clearSafeLowRamState();
      setSafeLowRam(false);
      setSafeLowRamNotice(false);
      await refreshLibrary();
      dispatchJob({ type: "SUCCEED" });
      setLastProcessed({ itemId: playTarget.id, originalFile: file });
      setPreviewAudio(null);
      setStagedClip(null);
      setPlayingItem(playTarget);
      void notifyJobFinished(t.notifDoneTitle, t.notifDoneBody);
    } catch (err) {
      const runSummary = getDiagRuns().find((r) => r.runId === runId);
      if (!(err instanceof Error && err.message === "Cancelled")) {
        const msg = err instanceof Error ? err.message : String(err);
        logDiag("job_error", { runId, msg });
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
        dispatchJob({
          type: "FAIL",
          errorMsg: humanizeErrorMessage(err, lang),
          cloudErrorCanRetryLocal: canRetryLocalOnFail,
        });
        setPendingLocalCkpt(loadLocalCheckpoint());
      } else {
        logDiag("job_cancelled", { runId });
        trackTelemetry("job_cancelled", {
          runId,
          target: runSummary?.target ?? plan.target,
          model: runSummary?.model ?? null,
          elapsedMs: Math.round(performance.now() - t0),
        });
        dispatchJob({ type: "CANCEL" });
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
      setPendingLocalCkpt(loadLocalCheckpoint());
      await wakeLockRef.current?.release().catch(() => {});
      wakeLockRef.current = null;
    }
  };

  const handleResumeLocalCheckpoint = async () => {
    if (!pendingLocalCkpt || processing) return;
    const ckpt = pendingLocalCkpt;
    const pctInit =
      ckpt.durationSec > 0
        ? Math.min(86, Math.max(18, Math.round(18 + (ckpt.resumeFromSec / ckpt.durationSec) * 70)))
        : 25;
    setSafeLowRamNotice(false);
    dispatchJob({ type: "START", target: "device", initialPct: pctInit, stageDetail: "Reading audio…" });

    const controller = new AbortController();
    abortRef.current = controller;
    const t0 = performance.now();
    const runId = createDiagRunId();
    activeRunIdRef.current = runId;

    try {
      const { remuxed, origSizeBytes } = await resumeDeviceCheckpointJob({
        checkpoint: ckpt,
        safeLowRam, hasWebGpu: cacheStatus.webgpu,
        runId,
        signal: controller.signal,
        onProgress: (pct, detail) => dispatchJob({ type: "PROGRESS", pct, detail }),
        onClearPendingCheckpoint: () => setPendingLocalCkpt(null),
      });

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const playTarget = await persistCleanedResult({
        remuxed,
        title: ckpt.title,
        engineLabel: "On-device",
        preset: ckpt.preset,
        elapsedSec,
        runId,
      });
      clearSafeLowRamState();
      setSafeLowRam(false);
      setSafeLowRamNotice(false);
      setPendingLocalCkpt(null);
      await refreshLibrary();
      dispatchJob({ type: "SUCCEED" });
      setPlayingItem(playTarget);
      logDiag("ckpt_resume_done", { runId, elapsedSec });
      const ckptSummary = getDiagRuns().find((r) => r.runId === runId);
      trackTelemetry("job_completed", {
        runId,
        target: "device",
        model: ckptSummary?.model ?? ckpt.model ?? "mrx",
        backend: ckptSummary?.backend ?? "On-device",
        preset: ckpt.preset,
        mediaType: remuxed.hasVideo ? "video" : "audio",
        sizeBytes: origSizeBytes,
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
        logDiag("ckpt_resume_error", { runId, msg });
        trackTelemetry("job_failed", {
          runId,
          target: "device",
          model: "mrx",
          errorMsg: msg,
          resumed: true,
        });
        dispatchJob({ type: "FAIL", errorMsg: humanizeErrorMessage(err, lang) });
      } else {
        trackTelemetry("job_cancelled", { runId, target: "device", resumed: true });
        dispatchJob({ type: "CANCEL" });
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
      setPendingLocalCkpt(loadLocalCheckpoint());
    }
  };

  const handleResumeCloudJob = async () => {
    if (!pendingCloudJob || processing) return;
    const job = pendingCloudJob;
    setSafeLowRamNotice(false);
    dispatchJob({ type: "START", target: "cloud", initialPct: 45, stageDetail: "Resuming cloud job…" });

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
      const onProgress = (pct: number, detail: string) =>
        dispatchJob({ type: "PROGRESS", pct, detail });
      const { remuxed, engineLabel } =
        job.provider === "colab" && job.jobId && job.tunnelUrl && job.sessionToken
          ? await resumeColabPendingJob({ job, runId, signal: controller.signal, onProgress })
          : await resumeHfPendingJob({
              job,
              hfToken,
              runId,
              signal: controller.signal,
              onRefreshQuota: () => void refreshCloudQuota(),
              onProgress,
            });

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const playTarget = await persistCleanedResult({
        remuxed,
        title: job.title,
        engineLabel,
        preset: job.preset,
        elapsedSec,
        runId,
      });
      await clearPendingCloudJob(job.opfsFileName);
      setPendingCloudJob(null);
      await refreshLibrary();
      dispatchJob({ type: "SUCCEED" });
      setPlayingItem(playTarget);
      logDiag("cloud_resume_done", { runId, elapsedSec, remuxedVideo: remuxed.hasVideo });
      trackTelemetry("job_completed", {
        runId,
        target: "cloud",
        cloudProvider: job.provider ?? "hf",
        backend: engineLabel,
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
        logDiag("cloud_resume_error", { runId, msg });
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
        dispatchJob({ type: "FAIL", errorMsg: humanizeErrorMessage(err, lang) });
      } else {
        dispatchJob({ type: "CANCEL" });
      }
    } finally {
      activeRunIdRef.current = null;
      void primeDiagnosticsEnv();
      abortRef.current = null;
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
    <div
      style={{ backgroundImage: "var(--canvas-wash)" }}
      className="min-h-screen bg-[var(--bg-canvas)] pb-[calc(3rem+env(safe-area-inset-bottom))] text-[var(--ink-primary)]"
    >
      <SnowOverlay enabled={snowEnabled} />
      <StudioHeader
        t={t}
        isOnline={isOnline}
        anyOfflineCached={anyOfflineCached}
        snowEnabled={snowEnabled}
        resolvedTheme={resolvedTheme}
        onToggleLang={() => setLang((prev) => (prev === "ar" ? "en" : "ar"))}
        onToggleSnow={toggleSnow}
        onToggleTheme={toggleTheme}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <StudioHeroBand
        headline={t.headline}
        subtitle={t.subtitle}
        resolvedTheme={resolvedTheme}
        snowEnabled={snowEnabled}
        dragOver={dragOver}
      />

      <main className="relative z-20 mx-auto -mt-5 grid max-w-xl grid-cols-1 gap-5 px-4 sm:gap-6 lg:-mt-7 lg:max-w-5xl lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)] lg:items-start lg:gap-7 lg:px-10">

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
          className={`relative overflow-hidden yt-snow-card yt-studio-card rounded-3xl border bg-[var(--bg-card)] p-5 transition sm:p-6 ${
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

          <WorkspaceTopNotices
            t={t}
            processing={processing}
            safeLowRamNotice={safeLowRamNotice}
            safeLowRam={safeLowRam}
            pendingLocalCkpt={pendingLocalCkpt}
            pendingCloudJob={pendingCloudJob}
            diagNotice={diagNotice}
            onDismissSafeLowRamNotice={() => setSafeLowRamNotice(false)}
            onShareDiag={handleShareDiag}
            onSaveDiagTxt={handleSaveDiagTxt}
            onResetSafeLowRam={handleResetSafeLowRam}
            onResumeLocalCheckpoint={() => void handleResumeLocalCheckpoint()}
            onDismissLocalCheckpoint={() => {
              if (!pendingLocalCkpt) return;
              void clearLocalCheckpoint(pendingLocalCkpt);
              setPendingLocalCkpt(null);
            }}
            onResumeCloudJob={() => void handleResumeCloudJob()}
            onDismissCloudJob={() => {
              if (!pendingCloudJob) return;
              void clearPendingCloudJob(pendingCloudJob.opfsFileName);
              setPendingCloudJob(null);
            }}
          />

          {processing ? (
            <ProcessingCard
              t={t}
              clipTitle={stagedClip?.title || t.yourClip}
              preset={preset}
              activeTarget={activeTarget}
              stageInfo={stageInfo}
              progressPct={progressPct}
              etaSeconds={etaSeconds}
              elapsedLive={elapsedLive}
              fallbackNotice={fallbackNotice}
              onCancel={() => abortRef.current?.abort()}
            />
          ) : (
            /* Pick File or Staged Clip */
            <div className="space-y-4">
              <ColabStatusBar
                t={t}
                isOnline={isOnline}
                hasColabDirect={hasColabDirect}
                hasColabPair={colabDirect.hasColabPair}
                hasColabController={hasColabController}
                reconnectingPaired={colabDirect.reconnectingPaired}
                processingPref={processingPref}
                colabState={colabState}
                connectToast={colabDirect.connectToast}
                onDismissToast={colabDirect.dismissToast}
                onPrewarmColab={prewarmColab}
                onReconnectPaired={() => void colabDirect.reconnectPaired({ silent: false })}
                onOpenSettings={() => setSettingsOpen(true)}
              />

              {!hasColabDirect && !hasColabController && hasCloudBoost && isOnline && quotaSummary && quotaCapacity && (
                <CloudQuotaBanner
                  t={t}
                  lang={lang}
                  quotaSummary={quotaSummary}
                  quotaCapacity={quotaCapacity}
                  quotaLoading={quotaLoading}
                  onRefreshQuota={() => void refreshCloudQuota()}
                />
              )}

              <DropzoneCard
                t={t}
                lang={lang}
                preset={preset}
                stagedClip={stagedClip}
                stagedPlan={stagedPlan}
                inspectingFile={inspectingFile}
                dragOver={dragOver}
                onPickFile={() => {
                  prewarmColab();
                  fileInputRef.current?.click();
                }}
              />

              <PresetCards t={t} preset={preset} onChangePreset={changePreset} />

              <OptionsDrawer
                t={t}
                open={optionsOpen}
                onToggle={() => setOptionsOpen((v) => !v)}
                summary={optionsSummary}
                hasAnyCloud={hasAnyCloud}
                hasCloudBoost={hasCloudBoost}
                isWebGpu={cacheStatus.webgpu}
                processingPref={processingPref}
                onChangeProcessingPref={setProcessingPref}
                qualityPref={qualityPref}
                onChangeQualityPref={setQualityPref}
                fastEstSec={fastQualityEstSec}
                bestEstSec={bestQualityEstSec}
                preset={preset}
                sfxLevel={sfxLevel}
                onChangeSfxLevel={setSfxLevel}
                loudnorm={loudnorm}
                onChangeLoudnorm={setLoudnorm}
                vadGate={vadGate}
                onChangeVadGate={setVadGate}
                dualTrack={dualTrack}
                onChangeDualTrack={setDualTrack}
                restoreVoice={restoreVoice}
                onChangeRestoreVoice={setRestoreVoice}
                smartBypass={smartBypass}
                onChangeSmartBypass={setSmartBypass}
                voicePolish={voicePolish}
                onChangeVoicePolish={setVoicePolish}
                showDesktopRoformer={!isMobile && !safeLowRam && cacheStatus.webgpu}
                desktopRoformer={desktopRoformer}
                onChangeDesktopRoformer={setDesktopRoformer}
              />

              <StagedActionBar
                t={t}
                stagedClip={stagedClip}
                blockedOffline={Boolean(stagedPlan?.blockedOffline)}
                previewLoading={previewLoading}
                previewMode={previewMode}
                previewAudio={previewAudio}
                onChangePreviewMode={setPreviewMode}
                onClosePreview={() => setPreviewAudio(null)}
                onWatchLive={() => {
                  if (!stagedClip) return;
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
                onQuickPreview={() => void handleQuickPreview()}
                onRemoveMusic={() => void startProcessing(false)}
              />
            </div>
          )}

          <WorkspaceErrorBanner
            t={t}
            errorMsg={errorMsg}
            cloudErrorCanRetryLocal={cloudErrorCanRetryLocal}
            hasStagedClip={Boolean(stagedClip)}
            diagNotice={diagNotice}
            onRunLocalInstead={() => void startProcessing(true)}
            onShareDiag={handleShareDiag}
            onSaveDiagTxt={handleSaveDiagTxt}
          />
        </section>

        {/* Saved Files */}
        <section className="space-y-3 lg:sticky lg:top-20 lg:mt-8">
          <div className="flex items-center justify-between px-1">
            <h2 className="py-0.5 text-xs font-semibold uppercase tracking-wider text-[var(--ink-secondary)]">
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
            resolvedTheme={resolvedTheme}
            snowEnabled={snowEnabled}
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
            resolvedTheme={resolvedTheme}
            snowEnabled={snowEnabled}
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
            colabDirectUrl={colabDirect.directUrl}
            colabDirectToken={colabDirect.directToken}
            colabPair={{
              code: colabDirect.pairCode,
              onSave: colabDirect.savePairCode,
              onReconnect: () => colabDirect.reconnectPaired({ silent: false }),
            }}
            onSaveColabDirect={colabDirect.saveDirect}
            onDisconnectColabDirect={colabDirect.disconnectDirect}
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
            snowEnabled={snowEnabled}
            onChangeSnow={setSnowEnabled}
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
