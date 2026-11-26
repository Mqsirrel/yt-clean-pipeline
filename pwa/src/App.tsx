import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  ChevronDown,
  Cloud,
  Cpu,
  Film,
  Loader2,
  Moon,
  Music,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Upload,
  VolumeX,
  WifiOff,
  XCircle,
} from "lucide-react";
import { OfflineLibrary, formatBytes, formatDuration } from "./components/OfflineLibrary.tsx";
import { PlayerModal } from "./components/PlayerModal.tsx";
import { SettingsModal } from "./components/SettingsModal.tsx";
import { sanitizeStem } from "./lib/audioMath.ts";
import { normalizeSpaceUrl, separateOnHFSpace } from "./lib/hfSpace.ts";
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
  remuxWithCleanM4a,
  remuxWithCleanPcm,
  type MediaInspection,
} from "./lib/media.ts";
import { offlineClient } from "./lib/offlineClient.ts";
import {
  clearLibrary,
  deleteLibraryItem,
  getStorageSummary,
  listLibraryItems,
  saveLibraryItem,
  type OfflineLibraryItem,
} from "./lib/offlineLibrary.ts";
import {
  SFX_GAIN_MAP,
  humanizeErrorMessage,
  humanizeStageDetail,
  resolveProcessingPlan,
  type AudioPreset,
  type ProcessingPreference,
  type QualityPreference,
  type SfxLevel,
  type ThemePreference,
} from "./lib/smartRouter.ts";
import type { CacheCheckResult, OfflineModelId } from "./workers/separator.worker.ts";

const LS_HF_URL = "ytclean_hf_space_url";
const LS_HF_TOKEN = "ytclean_hf_token";
const LS_THEME = "ytclean_theme";
const LS_PROC_PREF = "ytclean_proc_pref";
const LS_QUALITY_PREF = "ytclean_quality_pref";
const LS_SFX_LEVEL = "ytclean_sfx_level";
const LS_LOUDNORM = "ytclean_loudnorm";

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

  const [preset, setPreset] = useState<AudioPreset>("speech_sfx");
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
  const [themePref, setThemePref] = useState<ThemePreference>(() =>
    readEnum(LS_THEME, ["light", "dark", "system"], "light")
  );
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">(() =>
    resolveActualTheme(readEnum(LS_THEME, ["light", "dark", "system"], "light"))
  );

  const [hfSpaceUrl, setHfSpaceUrl] = useState(() => localStorage.getItem(LS_HF_URL) || "");
  const [hfToken, setHfToken] = useState(() => localStorage.getItem(LS_HF_TOKEN) || "");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);

  const [isOnline, setIsOnline] = useState(() =>
    typeof navigator !== "undefined" ? navigator.onLine : true
  );

  const [cacheStatus, setCacheStatus] = useState<CacheCheckResult>({
    mrx: false,
    tiger: false,
    webgpu: false,
  });
  const [prefetchState, setPrefetchState] = useState<{
    model: OfflineModelId | null;
    pct: number;
  }>({ model: null, pct: 0 });

  const [stagedClip, setStagedClip] = useState<StagedClip | null>(null);
  const [inspectingFile, setInspectingFile] = useState(false);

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

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshLibrary = useCallback(async () => {
    const [items, summary] = await Promise.all([
      listLibraryItems().catch(() => [] as OfflineLibraryItem[]),
      getStorageSummary().catch(() => ({ count: 0, totalBytes: 0 })),
    ]);
    setLibraryItems(items);
    setStorageSummary(summary);
  }, []);

  const refreshCacheStatus = useCallback(async () => {
    try {
      const st = await offlineClient.checkCache();
      setCacheStatus(st);
    } catch {
      // Ignore worker startup errors in restricted contexts
    }
  }, []);

  useEffect(() => {
    void refreshLibrary();
    void refreshCacheStatus();
  }, [refreshLibrary, refreshCacheStatus]);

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
    } catch {
      // Ignore storage quota errors
    }
  }, [processingPref, qualityPref, sfxLevel, loudnorm]);

  useEffect(() => {
    if (!processing) return;
    const start = Date.now();
    const timer = setInterval(() => {
      setElapsedLive((Date.now() - start) / 1000);
    }, 250);
    return () => clearInterval(timer);
  }, [processing]);

  const handleSaveHf = (url: string, token: string) => {
    const normalized = normalizeSpaceUrl(url);
    setHfSpaceUrl(normalized);
    setHfToken(token);
    localStorage.setItem(LS_HF_URL, normalized);
    localStorage.setItem(LS_HF_TOKEN, token);
  };

  const handlePrefetch = async (model: OfflineModelId) => {
    setErrorMsg(null);
    setPrefetchState({ model, pct: 0 });
    try {
      const next = await offlineClient.prefetch(model, (loaded, total) => {
        const pct = total ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
        setPrefetchState({ model, pct });
      });
      setCacheStatus(next);
    } catch (err) {
      setErrorMsg(humanizeErrorMessage(err, lang));
    } finally {
      setPrefetchState({ model: null, pct: 0 });
    }
  };

  const handleSelectFile = async (file: File) => {
    if (processing || inspectingFile) return;
    setErrorMsg(null);
    setCloudErrorCanRetryLocal(false);
    setFallbackNotice(null);
    setInspectingFile(true);
    try {
      const info = await inspectMediaFile(file);
      if (!info.hasAudio) {
        throw new Error("This file has no audio track.");
      }
      setStagedClip({
        file,
        info,
        title: sanitizeStem(file.name),
      });
    } catch (err) {
      setErrorMsg(humanizeErrorMessage(err, lang));
    } finally {
      setInspectingFile(false);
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
      hasCloudSpace: Boolean(hfSpaceUrl),
      cacheStatus,
      lang,
    });
  }, [stagedClip, processingPref, qualityPref, preset, isOnline, hfSpaceUrl, cacheStatus, lang]);

  const startProcessing = async (forceLocal = false) => {
    if (!stagedClip || processing) return;
    const { file, info, title } = stagedClip;
    const plan = resolveProcessingPlan({
      mode: forceLocal ? "device" : processingPref,
      quality: qualityPref,
      preset,
      durationSec: info.durationSec,
      isOnline,
      hasCloudSpace: Boolean(hfSpaceUrl),
      cacheStatus,
      lang,
    });

    if (plan.target === "cloud" && !hfSpaceUrl) {
      setSettingsOpen(true);
      setErrorMsg(t.connectCloudError);
      return;
    }

    if (plan.blockedOffline) {
      setErrorMsg(t.blockedOfflineError);
      return;
    }

    setErrorMsg(null);
    setCloudErrorCanRetryLocal(false);
    setFallbackNotice(null);
    setProcessing(true);
    setProgressPct(5);
    setElapsedLive(0);
    setStageDetail("Reading your video…");
    setActiveTarget(plan.target);

    const controller = new AbortController();
    abortRef.current = controller;
    const t0 = performance.now();
    const sfxGain = SFX_GAIN_MAP[sfxLevel];

    let wakeLock: { release: () => Promise<void> } | null = null;
    try {
      const navWithWake = navigator as Navigator & {
        wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> };
      };
      if (navWithWake.wakeLock) {
        wakeLock = await navWithWake.wakeLock.request("screen").catch(() => null);
      }
    } catch {
      wakeLock = null;
    }

    const runDevicePipeline = async (modelToUse: OfflineModelId) => {
      setActiveTarget("device");
      const decoded = await decodeAudioToPcm(file, (pct, detail) => {
        setProgressPct(pct);
        setStageDetail(detail);
      });
      if (controller.signal.aborted) throw new Error("Cancelled");

      setProgressPct(22);
      setStageDetail(
        cacheStatus[modelToUse]
          ? "Removing background music…"
          : "Preparing offline engine (one-time setup)…"
      );

      const sepRes = await offlineClient.separate({
        channelData: decoded.channelData,
        sampleRate: decoded.sampleRate,
        model: modelToUse,
        preset,
        sfxGain,
        loudnorm,
        onProgress: (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        },
        signal: controller.signal,
      });

      void refreshCacheStatus();
      const remuxed = await remuxWithCleanPcm(
        file,
        sepRes.channelData,
        sepRes.sampleRate,
        title,
        (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        }
      );
      return { remuxed, engineLabel: "On-device" as const };
    };

    const runCloudPipeline = async () => {
      setActiveTarget("cloud");
      const extracted = await extractCompressedAudio(file, (pct, detail) => {
        setProgressPct(pct);
        setStageDetail(detail);
      });
      if (controller.signal.aborted) throw new Error("Cancelled");

      const hfRes = await separateOnHFSpace({
        spaceUrl: hfSpaceUrl,
        hfToken,
        audioBlob: extracted.audioBlob,
        filename: extracted.filename,
        preset: plan.hfPreset,
        sfxGain,
        loudnorm,
        onProgress: (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        },
        signal: controller.signal,
      });

      const remuxed = await remuxWithCleanM4a(file, hfRes.cleanBlob, title, (pct, detail) => {
        setProgressPct(pct);
        setStageDetail(detail);
      });
      return { remuxed, engineLabel: "Cloud boost" as const };
    };

    try {
      let outcome: {
        remuxed: Awaited<ReturnType<typeof remuxWithCleanPcm>>;
        engineLabel: "On-device" | "Cloud boost";
      };

      if (plan.target === "cloud") {
        try {
          outcome = await runCloudPipeline();
        } catch (cloudErr) {
          if (cloudErr instanceof Error && cloudErr.message === "Cancelled") {
            throw cloudErr;
          }
          if (processingPref === "auto" && !forceLocal) {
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
      const newItem: OfflineLibraryItem = {
        id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`,
        title,
        filename: outcome.remuxed.filename,
        mimeType: outcome.remuxed.mimeType,
        hasVideo: outcome.remuxed.hasVideo,
        sizeBytes: outcome.remuxed.blob.size,
        durationSec: outcome.remuxed.durationSec,
        engine: outcome.engineLabel,
        preset: preset === "speech_sfx" ? "Voice + Sound Effects" : "Voice Only",
        elapsedSec,
        createdAt: new Date().toISOString(),
        blob: outcome.remuxed.blob,
      };

      await saveLibraryItem(newItem);
      await refreshLibrary();
      setProgressPct(100);
      setStageDetail("Done!");
      setLastProcessed({ itemId: newItem.id, originalFile: file });
      setStagedClip(null);
      setPlayingItem(newItem);
    } catch (err) {
      if (!(err instanceof Error && err.message === "Cancelled")) {
        setErrorMsg(humanizeErrorMessage(err, lang));
      }
    } finally {
      abortRef.current = null;
      setProcessing(false);
      setActiveTarget(null);
      await wakeLock?.release().catch(() => {});
    }
  };

  const anyOfflineCached = cacheStatus.mrx || cacheStatus.tiger;
  const stageInfo = humanizeStageDetail(stageDetail, progressPct, lang);

  const etaSeconds =
    progressPct >= 26 && progressPct < 96 && elapsedLive >= 2
      ? Math.max(1, Math.round((elapsedLive / progressPct) * (100 - progressPct)))
      : null;

  const optionsSummary = [
    processingPref === "auto"
      ? t.summaryAuto
      : processingPref === "device"
        ? t.summaryDevice
        : t.summaryCloud,
    qualityPref === "high" ? t.summaryHighQuality : t.summaryBalanced,
    loudnorm ? t.summaryEvenVolume : t.summaryOriginalVolume,
  ].join(" · ");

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
        {/* Hero Headline */}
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
            if (dropped && !processing) void handleSelectFile(dropped);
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

          {processing ? (
            /* State C: Active Processing */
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

              {/* 3-Step Indicator */}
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

              {/* Progress Bar */}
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

              <div className="flex items-center justify-between border-t border-[var(--border-hairline)] pt-3">
                <p className="text-xs text-[var(--ink-muted)]">{t.keepScreenOpen}</p>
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
            /* State A (Pick File) or State B (Staged Clip Preview) */
            <div className="space-y-5">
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
                      onClick={() => fileInputRef.current?.click()}
                      className="shrink-0 rounded-lg px-2.5 py-1.5 text-xs font-medium text-[var(--accent)] transition hover:bg-[var(--accent-soft)]"
                    >
                      {t.change}
                    </button>
                  </div>

                  {stagedPlan && (
                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2.5 text-xs">
                      <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
                        {stagedPlan.target === "cloud" ? (
                          <Cloud className="h-3.5 w-3.5 text-[var(--accent)]" />
                        ) : (
                          <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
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

                  {stagedClip.info.durationSec > 300 &&
                    !hfSpaceUrl &&
                    processingPref === "auto" && (
                      <p className="mt-2 text-[11px] leading-relaxed text-[var(--ink-secondary)]">
                        {t.longVideoTipBefore}
                        <button
                          type="button"
                          onClick={() => setSettingsOpen(true)}
                          className="font-semibold text-[var(--accent)] underline underline-offset-2"
                        >
                          {t.settingsLink}
                        </button>
                        {t.longVideoTipAfter}
                      </p>
                    )}
                </div>
              ) : (
                <div className="space-y-3 text-center">
                  <button
                    type="button"
                    disabled={inspectingFile}
                    onClick={() => fileInputRef.current?.click()}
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
                  <p className="text-xs text-[var(--ink-muted)]">{t.formatsHint}</p>
                </div>
              )}

              {/* What should stay? */}
              <div className="space-y-2">
                <p className="text-xs font-medium text-[var(--ink-secondary)]">{t.whatShouldStay}</p>
                <div className="grid grid-cols-2 gap-2 rounded-2xl bg-[var(--bg-subtle)] p-1">
                  <button
                    type="button"
                    onClick={() => setPreset("speech_sfx")}
                    className={`min-h-[46px] rounded-xl px-3 py-2 text-start transition ${
                      preset === "speech_sfx"
                        ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                        : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    <p className="text-xs font-semibold">{t.voiceAndSfx}</p>
                    <p className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                      {t.voiceAndSfxDesc}
                    </p>
                  </button>
                  <button
                    type="button"
                    onClick={() => setPreset("speech_only")}
                    className={`min-h-[46px] rounded-xl px-3 py-2 text-start transition ${
                      preset === "speech_only"
                        ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                        : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    }`}
                  >
                    <p className="text-xs font-semibold">{t.voiceOnly}</p>
                    <p className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                      {t.voiceOnlyDesc}
                    </p>
                  </button>
                </div>
              </div>

              {/* Collapsed Options Disclosure */}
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
                  <div className="mt-3.5 space-y-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
                    {/* Processing Location */}
                    <div className="space-y-2">
                      <p className="text-xs font-medium text-[var(--ink-primary)]">
                        {t.whereToProcess}
                      </p>
                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                        {(
                          [
                            {
                              id: "auto" as const,
                              title: t.autoTitle,
                              desc: t.autoDesc,
                            },
                            {
                              id: "device" as const,
                              title: t.deviceTitle,
                              desc: t.deviceDesc,
                            },
                            {
                              id: "cloud" as const,
                              title: t.cloudTitle,
                              desc: t.cloudDesc,
                            },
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
                      {processingPref === "cloud" && !hfSpaceUrl && (
                        <button
                          type="button"
                          onClick={() => setSettingsOpen(true)}
                          className="text-xs font-semibold text-[var(--accent)] underline underline-offset-2"
                        >
                          {t.connectCloudLink}
                        </button>
                      )}
                    </div>

                    {/* Quality */}
                    <div className="space-y-2">
                      <p className="text-xs font-medium text-[var(--ink-primary)]">{t.quality}</p>
                      <div className="grid grid-cols-2 gap-1.5 rounded-xl bg-[var(--bg-subtle)] p-1">
                        <button
                          type="button"
                          onClick={() => setQualityPref("balanced")}
                          className={`min-h-[36px] rounded-lg px-3 text-xs font-medium transition ${
                            qualityPref === "balanced"
                              ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                              : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                          }`}
                        >
                          {t.balanced}
                        </button>
                        <button
                          type="button"
                          onClick={() => setQualityPref("high")}
                          className={`min-h-[36px] rounded-lg px-3 text-xs font-medium transition ${
                            qualityPref === "high"
                              ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                              : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                          }`}
                        >
                          {t.bestQuality}
                        </button>
                      </div>
                    </div>

                    {/* Sound effects level */}
                    {preset === "speech_sfx" && (
                      <div className="space-y-2">
                        <p className="text-xs font-medium text-[var(--ink-primary)]">
                          {t.sfxLevel}
                        </p>
                        <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-[var(--bg-subtle)] p-1">
                          {(
                            [
                              { id: "subtle" as const, label: t.sfxSubtle },
                              { id: "natural" as const, label: t.sfxNatural },
                              { id: "louder" as const, label: t.sfxLouder },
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

                    {/* Even out volume */}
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
                  </div>
                )}
              </div>

              {stagedClip && (
                <button
                  type="button"
                  disabled={Boolean(stagedPlan?.blockedOffline)}
                  onClick={() => void startProcessing(false)}
                  className="inline-flex min-h-[54px] w-full items-center justify-center gap-2 rounded-2xl bg-[var(--accent)] px-5 py-3.5 text-base font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)] active:scale-[0.99] disabled:opacity-50"
                >
                  <Sparkles className="h-5 w-5" />
                  {t.removeMusic}
                </button>
              )}
            </div>
          )}

          {errorMsg && (
            <div className="mt-4 space-y-2.5 rounded-2xl border border-[var(--error-border)] bg-[var(--error-soft)] p-3.5 text-start text-xs text-[var(--error-ink)]">
              <p className="leading-relaxed">{errorMsg}</p>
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
            </div>
          )}
        </section>

        {/* Saved Videos */}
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
          />
        </section>
      </main>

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

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        hfSpaceUrl={hfSpaceUrl}
        hfToken={hfToken}
        onSaveHf={handleSaveHf}
        cacheStatus={cacheStatus}
        onPrefetchModel={handlePrefetch}
        prefetchState={prefetchState}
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
      />
    </div>
  );
}
