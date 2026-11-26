import { useCallback, useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Cloud,
  Cpu,
  Download,
  Loader2,
  Settings,
  Upload,
  VolumeX,
  WifiOff,
  XCircle,
} from "lucide-react";
import { OfflineLibrary } from "./components/OfflineLibrary.tsx";
import { PlayerModal } from "./components/PlayerModal.tsx";
import { SettingsModal } from "./components/SettingsModal.tsx";
import { sanitizeStem } from "./lib/audioMath.ts";
import { normalizeSpaceUrl, separateOnHFSpace, type HFPreset } from "./lib/hfSpace.ts";
import {
  decodeAudioToPcm,
  extractCompressedAudio,
  remuxWithCleanM4a,
  remuxWithCleanPcm,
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
import type { CacheCheckResult, OfflineModelId } from "./workers/separator.worker.ts";

type EngineMode = "offline" | "hf_cloud";
type Preset = "speech_sfx" | "speech_only";

const LS_HF_URL = "ytclean_hf_space_url";
const LS_HF_TOKEN = "ytclean_hf_token";

export default function App() {
  const [engineMode, setEngineMode] = useState<EngineMode>("offline");
  const [offlineModel, setOfflineModel] = useState<OfflineModelId>("mrx");
  const [hfModel, setHfModel] = useState<"bandit_plus" | "dbs_tiger">("bandit_plus");
  const [preset, setPreset] = useState<Preset>("speech_sfx");
  const [sfxGain, setSfxGain] = useState(1.0);
  const [loudnorm, setLoudnorm] = useState(true);

  const [hfSpaceUrl, setHfSpaceUrl] = useState(() => localStorage.getItem(LS_HF_URL) || "");
  const [hfToken, setHfToken] = useState(() => localStorage.getItem(LS_HF_TOKEN) || "");
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [cacheStatus, setCacheStatus] = useState<CacheCheckResult>({
    mrx: false,
    tiger: false,
    webgpu: false,
  });
  const [prefetchState, setPrefetchState] = useState<{
    model: OfflineModelId | null;
    pct: number;
  }>({ model: null, pct: 0 });

  const [processing, setProcessing] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [stageDetail, setStageDetail] = useState("");
  const [elapsedLive, setElapsedLive] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [libraryItems, setLibraryItems] = useState<OfflineLibraryItem[]>([]);
  const [storageSummary, setStorageSummary] = useState({ count: 0, totalBytes: 0 });
  const [playingItem, setPlayingItem] = useState<OfflineLibraryItem | null>(null);
  const [lastOriginalFile, setLastOriginalFile] = useState<File | null>(null);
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
      setErrorMsg(err instanceof Error ? err.message : "Failed to cache offline model.");
    } finally {
      setPrefetchState({ model: null, pct: 0 });
    }
  };

  const processFile = async (file: File) => {
    if (processing) return;
    setErrorMsg(null);
    setLastOriginalFile(file);
    setProcessing(true);
    setProgressPct(4);
    setElapsedLive(0);
    setStageDetail("Inspecting iPhone media file...");

    const controller = new AbortController();
    abortRef.current = controller;
    const t0 = performance.now();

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

    try {
      const baseName = sanitizeStem(file.name);
      let remuxed;
      let engineLabel = "";

      if (engineMode === "hf_cloud") {
        if (!hfSpaceUrl) {
          setSettingsOpen(true);
          throw new Error("Add your free Hugging Face Space URL in Settings first.");
        }
        const extracted = await extractCompressedAudio(file, (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        });

        if (controller.signal.aborted) throw new Error("Cancelled");

        const hfPreset: HFPreset =
          preset === "speech_only"
            ? "speech_only"
            : hfModel === "dbs_tiger"
              ? "speech_sfx_turbo"
              : "speech_sfx";

        const hfRes = await separateOnHFSpace({
          spaceUrl: hfSpaceUrl,
          hfToken,
          audioBlob: extracted.audioBlob,
          filename: extracted.filename,
          preset: hfPreset,
          sfxGain,
          loudnorm,
          onProgress: (pct, detail) => {
            setProgressPct(pct);
            setStageDetail(detail);
          },
          signal: controller.signal,
        });

        remuxed = await remuxWithCleanM4a(file, hfRes.cleanBlob, baseName, (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        });
        engineLabel = `HF ZeroGPU · ${hfRes.gpuName}`;
      } else {
        const decoded = await decodeAudioToPcm(file, (pct, detail) => {
          setProgressPct(pct);
          setStageDetail(detail);
        });
        if (controller.signal.aborted) throw new Error("Cancelled");

        setProgressPct(22);
        setStageDetail(
          cacheStatus[offlineModel]
            ? `Running ${offlineModel.toUpperCase()} offline...`
            : `Downloading ${offlineModel.toUpperCase()} model (cached after 1st run)...`
        );

        const sepRes = await offlineClient.separate({
          channelData: decoded.channelData,
          sampleRate: decoded.sampleRate,
          model: offlineModel,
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
        remuxed = await remuxWithCleanPcm(
          file,
          sepRes.channelData,
          sepRes.sampleRate,
          baseName,
          (pct, detail) => {
            setProgressPct(pct);
            setStageDetail(detail);
          }
        );
        engineLabel = `Offline ${sepRes.modelUsed} (${sepRes.backendUsed.toUpperCase()})`;
      }

      const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
      const newItem: OfflineLibraryItem = {
        id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`,
        title: baseName,
        filename: remuxed.filename,
        mimeType: remuxed.mimeType,
        hasVideo: remuxed.hasVideo,
        sizeBytes: remuxed.blob.size,
        durationSec: remuxed.durationSec,
        engine: engineLabel,
        preset: preset === "speech_sfx" ? "Speech + SFX" : "Speech Only",
        elapsedSec,
        createdAt: new Date().toISOString(),
        blob: remuxed.blob,
      };

      await saveLibraryItem(newItem);
      await refreshLibrary();
      setProgressPct(100);
      setStageDetail("Done! Saved to Offline Library.");
      setPlayingItem(newItem);
    } catch (err) {
      if (!(err instanceof Error && err.message === "Cancelled")) {
        setErrorMsg(err instanceof Error ? err.message : "Processing failed.");
      }
    } finally {
      abortRef.current = null;
      setProcessing(false);
      await wakeLock?.release().catch(() => {});
    }
  };

  const isSelectedOfflineCached = cacheStatus[offlineModel];

  return (
    <div className="min-h-screen bg-[#0c0d10] pb-12 text-zinc-100">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-[#0c0d10]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-2xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400">
              <VolumeX className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-zinc-100">YT Clean</h1>
              <p className="text-[11px] text-zinc-400">iPhone Offline & ZeroGPU</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                cacheStatus.mrx || cacheStatus.tiger
                  ? "bg-emerald-500/15 text-emerald-300"
                  : "bg-zinc-800 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {cacheStatus.mrx || cacheStatus.tiger ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Offline Ready
                </>
              ) : (
                <>
                  <WifiOff className="h-3.5 w-3.5" />
                  Cache Model
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              aria-label="Settings"
              className="rounded-xl border border-zinc-800 bg-[#14161b] p-2 text-zinc-300 hover:border-zinc-700 hover:text-white"
            >
              <Settings className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-2xl space-y-4 px-4 pt-4">
        {/* Engine Mode Card */}
        <section className="rounded-3xl border border-zinc-800/90 bg-[#14161b] p-4">
          <div className="grid grid-cols-2 gap-2 rounded-2xl bg-zinc-900 p-1">
            <button
              type="button"
              onClick={() => setEngineMode("offline")}
              className={`flex items-center justify-center gap-2 rounded-xl py-2.5 text-xs font-semibold transition ${
                engineMode === "offline"
                  ? "bg-emerald-500 text-zinc-950 shadow"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Cpu className="h-4 w-4" />
              Offline On-Device
            </button>
            <button
              type="button"
              onClick={() => setEngineMode("hf_cloud")}
              className={`flex items-center justify-center gap-2 rounded-xl py-2.5 text-xs font-semibold transition ${
                engineMode === "hf_cloud"
                  ? "bg-amber-500 text-zinc-950 shadow"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Cloud className="h-4 w-4" />
              HF ZeroGPU (H200)
            </button>
          </div>

          {/* Sub-options per engine */}
          {engineMode === "offline" ? (
            <div className="mt-3 space-y-2.5">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setOfflineModel("mrx")}
                  className={`rounded-xl border px-3 py-2 text-left transition ${
                    offlineModel === "mrx"
                      ? "border-emerald-500/60 bg-emerald-500/10"
                      : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
                  }`}
                >
                  <p className="text-xs font-semibold text-zinc-100">Fast · MRX-DnR</p>
                  <p className="text-[11px] text-zinc-400">31 MB · ~3× realtime WASM</p>
                </button>
                <button
                  type="button"
                  onClick={() => setOfflineModel("tiger")}
                  className={`rounded-xl border px-3 py-2 text-left transition ${
                    offlineModel === "tiger"
                      ? "border-emerald-500/60 bg-emerald-500/10"
                      : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
                  }`}
                >
                  <p className="text-xs font-semibold text-zinc-100">HQ · TIGER-DnR</p>
                  <p className="text-[11px] text-zinc-400">
                    7.3 MB · {cacheStatus.webgpu ? "WebGPU Metal" : "WASM"}
                  </p>
                </button>
              </div>

              {!isSelectedOfflineCached && (
                <button
                  type="button"
                  disabled={prefetchState.model !== null}
                  onClick={() => void handlePrefetch(offlineModel)}
                  className="flex w-full items-center justify-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 py-2 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20 disabled:opacity-50"
                >
                  {prefetchState.model === offlineModel ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      Caching {offlineModel.toUpperCase()} ({prefetchState.pct}%)...
                    </>
                  ) : (
                    <>
                      <Download className="h-3.5 w-3.5" />
                      Download {offlineModel.toUpperCase()} now for Airplane Mode
                    </>
                  )}
                </button>
              )}
            </div>
          ) : (
            <div className="mt-3 space-y-2.5">
              {preset === "speech_sfx" && (
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => setHfModel("bandit_plus")}
                    className={`rounded-xl border px-3 py-2 text-left transition ${
                      hfModel === "bandit_plus"
                        ? "border-amber-500/60 bg-amber-500/10"
                        : "border-zinc-800 bg-zinc-900/60"
                    }`}
                  >
                    <p className="text-xs font-semibold text-zinc-100">BandIt Plus DnR</p>
                    <p className="text-[11px] text-zinc-400">Studio Speech + SFX</p>
                  </button>
                  <button
                    type="button"
                    onClick={() => setHfModel("dbs_tiger")}
                    className={`rounded-xl border px-3 py-2 text-left transition ${
                      hfModel === "dbs_tiger"
                        ? "border-amber-500/60 bg-amber-500/10"
                        : "border-zinc-800 bg-zinc-900/60"
                    }`}
                  >
                    <p className="text-xs font-semibold text-zinc-100">DBS-TIGER Turbo</p>
                    <p className="text-[11px] text-zinc-400">Fastest cloud separation</p>
                  </button>
                </div>
              )}

              {!hfSpaceUrl && (
                <button
                  type="button"
                  onClick={() => setSettingsOpen(true)}
                  className="flex w-full items-center justify-between rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-left text-xs text-amber-200 hover:bg-amber-500/15"
                >
                  <span>Connect your free HF ZeroGPU Space URL to use H200</span>
                  <span className="font-semibold underline">Setup</span>
                </button>
              )}
            </div>
          )}

          {/* Preset + Controls */}
          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-3">
            <div className="flex rounded-xl bg-zinc-900 p-1">
              <button
                type="button"
                onClick={() => setPreset("speech_sfx")}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  preset === "speech_sfx"
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Speech + SFX
              </button>
              <button
                type="button"
                onClick={() => setPreset("speech_only")}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  preset === "speech_only"
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Speech Only
              </button>
            </div>

            {preset === "speech_sfx" && (
              <label className="flex items-center gap-2 rounded-xl bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300">
                <span>SFX</span>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.1}
                  value={sfxGain}
                  onChange={(e) => setSfxGain(Number(e.target.value))}
                  className="w-16 accent-emerald-500"
                />
                <span className="tabular-nums text-zinc-400">{Math.round(sfxGain * 100)}%</span>
              </label>
            )}

            <label className="ml-auto flex cursor-pointer items-center gap-1.5 rounded-xl bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={loudnorm}
                onChange={(e) => setLoudnorm(e.target.checked)}
                className="accent-emerald-500"
              />
              <span>Loudness</span>
            </label>
          </div>
        </section>

        {/* Pick Video Card */}
        <section
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) void processFile(dropped);
          }}
          className={`rounded-3xl border-2 border-dashed p-6 text-center transition ${
            dragOver
              ? "border-emerald-400 bg-emerald-500/10"
              : "border-zinc-800 bg-[#14161b] hover:border-zinc-700"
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
              if (chosen) void processFile(chosen);
            }}
          />

          {processing ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-emerald-300">{stageDetail}</span>
                <span className="tabular-nums text-zinc-400">
                  {Math.round(progressPct)}% · {elapsedLive.toFixed(1)}s
                </span>
              </div>
              <div className="h-2.5 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-emerald-500 transition-all duration-300"
                  style={{ width: `${Math.max(4, progressPct)}%` }}
                />
              </div>
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-700"
              >
                <XCircle className="h-3.5 w-3.5" />
                Cancel
              </button>
            </div>
          ) : (
            <div className="space-y-3">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex w-full items-center justify-center gap-2.5 rounded-2xl bg-emerald-500 px-5 py-4 text-sm font-bold text-zinc-950 shadow-lg shadow-emerald-500/15 transition hover:bg-emerald-400 active:scale-[0.99]"
              >
                <Upload className="h-5 w-5" />
                Pick Video or Audio from iPhone
              </button>
              <p className="text-xs text-zinc-500">
                MP4, MOV, M4A, MP3, WAV · Video track is copied untouched (zero re-encoding)
              </p>
            </div>
          )}

          {errorMsg && (
            <div className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-left text-xs text-rose-300">
              {errorMsg}
            </div>
          )}
        </section>

        {/* Offline Library */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between px-1">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Offline Library ({libraryItems.length})
            </h2>
          </div>
          <OfflineLibrary
            items={libraryItems}
            onPlay={(it) => setPlayingItem(it)}
            onDelete={(id) => {
              void deleteLibraryItem(id).then(() => refreshLibrary());
            }}
          />
        </section>
      </main>

      <PlayerModal
        item={playingItem}
        originalFile={lastOriginalFile}
        onClose={() => setPlayingItem(null)}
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
      />
    </div>
  );
}
