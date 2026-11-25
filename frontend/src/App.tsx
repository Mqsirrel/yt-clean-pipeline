import React, { useCallback, useEffect, useState } from "react";
import { Lock, Settings, Smartphone, VolumeX, Zap } from "lucide-react";
import {
  api,
  AppSettings,
  EngineType,
  HealthInfo,
  JobRecord,
  PresetType,
  ResolutionType,
  subscribeEvents,
} from "./api";
import { PasteBar } from "./components/PasteBar";
import { JobQueue } from "./components/JobQueue";
import { ABPlayerModal } from "./components/ABPlayerModal";
import { ConnectPhoneModal } from "./components/ConnectPhoneModal";
import { SettingsDrawer } from "./components/SettingsDrawer";

export function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [preset, setPreset] = useState<PresetType>("speech_sfx");
  const [engine, setEngine] = useState<EngineType>("auto");
  const [resolution, setResolution] = useState<ResolutionType>("1080p");

  const [pinInput, setPinInput] = useState("");
  const [pinError, setPinError] = useState("");
  const [previewJob, setPreviewJob] = useState<JobRecord | null>(null);
  const [phoneOpen, setPhoneOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const loadHealthAndData = useCallback(async () => {
    const h = await api.health();
    setHealth(h);
    if (!h.pin_required || h.auth_ok) {
      const [jRes, sRes] = await Promise.all([
        api.listJobs(),
        api.getSettings(),
      ]);
      setJobs(jRes.jobs);
      setPreset(sRes.default_preset);
      setEngine(sRes.default_engine);
      setResolution(sRes.default_resolution);
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const jRes = await api.listJobs();
      setJobs(jRes.jobs);
    } catch {
      // ignore if locked
    }
  }, []);

  useEffect(() => {
    void loadHealthAndData();
  }, [loadHealthAndData]);

  useEffect(() => {
    if (!health || (health.pin_required && !health.auth_ok)) return;
    return subscribeEvents(
      (updatedJob) => {
        setJobs((prev) => {
          const idx = prev.findIndex((j) => j.id === updatedJob.id);
          if (idx === -1) return [updatedJob, ...prev];
          const copy = [...prev];
          copy[idx] = updatedJob;
          return copy;
        });
      },
      (deletedId) => {
        setJobs((prev) => prev.filter((j) => j.id !== deletedId));
      }
    );
  }, [health?.pin_required, health?.auth_ok]);

  const handleUnlock = async (e: React.FormEvent) => {
    e.preventDefault();
    setPinError("");
    try {
      await api.unlock(pinInput);
      setPinInput("");
      await loadHealthAndData();
    } catch (err) {
      setPinError(err instanceof Error ? err.message : "Incorrect PIN");
    }
  };

  const handlePresetChange = (p: PresetType) => {
    setPreset(p);
    void api.patchSettings({ default_preset: p });
  };

  const handleEngineChange = (e: EngineType) => {
    setEngine(e);
    void api.patchSettings({ default_engine: e });
  };

  const handleResolutionChange = (r: ResolutionType) => {
    setResolution(r);
    void api.patchSettings({ default_resolution: r });
  };

  const handleSettingsUpdated = (s: AppSettings) => {
    setPreset(s.default_preset);
    setEngine(s.default_engine);
    setResolution(s.default_resolution);
  };

  if (health && health.pin_required && !health.auth_ok) {
    return (
      <div className="min-h-screen bg-[#0c0d10] flex items-center justify-center p-4">
        <form
          onSubmit={(e) => void handleUnlock(e)}
          className="w-full max-w-xs rounded-2xl border border-zinc-800 bg-[#14161b] p-6 space-y-4 text-center"
        >
          <div className="mx-auto w-11 h-11 rounded-2xl bg-emerald-500/15 flex items-center justify-center">
            <Lock className="w-5 h-5 text-emerald-400" />
          </div>
          <div>
            <h1 className="text-base font-semibold text-zinc-100">
              YT Clean Pipeline
            </h1>
            <p className="text-xs text-zinc-400 mt-1">
              Enter your PIN to unlock
            </p>
          </div>
          <input
            type="password"
            inputMode="numeric"
            autoFocus
            value={pinInput}
            onChange={(e) => setPinInput(e.target.value)}
            placeholder="PIN"
            className="w-full text-center tracking-widest rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2.5 text-sm text-zinc-100 focus:border-emerald-500 focus:outline-none"
          />
          {pinError && <p className="text-xs text-red-400">{pinError}</p>}
          <button
            type="submit"
            className="w-full min-h-[42px] rounded-xl bg-emerald-500 hover:bg-emerald-400 text-sm font-semibold text-zinc-950 cursor-pointer"
          >
            Unlock
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#0c0d10] text-zinc-100">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-[#0c0d10]/85 backdrop-blur-md">
        <div className="mx-auto max-w-4xl px-4 py-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-9 h-9 rounded-xl bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center shrink-0">
              <VolumeX className="w-5 h-5 text-emerald-400" />
            </div>
            <div className="min-w-0">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-zinc-100 truncate">
                YT Clean
              </h1>
              <p className="text-[11px] text-zinc-500 truncate">
                Paste link &rarr; music removed automatically
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className={`hidden sm:inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium cursor-pointer ${
                health?.colab_session_running
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : health?.colab_ready
                  ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                  : "border-zinc-800 bg-[#14161b] text-zinc-400 hover:text-zinc-200"
              }`}
              title={health?.colab_message || "Google Colab GPU status"}
            >
              <Zap className={`w-3.5 h-3.5 ${health?.colab_session_running ? "animate-pulse" : ""}`} />
              <span>
                {health?.colab_session_running
                  ? `Colab ${health.colab_gpu_tier} Warm`
                  : health?.colab_ready
                  ? `Colab ${health.colab_gpu_tier} Auto-Wake`
                  : "Colab Sign-In"}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setPhoneOpen(true)}
              className="min-h-[38px] inline-flex items-center gap-1.5 rounded-xl border border-zinc-800 bg-[#14161b] hover:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 cursor-pointer"
              title="Open QR code for your phone"
            >
              <Smartphone className="w-4 h-4 text-emerald-400" />
              <span className="hidden xs:inline sm:inline">Phone</span>
            </button>

            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="min-h-[38px] inline-flex items-center justify-center rounded-xl border border-zinc-800 bg-[#14161b] hover:bg-zinc-800 p-2 text-zinc-300 cursor-pointer"
              title="Settings"
              aria-label="Settings"
            >
              <Settings className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-4xl px-4 py-5 sm:py-7 space-y-5">
        <PasteBar
          preset={preset}
          engine={engine}
          resolution={resolution}
          gpuReady={Boolean(health?.colab_ready)}
          gpuTier={health?.colab_gpu_tier || "L4"}
          onChangePreset={handlePresetChange}
          onChangeEngine={handleEngineChange}
          onChangeResolution={handleResolutionChange}
          onJobsQueued={() => void refreshJobs()}
        />

        <div className="space-y-3">
          <div className="flex items-center justify-between px-1">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
              Queue ({jobs.length})
            </h2>
          </div>
          <JobQueue
            jobs={jobs}
            onPreview={setPreviewJob}
            onRefresh={() => void refreshJobs()}
          />
        </div>
      </main>

      <ABPlayerModal job={previewJob} onClose={() => setPreviewJob(null)} />
      <ConnectPhoneModal
        open={phoneOpen}
        health={health}
        onClose={() => setPhoneOpen(false)}
      />
      <SettingsDrawer
        open={settingsOpen}
        health={health}
        onClose={() => setSettingsOpen(false)}
        onSettingsUpdated={handleSettingsUpdated}
        onHealthRefresh={() => void loadHealthAndData()}
      />
    </div>
  );
}

export default App;
