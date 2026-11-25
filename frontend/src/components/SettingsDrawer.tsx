import React, { useEffect, useState } from "react";
import { Check, Copy, Loader2, Power, Save, X, Zap } from "lucide-react";
import { api, AppSettings, ColabTierType, HealthInfo, SpeechSfxModelType } from "../api";

interface Props {
  open: boolean;
  health: HealthInfo | null;
  onClose: () => void;
  onSettingsUpdated: (s: AppSettings) => void;
  onHealthRefresh: () => void;
}

export const SettingsDrawer: React.FC<Props> = ({
  open,
  health,
  onClose,
  onSettingsUpdated,
  onHealthRefresh,
}) => {
  const [form, setForm] = useState<AppSettings | null>(null);
  const [saving, setSaving] = useState(false);
  const [testingColab, setTestingColab] = useState(false);
  const [stoppingColab, setStoppingColab] = useState(false);
  const [colabStatusText, setColabStatusText] = useState<string>("");
  const [copiedAuthCmd, setCopiedAuthCmd] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    if (!open) return;
    void api.getSettings().then(setForm);
    setColabStatusText("");
    setSavedNotice(false);
  }, [open]);

  if (!open || !form) return null;

  const handleSave = async () => {
    setSaving(true);
    try {
      const updated = await api.patchSettings(form);
      setForm(updated);
      onSettingsUpdated(updated);
      onHealthRefresh();
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 2000);
    } finally {
      setSaving(false);
    }
  };

  const handleTestColab = async () => {
    setTestingColab(true);
    setColabStatusText("");
    try {
      await api.patchSettings({
        colab_gpu_tier: form.colab_gpu_tier,
        colab_idle_timeout_min: form.colab_idle_timeout_min,
        colab_use_drive_cache: form.colab_use_drive_cache,
      });
      const res = await api.testColab();
      const extra = res.colab_usage_summary ? ` (${res.colab_usage_summary})` : "";
      setColabStatusText(`${res.colab_message}${extra}`);
      onHealthRefresh();
    } catch (err) {
      setColabStatusText(err instanceof Error ? err.message : String(err));
    } finally {
      setTestingColab(false);
    }
  };

  const handleStopColab = async () => {
    setStoppingColab(true);
    try {
      const res = await api.stopColab();
      setColabStatusText(res.message);
      onHealthRefresh();
    } catch (err) {
      setColabStatusText(err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingColab(false);
    }
  };

  const authCmd = "colab usage";

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-sm">
      <div className="w-full max-w-lg h-full bg-[#14161b] border-l border-zinc-800 flex flex-col">
        <div className="flex items-center justify-between px-5 py-4 border-b border-zinc-800">
          <h2 className="text-base font-semibold text-zinc-100">Settings</h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-5 text-sm">
          {/* Google Colab GPU Card */}
          <div className="rounded-2xl border border-zinc-800 bg-[#0c0d10] p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Zap className="w-4 h-4 text-amber-400" />
                <span className="font-semibold text-zinc-100">
                  Google Colab GPU (Your Sub)
                </span>
              </div>
              <span
                className={`text-xs px-2 py-0.5 rounded-md font-medium ${
                  health?.colab_session_running
                    ? "bg-emerald-500/15 text-emerald-300"
                    : health?.colab_ready
                    ? "bg-amber-500/15 text-amber-300"
                    : "bg-zinc-800 text-zinc-400"
                }`}
              >
                {health?.colab_session_running
                  ? "Running · Warm"
                  : health?.colab_ready
                  ? "Auto-Wake Ready"
                  : "Not Signed In"}
              </span>
            </div>

            <div className="text-xs text-zinc-400 space-y-1">
              <p>{colabStatusText || health?.colab_message}</p>
              {health?.colab_email && (
                <p className="text-[11px] text-zinc-300">
                  Account: <span className="font-mono">{health.colab_email}</span>
                </p>
              )}
              {health?.colab_usage_summary && (
                <p className="text-[11px] text-zinc-400 font-mono">
                  {health.colab_usage_summary}
                </p>
              )}
            </div>

            {!health?.colab_ready && (
              <div className="rounded-xl border border-amber-500/25 bg-amber-500/5 p-3 space-y-2">
                <p className="text-[11px] text-amber-200">
                  One-time Google sign-in: run this in a terminal, open the link, paste the code back, then click <strong>Check Status &amp; Usage</strong>:
                </p>
                <div className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-[#14161b] px-2.5 py-1.5">
                  <code className="flex-1 text-xs font-mono text-zinc-200">
                    {authCmd}
                  </code>
                  <button
                    type="button"
                    onClick={() => {
                      void navigator.clipboard.writeText(authCmd);
                      setCopiedAuthCmd(true);
                      setTimeout(() => setCopiedAuthCmd(false), 1800);
                    }}
                    className="p-1 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300 cursor-pointer"
                    title="Copy command"
                  >
                    {copiedAuthCmd ? (
                      <Check className="w-3.5 h-3.5 text-emerald-400" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="block space-y-1">
                <span className="text-[11px] font-medium text-zinc-300">
                  GPU Tier
                </span>
                <select
                  value={form.colab_gpu_tier}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      colab_gpu_tier: e.target.value as ColabTierType,
                    })
                  }
                  className="w-full rounded-xl border border-zinc-800 bg-[#14161b] px-2.5 py-2 text-xs text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
                >
                  <option value="L4">L4 (24GB · Recommended)</option>
                  <option value="T4">T4 (16GB · Lowest Units)</option>
                  <option value="A100">A100 (40GB · Fastest)</option>
                </select>
              </label>

              <label className="block space-y-1">
                <div className="flex justify-between text-[11px]">
                  <span className="font-medium text-zinc-300">
                    Auto-Stop After Idle
                  </span>
                  <span className="font-mono text-zinc-400">
                    {form.colab_idle_timeout_min} min
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={15}
                  step={1}
                  value={form.colab_idle_timeout_min}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      colab_idle_timeout_min: parseInt(e.target.value, 10),
                    })
                  }
                  className="w-full accent-amber-400 mt-2"
                />
              </label>
            </div>

            <label className="flex items-center justify-between gap-3 rounded-xl border border-zinc-800/80 bg-[#14161b] px-3 py-2 cursor-pointer">
              <span className="text-[11px] text-zinc-200">
                Cache BandIt Plus, RoFormer &amp; deps in Google Drive
              </span>
              <input
                type="checkbox"
                checked={form.colab_use_drive_cache}
                onChange={(e) =>
                  setForm({ ...form, colab_use_drive_cache: e.target.checked })
                }
                className="h-4 w-4 accent-emerald-500"
              />
            </label>

            <div className="flex flex-wrap items-center gap-2 pt-0.5">
              <button
                type="button"
                disabled={testingColab}
                onClick={() => void handleTestColab()}
                className="min-h-[36px] inline-flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-800 hover:bg-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-100 cursor-pointer"
              >
                {testingColab && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                <span>Check Status &amp; Usage</span>
              </button>

              <button
                type="button"
                disabled={stoppingColab || !health?.colab_session_running}
                onClick={() => void handleStopColab()}
                className="min-h-[36px] inline-flex items-center gap-1.5 rounded-xl border border-red-500/30 bg-red-500/10 hover:bg-red-500/20 disabled:opacity-40 px-3 py-1.5 text-xs font-medium text-red-300 cursor-pointer"
              >
                {stoppingColab ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Power className="w-3.5 h-3.5" />
                )}
                <span>Stop Runtime Now</span>
              </button>
            </div>
          </div>

          {/* Output folder */}
          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-zinc-300">
              Output Folder (Desktop)
            </span>
            <input
              type="text"
              value={form.output_dir}
              onChange={(e) => setForm({ ...form, output_dir: e.target.value })}
              className="w-full rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2.5 text-xs font-mono text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
            />
          </label>

          {/* Speech + SFX model */}
          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-zinc-300">
              Speech + SFX Separation Model
            </span>
            <select
              value={form.speech_sfx_model || "bandit_plus"}
              onChange={(e) =>
                setForm({
                  ...form,
                  speech_sfx_model: e.target.value as SpeechSfxModelType,
                })
              }
              className="w-full rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2.5 text-xs text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
            >
              {(
                health?.speech_sfx_models || [
                  { id: "bandit_plus", label: "BandIt Plus DnR (Fastest GPU · Recommended)" },
                  { id: "dbs_tiger", label: "DBS-TIGER-DnR (1.0M · Experimental)" },
                ]
              ).map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          {/* Speech-Only RoFormer model */}
          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-zinc-300">
              Speech-Only RoFormer Checkpoint
            </span>
            <select
              value={form.speech_only_model}
              onChange={(e) =>
                setForm({ ...form, speech_only_model: e.target.value })
              }
              className="w-full rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2.5 text-xs text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
            >
              {(health?.speech_only_models || [form.speech_only_model]).map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>

          {/* SFX Gain slider */}
          <label className="block space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="font-medium text-zinc-300">
                SFX Level (in Speech + SFX mode)
              </span>
              <span className="font-mono text-zinc-400">
                {Math.round(form.sfx_gain * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={form.sfx_gain}
              onChange={(e) =>
                setForm({ ...form, sfx_gain: parseFloat(e.target.value) })
              }
              className="w-full accent-emerald-500"
            />
          </label>

          {/* Browser cookies */}
          <label className="block space-y-1.5">
            <span className="text-xs font-medium text-zinc-300">
              YouTube Browser Cookies (fixes sign-in / bot checks)
            </span>
            <select
              value={form.cookies_browser}
              onChange={(e) =>
                setForm({ ...form, cookies_browser: e.target.value })
              }
              className="w-full rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2.5 text-xs text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
            >
              <option value="">None (default)</option>
              <option value="firefox">Firefox</option>
              <option value="chrome">Google Chrome</option>
              <option value="chromium">Chromium</option>
              <option value="brave">Brave</option>
            </select>
          </label>

          {/* Toggles */}
          <div className="space-y-2.5 pt-1">
            {[
              {
                key: "loudnorm" as const,
                label: "Loudness normalization (EBU R128 -16 LUFS)",
              },
              {
                key: "keep_source_cache" as const,
                label: "Cache downloaded video for instant preset re-runs",
              },
              {
                key: "keep_stems" as const,
                label: "Save separate Speech / SFX / Music FLAC stems",
              },
            ].map((item) => (
              <label
                key={item.key}
                className="flex items-center justify-between gap-3 rounded-xl border border-zinc-800/80 bg-[#0c0d10] px-3.5 py-2.5 cursor-pointer"
              >
                <span className="text-xs text-zinc-200">{item.label}</span>
                <input
                  type="checkbox"
                  checked={form[item.key]}
                  onChange={(e) =>
                    setForm({ ...form, [item.key]: e.target.checked })
                  }
                  className="h-4 w-4 accent-emerald-500"
                />
              </label>
            ))}
          </div>

          {/* Phone / LAN security */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-zinc-300">
                Optional LAN PIN Lock
              </span>
              <input
                type="password"
                placeholder="Empty = no PIN"
                value={form.pin_code}
                onChange={(e) => setForm({ ...form, pin_code: e.target.value })}
                className="w-full rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2 text-xs text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
              />
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-medium text-zinc-300">
                Custom / Tailscale URL
              </span>
              <input
                type="text"
                placeholder="Auto-detected LAN IP"
                value={form.public_url}
                onChange={(e) =>
                  setForm({ ...form, public_url: e.target.value })
                }
                className="w-full rounded-xl border border-zinc-800 bg-[#0c0d10] px-3 py-2 text-xs text-zinc-100 focus:border-emerald-500/70 focus:outline-none"
              />
            </label>
          </div>
        </div>

        <div className="px-5 py-4 border-t border-zinc-800 flex items-center justify-between gap-3">
          <span className="text-xs text-emerald-400">
            {savedNotice ? "Settings saved!" : ""}
          </span>
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleSave()}
            className="min-h-[42px] inline-flex items-center gap-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 px-5 py-2 text-sm font-semibold text-zinc-950 cursor-pointer"
          >
            {saving ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Save className="w-4 h-4" />
            )}
            <span>Save Settings</span>
          </button>
        </div>
      </div>
    </div>
  );
};
