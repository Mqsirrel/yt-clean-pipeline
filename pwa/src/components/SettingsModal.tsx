import { useState } from "react";
import { CheckCircle2, Cloud, Cpu, Download, HardDrive, Loader2, Trash2, X } from "lucide-react";
import { checkSpaceHealth } from "../lib/hfSpace.ts";
import type { CacheCheckResult, OfflineModelId } from "../workers/separator.worker.ts";

interface Props {
  open: boolean;
  onClose: () => void;
  hfSpaceUrl: string;
  hfToken: string;
  onSaveHf: (spaceUrl: string, token: string) => void;
  cacheStatus: CacheCheckResult;
  onPrefetchModel: (model: OfflineModelId) => Promise<void>;
  prefetchState: { model: OfflineModelId | null; pct: number };
  storageSummary: { count: number; totalBytes: number };
  onClearLibrary: () => Promise<void>;
}

export function SettingsModal({
  open,
  onClose,
  hfSpaceUrl,
  hfToken,
  onSaveHf,
  cacheStatus,
  onPrefetchModel,
  prefetchState,
  storageSummary,
  onClearLibrary,
}: Props) {
  const [urlInput, setUrlInput] = useState(hfSpaceUrl);
  const [tokenInput, setTokenInput] = useState(hfToken);
  const [testing, setTesting] = useState(false);
  const [testMsg, setTestMsg] = useState<{ ok: boolean; text: string } | null>(null);

  if (!open) return null;

  const handleTest = async () => {
    setTesting(true);
    setTestMsg(null);
    const res = await checkSpaceHealth(urlInput, tokenInput);
    setTesting(false);
    if (res.normalizedUrl) {
      setUrlInput(res.normalizedUrl);
      onSaveHf(res.normalizedUrl, tokenInput.trim());
    }
    setTestMsg({ ok: res.ok, text: res.message });
  };

  const handleSave = () => {
    onSaveHf(urlInput.trim(), tokenInput.trim());
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-black/75 p-0 backdrop-blur-sm sm:items-center sm:p-4">
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-t-3xl border border-zinc-800 bg-[#14161b] p-5 shadow-2xl sm:rounded-3xl">
        <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
          <h2 className="text-base font-semibold text-zinc-100">Settings & Offline Models</h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Free HF ZeroGPU section */}
        <div className="mt-4 space-y-3 rounded-2xl border border-zinc-800/80 bg-[#0e1014] p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Cloud className="h-4 w-4 text-amber-400" />
            <span>Free Hugging Face ZeroGPU (H200 / Blackwell)</span>
          </div>
          <p className="text-xs leading-relaxed text-zinc-400">
            Deploy <code className="text-zinc-300">hf-space/</code> to your free Hugging Face Space
            (no credit card), then paste <code className="text-zinc-300">username/space-name</code>{" "}
            or the full <code className="text-zinc-300">.hf.space</code> URL below.
          </p>

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">Space URL</label>
            <input
              type="text"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="e.g. mqsirrel/yt-clean-gpu or https://...hf.space"
              className="w-full rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">
              HF Read Token <span className="text-zinc-500">(optional · higher daily quota)</span>
            </label>
            <input
              type="password"
              value={tokenInput}
              onChange={(e) => setTokenInput(e.target.value)}
              placeholder="hf_..."
              className="w-full rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => void handleTest()}
              disabled={testing}
              className="flex items-center gap-1.5 rounded-xl bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
            >
              {testing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Test Connection
            </button>
            <button
              type="button"
              onClick={handleSave}
              className="ml-auto rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
            >
              Save
            </button>
          </div>

          {testMsg && (
            <p
              className={`text-xs ${testMsg.ok ? "text-emerald-400" : "text-rose-400"}`}
            >
              {testMsg.text}
            </p>
          )}
        </div>

        {/* Offline On-Device Models */}
        <div className="mt-4 space-y-3 rounded-2xl border border-zinc-800/80 bg-[#0e1014] p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Cpu className="h-4 w-4 text-emerald-400" />
              <span>Offline Airplane-Mode Models</span>
            </div>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                cacheStatus.webgpu
                  ? "bg-emerald-500/15 text-emerald-300"
                  : "bg-zinc-800 text-zinc-400"
              }`}
            >
              {cacheStatus.webgpu ? "WebGPU Ready" : "WASM Mode"}
            </span>
          </div>

          {(
            [
              {
                id: "mrx" as const,
                name: "MRX-DnR (Fast · 3× realtime)",
                size: "31 MB",
                cached: cacheStatus.mrx,
              },
              {
                id: "tiger" as const,
                name: "TIGER-DnR (HQ · 7.3 MB · WebGPU)",
                size: "7.3 MB",
                cached: cacheStatus.tiger,
              },
            ] as const
          ).map((m) => (
            <div
              key={m.id}
              className="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-900/70 px-3 py-2.5"
            >
              <div>
                <p className="text-xs font-semibold text-zinc-100">{m.name}</p>
                <p className="text-[11px] text-zinc-500">
                  {m.size} · {m.cached ? "Cached for offline use" : "Not cached yet"}
                </p>
              </div>
              {m.cached ? (
                <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-400">
                  <CheckCircle2 className="h-4 w-4" />
                  Ready
                </span>
              ) : (
                <button
                  type="button"
                  disabled={prefetchState.model !== null}
                  onClick={() => void onPrefetchModel(m.id)}
                  className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/15 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
                >
                  {prefetchState.model === m.id ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      {prefetchState.pct}%
                    </>
                  ) : (
                    <>
                      <Download className="h-3.5 w-3.5" />
                      Cache
                    </>
                  )}
                </button>
              )}
            </div>
          ))}
        </div>

        {/* Storage Management */}
        <div className="mt-4 flex items-center justify-between rounded-2xl border border-zinc-800/80 bg-[#0e1014] px-4 py-3">
          <div className="flex items-center gap-2.5 text-xs text-zinc-300">
            <HardDrive className="h-4 w-4 text-zinc-400" />
            <span>
              Offline Library: {storageSummary.count} item(s) ·{" "}
              {(storageSummary.totalBytes / (1024 * 1024)).toFixed(1)} MB
            </span>
          </div>
          {storageSummary.count > 0 && (
            <button
              type="button"
              onClick={() => void onClearLibrary()}
              className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium text-rose-400 hover:bg-rose-500/10"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
