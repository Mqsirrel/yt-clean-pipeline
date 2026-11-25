import React, { useEffect, useRef, useState } from "react";
import {
  CheckSquare,
  ClipboardPaste,
  Cpu,
  Loader2,
  Sparkles,
  Square,
  Upload,
  Zap,
} from "lucide-react";
import {
  api,
  EngineType,
  formatDuration,
  PresetType,
  ProbeItem,
  ResolutionType,
} from "../api";

interface Props {
  preset: PresetType;
  engine: EngineType;
  resolution: ResolutionType;
  gpuReady: boolean;
  gpuTier: string;
  onChangePreset: (p: PresetType) => void;
  onChangeEngine: (e: EngineType) => void;
  onChangeResolution: (r: ResolutionType) => void;
  onJobsQueued: () => void;
}

const PRESET_OPTIONS: { id: PresetType; label: string; hint: string }[] = [
  { id: "speech_sfx", label: "Speech + SFX", hint: "Drops music only (BandIt DnR)" },
  { id: "speech_only", label: "Speech Only", hint: "Max clean voice (RoFormer)" },
  { id: "fast_local", label: "Fast Local", hint: "Quick CPU (MDX-Net)" },
];

const RES_OPTIONS: { id: ResolutionType; label: string }[] = [
  { id: "1080p", label: "1080p" },
  { id: "best", label: "4K / Best" },
  { id: "720p", label: "720p" },
  { id: "audio_only", label: "Audio" },
];

function looksLikePlaylist(text: string): boolean {
  const lower = text.toLowerCase();
  return lower.includes("youtube.com/playlist") || (lower.includes("list=") && !lower.includes("v="));
}

function hasValidUrl(text: string): boolean {
  return /https?:\/\/[^\s]+/i.test(text);
}

export const PasteBar: React.FC<Props> = ({
  preset,
  engine,
  resolution,
  gpuReady,
  gpuTier,
  onChangePreset,
  onChangeEngine,
  onChangeResolution,
  onJobsQueued,
}) => {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [dragging, setDragging] = useState(false);
  const [playlistItems, setPlaylistItems] = useState<ProbeItem[] | null>(null);
  const [selectedUrls, setSelectedUrls] = useState<Set<string>>(new Set());
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const sharedHandledRef = useRef(false);

  const submitRawText = async (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    setError("");
    setNotice("");
    setBusy(true);
    try {
      if (looksLikePlaylist(trimmed)) {
        const res = await api.probe(trimmed);
        const usable = res.items.filter((i) => !i.is_live);
        if (usable.length === 0) {
          throw new Error("No downloadable videos found in that playlist.");
        }
        if (usable.length === 1) {
          await api.createJobs({ items: usable, preset, engine, resolution });
          setText("");
          setNotice("Started cleaning automatically.");
          onJobsQueued();
          return;
        }
        setPlaylistItems(usable);
        setSelectedUrls(new Set(usable.map((u) => u.url)));
        return;
      }

      await api.createJobs({ raw_text: trimmed, preset, engine, resolution });
      setText("");
      setPlaylistItems(null);
      setNotice("Queued — cleaning started automatically.");
      onJobsQueued();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  // Handle PWA Web Share Target (?shared_url=... or ?text=...)
  useEffect(() => {
    if (sharedHandledRef.current) return;
    const params = new URLSearchParams(window.location.search);
    const shared = params.get("shared_url") || params.get("url") || params.get("text") || "";
    if (shared && hasValidUrl(shared)) {
      sharedHandledRef.current = true;
      window.history.replaceState({}, "", "/");
      setText(shared);
      void submitRawText(shared);
    }
  }, []);

  const handlePasteEvent = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const pasted = e.clipboardData.getData("text");
    if (!pasted || !hasValidUrl(pasted)) return;
    // Zero-touch: if input was empty, auto-submit immediately after paste
    if (!text.trim()) {
      e.preventDefault();
      setText(pasted);
      void submitRawText(pasted);
    }
  };

  const handleClipboardButton = async () => {
    setError("");
    try {
      const clip = await navigator.clipboard.readText();
      if (!clip || !hasValidUrl(clip)) {
        setError("Clipboard doesn't contain a valid YouTube link.");
        return;
      }
      setText(clip);
      await submitRawText(clip);
    } catch {
      setError("Clipboard access blocked by browser — paste into the box directly.");
    }
  };

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setError("");
    setBusy(true);
    try {
      for (const f of Array.from(files)) {
        await api.uploadFile(f, preset, engine, resolution);
      }
      setNotice(`Uploaded ${files.length} file${files.length > 1 ? "s" : ""} — cleaning started.`);
      onJobsQueued();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const togglePlaylistItem = (url: string) => {
    setSelectedUrls((prev) => {
      const next = new Set(prev);
      if (next.has(url)) next.delete(url);
      else next.add(url);
      return next;
    });
  };

  const submitPlaylistSelection = async () => {
    if (!playlistItems) return;
    const chosen = playlistItems.filter((i) => selectedUrls.has(i.url));
    if (chosen.length === 0) return;
    setBusy(true);
    setError("");
    try {
      await api.createJobs({ items: chosen, preset, engine, resolution });
      setPlaylistItems(null);
      setText("");
      setNotice(`Started cleaning ${chosen.length} videos.`);
      onJobsQueued();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        void handleFiles(e.dataTransfer.files);
      }}
      className={`rounded-2xl border bg-[#14161b] p-4 sm:p-5 transition-colors ${
        dragging
          ? "border-emerald-500 bg-emerald-500/5"
          : "border-zinc-800/90"
      }`}
    >
      <div className="flex flex-col gap-3">
        <div className="flex flex-col sm:flex-row gap-2.5">
          <textarea
            rows={2}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onPaste={handlePasteEvent}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void submitRawText(text);
              }
            }}
            placeholder="Paste any YouTube link, Shorts, playlist, or drop a video file — starts automatically..."
            className="w-full resize-none rounded-xl border border-zinc-800 bg-[#0c0d10] px-3.5 py-3 text-sm sm:text-base text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500/70 focus:outline-none"
          />

          <div className="flex sm:flex-col gap-2 shrink-0">
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                text.trim() ? void submitRawText(text) : void handleClipboardButton()
              }
              className="flex-1 sm:flex-none min-h-[44px] inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 active:bg-emerald-600 disabled:opacity-50 px-5 py-2.5 text-sm font-semibold text-zinc-950 transition cursor-pointer"
            >
              {busy ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : text.trim() ? (
                <Sparkles className="w-4 h-4" />
              ) : (
                <ClipboardPaste className="w-4 h-4" />
              )}
              <span>{text.trim() ? "Clean Video" : "Paste & Clean"}</span>
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              className="min-h-[44px] inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-800 bg-[#1a1d24] hover:bg-zinc-800 px-3.5 py-2 text-xs font-medium text-zinc-300 transition cursor-pointer"
              title="Upload a local video or audio file"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>File</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="video/*,audio/*"
              className="hidden"
              onChange={(e) => void handleFiles(e.target.files)}
            />
          </div>
        </div>

        {/* Inline compact option pills */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-1 text-xs">
          <div className="flex flex-wrap items-center gap-1">
            <span className="text-zinc-500 mr-1">Keep:</span>
            {PRESET_OPTIONS.map((opt) => {
              const active = preset === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  title={opt.hint}
                  onClick={() => onChangePreset(opt.id)}
                  className={`min-h-[32px] px-2.5 py-1 rounded-lg font-medium transition cursor-pointer ${
                    active
                      ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/40"
                      : "bg-zinc-900/80 text-zinc-400 border border-zinc-800 hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-1">
            <span className="text-zinc-500 mr-1">Video:</span>
            {RES_OPTIONS.map((opt) => {
              const active = resolution === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onChangeResolution(opt.id)}
                  className={`min-h-[32px] px-2.5 py-1 rounded-lg font-medium transition cursor-pointer ${
                    active
                      ? "bg-zinc-200 text-zinc-950"
                      : "bg-zinc-900/80 text-zinc-400 border border-zinc-800 hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() =>
              onChangeEngine(engine === "local" ? "auto" : "local")
            }
            className={`min-h-[32px] ml-auto inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border font-medium transition cursor-pointer ${
              engine !== "local" && gpuReady
                ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                : "border-zinc-800 bg-zinc-900/80 text-zinc-400 hover:text-zinc-200"
            }`}
            title="Switch between Auto (Colab GPU auto-wake with Local CPU fallback) and Local CPU"
          >
            {engine === "local" ? (
              <>
                <Cpu className="w-3.5 h-3.5" />
                <span>Local CPU</span>
              </>
            ) : (
              <>
                <Zap className="w-3.5 h-3.5" />
                <span>{gpuReady ? `Auto · Colab ${gpuTier} GPU` : "Auto · CPU Fallback"}</span>
              </>
            )}
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
        {notice && !error && (
          <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
            {notice}
          </div>
        )}

        {/* Playlist expansion checklist */}
        {playlistItems && (
          <div className="mt-1 rounded-xl border border-zinc-800 bg-[#0c0d10] p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-zinc-800/80">
              <div className="text-xs font-medium text-zinc-300">
                Playlist: {playlistItems[0]?.playlist_title || "Videos"} ({selectedUrls.size}/{playlistItems.length} selected)
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setSelectedUrls(
                      selectedUrls.size === playlistItems.length
                        ? new Set()
                        : new Set(playlistItems.map((i) => i.url))
                    )
                  }
                  className="text-xs text-zinc-400 hover:text-zinc-200 cursor-pointer"
                >
                  {selectedUrls.size === playlistItems.length ? "Unselect all" : "Select all"}
                </button>
                <button
                  type="button"
                  onClick={() => setPlaylistItems(null)}
                  className="text-xs text-zinc-500 hover:text-zinc-300 cursor-pointer"
                >
                  Dismiss
                </button>
                <button
                  type="button"
                  disabled={busy || selectedUrls.size === 0}
                  onClick={() => void submitPlaylistSelection()}
                  className="rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 px-3 py-1.5 text-xs font-semibold text-zinc-950 cursor-pointer"
                >
                  Clean Selected ({selectedUrls.size})
                </button>
              </div>
            </div>
            <div className="mt-2 max-h-60 overflow-y-auto divide-y divide-zinc-800/60">
              {playlistItems.map((item) => {
                const checked = selectedUrls.has(item.url);
                return (
                  <button
                    key={item.url}
                    type="button"
                    onClick={() => togglePlaylistItem(item.url)}
                    className="w-full flex items-center gap-3 py-2 px-1 text-left hover:bg-zinc-900/50 rounded cursor-pointer"
                  >
                    {checked ? (
                      <CheckSquare className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                      <Square className="w-4 h-4 text-zinc-600 shrink-0" />
                    )}
                    <span className="flex-1 truncate text-xs text-zinc-200">
                      {item.title}
                    </span>
                    <span className="text-[11px] text-zinc-500 tabular-nums shrink-0">
                      {formatDuration(item.duration_sec)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
