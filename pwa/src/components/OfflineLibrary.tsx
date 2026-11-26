import { Download, Film, Music, Play, Share2, Trash2 } from "lucide-react";
import type { OfflineLibraryItem } from "../lib/offlineLibrary.ts";

interface Props {
  items: OfflineLibraryItem[];
  onPlay: (item: OfflineLibraryItem) => void;
  onDelete: (id: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(sec: number): string {
  if (!sec || !Number.isFinite(sec)) return "";
  const total = Math.round(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

export async function shareOrDownloadItem(item: OfflineLibraryItem): Promise<void> {
  const file = new File([item.blob], item.filename, { type: item.mimeType });
  if (
    typeof navigator !== "undefined" &&
    typeof navigator.share === "function" &&
    typeof navigator.canShare === "function" &&
    navigator.canShare({ files: [file] })
  ) {
    try {
      await navigator.share({
        files: [file],
        title: item.title,
      });
      return;
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        return;
      }
    }
  }

  const url = URL.createObjectURL(item.blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = item.filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export function OfflineLibrary({ items, onPlay, onDelete }: Props) {
  if (items.length === 0) {
    return (
      <div className="rounded-2xl border border-zinc-800/80 bg-[#14161b] px-4 py-8 text-center">
        <p className="text-sm font-medium text-zinc-300">No cleaned videos saved yet</p>
        <p className="mt-1 text-xs text-zinc-500">
          Processed files stay cached here for Airplane Mode playback and 1-tap Save to Photos / Files.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {items.map((item) => (
        <div
          key={item.id}
          className="rounded-2xl border border-zinc-800/90 bg-[#14161b] p-3.5 transition hover:border-zinc-700"
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex min-w-0 items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-500/10 text-emerald-400">
                {item.hasVideo ? <Film className="h-5 w-5" /> : <Music className="h-5 w-5" />}
              </div>
              <div className="min-w-0">
                <p className="truncate text-sm font-semibold text-zinc-100">{item.title}</p>
                <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-zinc-400 tabular-nums">
                  <span className="rounded-md bg-zinc-800 px-1.5 py-0.5 text-zinc-300">
                    {item.engine}
                  </span>
                  <span>{item.preset}</span>
                  {item.durationSec > 0 && <span>· {formatDuration(item.durationSec)}</span>}
                  <span>· {formatBytes(item.sizeBytes)}</span>
                  {item.elapsedSec > 0 && <span>· {item.elapsedSec.toFixed(1)}s</span>}
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onDelete(item.id)}
              aria-label={`Delete ${item.title}`}
              className="rounded-lg p-1.5 text-zinc-500 transition hover:bg-zinc-800 hover:text-rose-400"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-3 flex gap-2">
            <button
              type="button"
              onClick={() => onPlay(item)}
              className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 transition hover:bg-zinc-700 active:scale-[0.99]"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Play Offline
            </button>
            <button
              type="button"
              onClick={() => void shareOrDownloadItem(item)}
              className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-emerald-500 px-3 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 active:scale-[0.99]"
            >
              {"share" in navigator ? (
                <>
                  <Share2 className="h-3.5 w-3.5" />
                  Save to Photos / Files
                </>
              ) : (
                <>
                  <Download className="h-3.5 w-3.5" />
                  Download
                </>
              )}
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}
