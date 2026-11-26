import { useEffect, useMemo, useRef, useState } from "react";
import { Share2, X } from "lucide-react";
import type { OfflineLibraryItem } from "../lib/offlineLibrary.ts";
import { shareOrDownloadItem } from "./OfflineLibrary.tsx";

interface Props {
  item: OfflineLibraryItem | null;
  originalFile: File | null;
  onClose: () => void;
}

export function PlayerModal({ item, originalFile, onClose }: Props) {
  const [mode, setMode] = useState<"clean" | "original">("clean");
  const mediaRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);

  const cleanUrl = useMemo(() => (item ? URL.createObjectURL(item.blob) : ""), [item]);
  const origUrl = useMemo(
    () => (originalFile ? URL.createObjectURL(originalFile) : ""),
    [originalFile]
  );

  useEffect(() => {
    setMode("clean");
  }, [item?.id]);

  useEffect(() => {
    return () => {
      if (cleanUrl) URL.revokeObjectURL(cleanUrl);
    };
  }, [cleanUrl]);

  useEffect(() => {
    return () => {
      if (origUrl) URL.revokeObjectURL(origUrl);
    };
  }, [origUrl]);

  if (!item) return null;

  const canAB = Boolean(origUrl && item.filename.startsWith(originalFile?.name.replace(/\.[^.]+$/, "") || "__none__"));
  const activeUrl = mode === "original" && canAB ? origUrl : cleanUrl;

  const switchMode = (next: "clean" | "original") => {
    if (next === mode) return;
    const el = mediaRef.current;
    const curTime = el ? el.currentTime : 0;
    const wasPlaying = el ? !el.paused : false;
    setMode(next);
    requestAnimationFrame(() => {
      const nextEl = mediaRef.current;
      if (nextEl) {
        nextEl.currentTime = curTime;
        if (wasPlaying) void nextEl.play().catch(() => {});
      }
    });
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
      <div className="w-full max-w-xl overflow-hidden rounded-3xl border border-zinc-800 bg-[#14161b] shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <div className="min-w-0 pr-3">
            <p className="truncate text-sm font-semibold text-zinc-100">{item.title}</p>
            <p className="text-[11px] text-zinc-400">
              {item.engine} · {item.preset}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl p-2 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-4">
          {canAB && (
            <div className="mb-3 flex rounded-xl bg-zinc-900 p-1">
              <button
                type="button"
                onClick={() => switchMode("clean")}
                className={`flex-1 rounded-lg py-1.5 text-xs font-semibold transition ${
                  mode === "clean"
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Cleaned (Music Removed)
              </button>
              <button
                type="button"
                onClick={() => switchMode("original")}
                className={`flex-1 rounded-lg py-1.5 text-xs font-semibold transition ${
                  mode === "original"
                    ? "bg-amber-500 text-zinc-950"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Original
              </button>
            </div>
          )}

          {item.hasVideo ? (
            <video
              ref={(el) => {
                mediaRef.current = el;
              }}
              src={activeUrl}
              controls
              playsInline
              className="max-h-[55vh] w-full rounded-2xl bg-black"
            />
          ) : (
            <audio
              ref={(el) => {
                mediaRef.current = el;
              }}
              src={activeUrl}
              controls
              className="w-full"
            />
          )}

          <div className="mt-4 flex gap-2">
            <button
              type="button"
              onClick={() => void shareOrDownloadItem(item)}
              className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-zinc-950 hover:bg-emerald-400"
            >
              <Share2 className="h-4 w-4" />
              Save to Photos / Files
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
