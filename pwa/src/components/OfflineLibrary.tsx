import { useEffect, useState } from "react";
import { Download, Film, Music, Play, Share2, Trash2 } from "lucide-react";
import { MESSAGES, type Language } from "../lib/i18n.ts";
import type { OfflineLibraryItem } from "../lib/offlineLibrary.ts";
import {
  formatEngineDisplay,
  formatPresetDisplay,
  formatRelativeTime,
} from "../lib/smartRouter.ts";

interface Props {
  items: OfflineLibraryItem[];
  lang: Language;
  onPlay: (item: OfflineLibraryItem) => void;
  onDelete: (id: string) => void;
}

export function formatBytes(bytes: number, lang: Language = "en"): string {
  const kb = lang === "ar" ? "ك.ب" : "KB";
  const mb = lang === "ar" ? "م.ب" : "MB";
  if (!bytes || !Number.isFinite(bytes)) return `0 ${kb}`;
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} ${kb}`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} ${mb}`;
}

export function formatDuration(sec: number): string {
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

export function OfflineLibrary({ items, lang, onPlay, onDelete }: Props) {
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const t = MESSAGES[lang];

  useEffect(() => {
    if (!confirmId) return;
    const timer = window.setTimeout(() => setConfirmId(null), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmId]);

  if (items.length === 0) {
    return (
      <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-5 py-8 text-center shadow-[var(--shadow-card)]">
        <p className="text-sm font-medium text-[var(--ink-primary)]">{t.noSavedVideos}</p>
        <p className="mx-auto mt-1 max-w-sm text-xs leading-relaxed text-[var(--ink-secondary)]">
          {t.noSavedVideosDesc}
        </p>
      </div>
    );
  }

  const canNativeShare = typeof navigator !== "undefined" && "share" in navigator;

  return (
    <div className="space-y-3">
      {items.map((item) => {
        const isConfirming = confirmId === item.id;
        const duration = formatDuration(item.durationSec);
        const relTime = formatRelativeTime(item.createdAt, Date.now(), lang);

        return (
          <div
            key={item.id}
            className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-card)] p-4 shadow-[var(--shadow-card)] transition hover:border-[var(--border-strong)]"
          >
            <div className="flex items-start justify-between gap-3">
              <button
                type="button"
                onClick={() => onPlay(item)}
                className="flex min-w-0 flex-1 items-start gap-3 text-start"
              >
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[var(--accent-soft)] text-[var(--accent)]">
                  {item.hasVideo ? <Film className="h-5 w-5" /> : <Music className="h-5 w-5" />}
                </div>
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-[var(--ink-primary)]">
                    {item.title}
                  </p>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-[var(--ink-secondary)] tabular-nums">
                    <span className="rounded-md bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-primary)]">
                      {formatEngineDisplay(item.engine, lang)}
                    </span>
                    <span>{formatPresetDisplay(item.preset, lang)}</span>
                    {duration && <span>· {duration}</span>}
                    <span>· {formatBytes(item.sizeBytes, lang)}</span>
                    {relTime && <span>· {relTime}</span>}
                  </div>
                </div>
              </button>

              {isConfirming ? (
                <button
                  type="button"
                  onClick={() => {
                    setConfirmId(null);
                    onDelete(item.id);
                  }}
                  className="shrink-0 rounded-lg border border-[var(--error-border)] bg-[var(--error-soft)] px-2.5 py-1.5 text-xs font-semibold text-[var(--error-ink)] transition"
                >
                  {t.deleteConfirm}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => setConfirmId(item.id)}
                  aria-label={t.deleteAria(item.title)}
                  className="shrink-0 rounded-lg p-2 text-[var(--ink-muted)] transition hover:bg-[var(--error-soft)] hover:text-[var(--error-ink)]"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
            </div>

            <div className="mt-3.5 flex gap-2.5">
              <button
                type="button"
                onClick={() => onPlay(item)}
                className="flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--bg-subtle)] px-3 py-2 text-xs font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)] active:scale-[0.99]"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                {t.play}
              </button>
              <button
                type="button"
                onClick={() => void shareOrDownloadItem(item)}
                className="flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--btn-dark)] px-3 py-2 text-xs font-semibold text-[var(--btn-dark-ink)] transition hover:bg-[var(--btn-dark-hover)] active:scale-[0.99]"
              >
                {canNativeShare ? (
                  <>
                    <Share2 className="h-3.5 w-3.5" />
                    {t.saveToPhotos}
                  </>
                ) : (
                  <>
                    <Download className="h-3.5 w-3.5" />
                    {t.download}
                  </>
                )}
              </button>
            </div>
          </div>
        );
      })}
    </div>
  );
}
