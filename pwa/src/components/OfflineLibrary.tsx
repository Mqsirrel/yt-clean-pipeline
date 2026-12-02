import { useEffect, useMemo, useState } from "react";
import {
  Check,
  Download,
  Film,
  Loader2,
  Music,
  Pencil,
  Play,
  Search,
  Share2,
  Trash2,
  X,
} from "lucide-react";
import { MESSAGES, type Language } from "../lib/i18n.ts";
import { extractCompressedAudio } from "../lib/media.ts";
import { getLibraryItemBlob, type OfflineLibraryItem } from "../lib/offlineLibrary.ts";
import {
  formatEngineDisplay,
  formatPresetDisplay,
  formatRelativeTime,
} from "../lib/smartRouter.ts";

type SortMode = "newest" | "largest" | "longest";

interface Props {
  items: OfflineLibraryItem[];
  lang: Language;
  onPlay: (item: OfflineLibraryItem) => void;
  onDelete: (id: string) => void;
  onRename?: (id: string, newTitle: string) => void;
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

async function shareOrDownloadBlob(
  blob: Blob,
  filename: string,
  mimeType: string,
  title: string
): Promise<void> {
  const file = new File([blob], filename, { type: mimeType });
  if (
    typeof navigator !== "undefined" &&
    typeof navigator.share === "function" &&
    typeof navigator.canShare === "function" &&
    navigator.canShare({ files: [file] })
  ) {
    try {
      await navigator.share({
        files: [file],
        title,
      });
      return;
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        return;
      }
    }
  }

  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export async function shareOrDownloadItem(item: OfflineLibraryItem): Promise<void> {
  const blob = await getLibraryItemBlob(item);
  await shareOrDownloadBlob(blob, item.filename, item.mimeType, item.title);
}

export function OfflineLibrary({ items, lang, onPlay, onDelete, onRename }: Props) {
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortMode>("newest");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState("");
  const [extractingId, setExtractingId] = useState<string | null>(null);
  const t = MESSAGES[lang];

  useEffect(() => {
    if (!confirmId) return;
    const timer = window.setTimeout(() => setConfirmId(null), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmId]);

  const visibleItems = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? items.filter(
          (it) =>
            it.title.toLowerCase().includes(q) ||
            it.preset.toLowerCase().includes(q) ||
            it.engine.toLowerCase().includes(q)
        )
      : items;
    if (sortBy === "newest") return filtered;
    const copy = [...filtered];
    if (sortBy === "largest") {
      copy.sort((a, b) => (b.sizeBytes || 0) - (a.sizeBytes || 0));
    } else if (sortBy === "longest") {
      copy.sort((a, b) => (b.durationSec || 0) - (a.durationSec || 0));
    }
    return copy;
  }, [items, query, sortBy]);

  if (items.length === 0) {
    return (
      <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-5 py-6 text-center shadow-[var(--shadow-card)]">
        <p className="text-sm text-[var(--ink-secondary)]">{t.noSavedVideos}</p>
      </div>
    );
  }

  const canNativeShare = typeof navigator !== "undefined" && "share" in navigator;

  const handleExtractAudio = async (item: OfflineLibraryItem) => {
    if (extractingId) return;
    setExtractingId(item.id);
    try {
      const blob = await getLibraryItemBlob(item);
      const file = new File([blob], item.filename, { type: item.mimeType });
      const res = await extractCompressedAudio(file);
      await shareOrDownloadBlob(
        res.audioBlob,
        `${item.title} [clean].m4a`,
        "audio/mp4",
        `${item.title} Audio`
      );
    } catch {
      // Ignore user abort / unsupported format
    } finally {
      setExtractingId(null);
    }
  };

  return (
    <div className="space-y-3">
      {items.length >= 2 && (
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative min-w-[160px] flex-1">
            <Search className="pointer-events-none absolute start-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t.libSearchPlaceholder}
              className="min-h-[38px] w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] pe-3 ps-8 text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
            />
          </div>
          <div className="flex rounded-xl bg-[var(--bg-subtle)] p-0.5 text-[11px]">
            {(
              [
                { id: "newest" as const, label: t.libSortNewest },
                { id: "largest" as const, label: t.libSortLargest },
                { id: "longest" as const, label: t.libSortLongest },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setSortBy(opt.id)}
                className={`min-h-[32px] rounded-lg px-2.5 font-medium transition ${
                  sortBy === opt.id
                    ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {visibleItems.map((item) => {
        const isConfirming = confirmId === item.id;
        const isEditing = editingId === item.id;
        const isExtracting = extractingId === item.id;
        const duration = formatDuration(item.durationSec);
        const relTime = formatRelativeTime(item.createdAt, Date.now(), lang);

        return (
          <div
            key={item.id}
            className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-card)] p-4 shadow-[var(--shadow-card)] transition hover:border-[var(--border-strong)]"
          >
            <div className="flex items-start justify-between gap-3">
              {isEditing ? (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (editValue.trim() && onRename) {
                      onRename(item.id, editValue.trim());
                    }
                    setEditingId(null);
                  }}
                  className="flex min-w-0 flex-1 items-center gap-2"
                >
                  <input
                    type="text"
                    autoFocus
                    value={editValue}
                    onChange={(e) => setEditValue(e.target.value)}
                    className="min-h-[36px] min-w-0 flex-1 rounded-lg border border-[var(--accent)] bg-[var(--bg-canvas)] px-2.5 text-sm text-[var(--ink-primary)] focus:outline-none"
                  />
                  <button
                    type="submit"
                    className="rounded-lg bg-[var(--accent)] p-2 text-[var(--accent-ink)]"
                  >
                    <Check className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingId(null)}
                    className="rounded-lg p-2 text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)]"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </form>
              ) : (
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
              )}

              {!isEditing && (
                <div className="flex shrink-0 items-center gap-1">
                  {onRename && (
                    <button
                      type="button"
                      onClick={() => {
                        setEditingId(item.id);
                        setEditValue(item.title);
                      }}
                      aria-label={t.libRenameAria}
                      className="rounded-lg p-2 text-[var(--ink-muted)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                  )}
                  {isConfirming ? (
                    <button
                      type="button"
                      onClick={() => {
                        setConfirmId(null);
                        onDelete(item.id);
                      }}
                      className="rounded-lg border border-[var(--error-border)] bg-[var(--error-soft)] px-2.5 py-1.5 text-xs font-semibold text-[var(--error-ink)] transition"
                    >
                      {t.deleteConfirm}
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmId(item.id)}
                      aria-label={t.deleteAria(item.title)}
                      className="rounded-lg p-2 text-[var(--ink-muted)] transition hover:bg-[var(--error-soft)] hover:text-[var(--error-ink)]"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="mt-3.5 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onPlay(item)}
                className="flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--bg-subtle)] px-3 py-2 text-xs font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)] active:scale-[0.99]"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                {t.play}
              </button>
              {item.hasVideo && (
                <button
                  type="button"
                  disabled={isExtracting}
                  onClick={() => void handleExtractAudio(item)}
                  className="flex min-h-[44px] items-center justify-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-50"
                >
                  {isExtracting ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      {t.libExtractingAudio}
                    </>
                  ) : (
                    <>
                      <Music className="h-3.5 w-3.5 text-[var(--accent)]" />
                      {t.libSaveAudioBtn}
                    </>
                  )}
                </button>
              )}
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
