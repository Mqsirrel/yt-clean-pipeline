import { useEffect, useMemo, useRef, useState } from "react";
import { Download, RotateCcw, Share2, X } from "lucide-react";
import { logDiag } from "../lib/diagnostics.ts";
import { MESSAGES, type Language } from "../lib/i18n.ts";
import type { OfflineLibraryItem } from "../lib/offlineLibrary.ts";
import { formatEngineDisplay, formatPresetDisplay } from "../lib/smartRouter.ts";
import { trackTelemetry } from "../lib/telemetry.ts";
import { shareOrDownloadItem } from "./OfflineLibrary.tsx";

interface Props {
  item: OfflineLibraryItem | null;
  originalFile: File | null;
  lang: Language;
  onClose: () => void;
  onCleanAnother?: () => void;
}

type CleanSourceKind = "sw" | "blob" | "memblob";

function initialCleanSourceKind(): CleanSourceKind {
  if (typeof navigator !== "undefined" && Boolean(navigator.serviceWorker?.controller)) {
    return "sw";
  }
  return "blob";
}

export function PlayerModal({ item, originalFile, lang, onClose, onCleanAnother }: Props) {
  const [mode, setMode] = useState<"clean" | "original">("clean");
  const [cleanSrcKind, setCleanSrcKind] = useState<CleanSourceKind>(initialCleanSourceKind);
  const [memCleanUrl, setMemCleanUrl] = useState<string>("");
  const mediaRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);
  const memRequestingRef = useRef(false);
  const t = MESSAGES[lang];

  const swCleanUrl = useMemo(() => {
    if (!item) return "";
    const rel = `./__local_media__/${encodeURIComponent(item.id)}`;
    return typeof window !== "undefined" ? new URL(rel, window.location.href).href : rel;
  }, [item]);

  const blobCleanUrl = useMemo(() => {
    if (!item) return "";
    const mimeType = item.mimeType || (item.hasVideo ? "video/mp4" : "audio/mp4");
    const typedBlob = item.blob.type ? item.blob : new Blob([item.blob], { type: mimeType });
    return URL.createObjectURL(typedBlob);
  }, [item]);

  const origUrl = useMemo(
    () => (originalFile ? URL.createObjectURL(originalFile) : ""),
    [originalFile]
  );

  useEffect(() => {
    setMode("clean");
    setCleanSrcKind(initialCleanSourceKind());
    memRequestingRef.current = false;
    setMemCleanUrl("");
  }, [item?.id]);

  useEffect(() => {
    if (!item) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [item, onClose]);

  useEffect(() => {
    return () => {
      if (blobCleanUrl) URL.revokeObjectURL(blobCleanUrl);
    };
  }, [blobCleanUrl]);

  useEffect(() => {
    return () => {
      if (memCleanUrl) URL.revokeObjectURL(memCleanUrl);
    };
  }, [memCleanUrl]);

  useEffect(() => {
    return () => {
      if (origUrl) URL.revokeObjectURL(origUrl);
    };
  }, [origUrl]);

  if (!item) return null;

  const canAB = Boolean(origUrl);
  const cleanUrl =
    cleanSrcKind === "sw"
      ? swCleanUrl
      : cleanSrcKind === "memblob" && memCleanUrl
        ? memCleanUrl
        : blobCleanUrl;
  const activeUrl = mode === "original" && canAB ? origUrl : cleanUrl;
  const activeSrcKind =
    mode === "original" && canAB
      ? "original"
      : cleanSrcKind === "memblob" && !memCleanUrl
        ? "blob"
        : cleanSrcKind;
  const canNativeShare = typeof navigator !== "undefined" && "share" in navigator;

  const handleMediaError = (mediaKind: "video" | "audio", el: HTMLMediaElement) => {
    const code = el.error?.code ?? null;
    const errMessage = el.error?.message ?? "";
    const networkState = el.networkState;
    const readyState = el.readyState;

    logDiag("player_media_error", {
      code,
      mode,
      srcKind: activeSrcKind,
      hasVideo: item.hasVideo,
      sizeMb: Number((item.blob.size / 1048576).toFixed(2)),
      blobType: item.blob.type || "",
      networkState,
      readyState,
      errMessage: errMessage ? errMessage.slice(0, 80) : undefined,
    });
    trackTelemetry("player_media_error", {
      mediaType: mediaKind,
      sizeBytes: item.blob.size,
      durationSec: item.durationSec,
      errorMsg: `${mediaKind}_err_code=${code ?? "?"} mode=${mode} src=${activeSrcKind}${
        errMessage ? ` ${errMessage.slice(0, 80)}` : ""
      }`,
      mode,
      srcKind: activeSrcKind,
      blobType: item.blob.type || "",
      networkState,
      readyState,
    });

    if (mode === "clean") {
      if (cleanSrcKind === "sw") {
        logDiag("player_src_fallback", {
          from: "sw",
          to: "blob",
          reason: `code_${code ?? "?"}`,
        });
        setCleanSrcKind("blob");
      } else if (
        cleanSrcKind === "blob" &&
        !memRequestingRef.current &&
        item.blob.size > 0 &&
        item.blob.size <= 80 * 1024 * 1024
      ) {
        memRequestingRef.current = true;
        const mimeType =
          item.mimeType || item.blob.type || (item.hasVideo ? "video/mp4" : "audio/mp4");
        void item.blob
          .arrayBuffer()
          .then((buf) => {
            const nextUrl = URL.createObjectURL(new Blob([buf], { type: mimeType }));
            logDiag("player_src_fallback", {
              from: "blob",
              to: "memblob",
              reason: `code_${code ?? "?"}`,
            });
            setMemCleanUrl(nextUrl);
            setCleanSrcKind("memblob");
          })
          .catch(() => {
            memRequestingRef.current = false;
          });
      }
    }
  };

  const switchMode = (next: "clean" | "original") => {
    if (next === mode) return;
    const el = mediaRef.current;
    const curTime = el ? el.currentTime : 0;
    const wasPlaying = el ? !el.paused : false;
    setMode(next);
    requestAnimationFrame(() => {
      const nextEl = mediaRef.current;
      if (!nextEl) return;
      const applyPosition = () => {
        if (curTime > 0 && Number.isFinite(curTime)) {
          try {
            nextEl.currentTime = curTime;
          } catch {
            // Ignore seek before metadata
          }
        }
        if (wasPlaying) void nextEl.play().catch(() => {});
      };
      nextEl.load();
      if (nextEl.readyState >= 1) {
        applyPosition();
      } else {
        nextEl.addEventListener("loadedmetadata", applyPosition, { once: true });
      }
    });
  };

  return (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex items-end justify-center bg-[#1A1915]/55 p-0 backdrop-blur-xs sm:items-center sm:p-4"
    >
      <div className="w-full max-w-xl overflow-hidden rounded-t-3xl border border-[var(--border-hairline)] bg-[var(--bg-card)] shadow-2xl sm:rounded-3xl">
        <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-5 py-4">
          <div className="min-w-0 pe-3">
            <h3 className="font-serif-editorial truncate text-lg font-semibold text-[var(--ink-primary)]">
              {item.title}
            </h3>
            <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
              {formatEngineDisplay(item.engine, lang)} · {formatPresetDisplay(item.preset, lang)}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={t.closePlayerAria}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] sm:pb-5">
          {canAB && (
            <div className="mb-3.5 space-y-1.5">
              <div className="flex rounded-xl bg-[var(--bg-subtle)] p-1">
                <button
                  type="button"
                  onClick={() => switchMode("clean")}
                  className={`min-h-[38px] flex-1 rounded-lg text-xs font-semibold transition ${
                    mode === "clean"
                      ? "bg-[var(--accent)] text-[var(--accent-ink)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {t.musicRemoved}
                </button>
                <button
                  type="button"
                  onClick={() => switchMode("original")}
                  className={`min-h-[38px] flex-1 rounded-lg text-xs font-semibold transition ${
                    mode === "original"
                      ? "bg-[var(--btn-dark)] text-[var(--btn-dark-ink)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  {t.original}
                </button>
              </div>
              <p className="text-center text-[11px] text-[var(--ink-muted)]">{t.abHint}</p>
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
              preload="metadata"
              onError={(e) => handleMediaError("video", e.currentTarget)}
              className="max-h-[52vh] w-full rounded-2xl bg-[#1A1915]"
            />
          ) : (
            <div className="rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-4">
              <audio
                ref={(el) => {
                  mediaRef.current = el;
                }}
                src={activeUrl}
                controls
                preload="metadata"
                onError={(e) => handleMediaError("audio", e.currentTarget)}
                className="w-full"
              />
            </div>
          )}

          <div className="mt-4 flex flex-col gap-2.5 sm:flex-row">
            <button
              type="button"
              onClick={() => {
                trackTelemetry("export_saved", {
                  mediaType: item.hasVideo ? "video" : "audio",
                  outputSizeBytes: item.blob.size,
                  durationSec: item.durationSec,
                  model: item.engine,
                  preset: item.preset,
                });
                void shareOrDownloadItem(item);
              }}
              className="flex min-h-[46px] flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--accent)] px-4 py-2.5 text-sm font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)] active:scale-[0.99]"
            >
              {canNativeShare ? (
                <>
                  <Share2 className="h-4 w-4" />
                  {t.saveToPhotos}
                </>
              ) : (
                <>
                  <Download className="h-4 w-4" />
                  {t.downloadClean}
                </>
              )}
            </button>
            {onCleanAnother && (
              <button
                type="button"
                onClick={onCleanAnother}
                className="flex min-h-[46px] items-center justify-center gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2.5 text-sm font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
              >
                <RotateCcw className="h-4 w-4" />
                {t.cleanAnother}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
