import { useEffect, useMemo, useRef, useState } from "react";
import { Download, Loader2, Radio, X } from "lucide-react";
import { MESSAGES, type Language } from "../lib/i18n.ts";
import { LiveCleanEngine, type LiveCleanStatus } from "../lib/liveCleanEngine.ts";
import { resolveStudioHeroImage } from "./StudioHeroBand.tsx";

interface Props {
  open: boolean;
  file: File | null;
  title: string;
  hasVideo: boolean;
  durationSec: number;
  preset: "speech_sfx" | "speech_only";
  sfxGain: number;
  loudnorm: boolean;
  lang: Language;
  resolvedTheme?: "light" | "dark";
  snowEnabled?: boolean;
  onClose: () => void;
  onSaveCleanCopy: () => void;
}

export function LiveWatchModal({
  open,
  file,
  title,
  hasVideo,
  durationSec,
  preset,
  sfxGain,
  loudnorm,
  lang,
  resolvedTheme = "light",
  snowEnabled = false,
  onClose,
  onSaveCleanCopy,
}: Props) {
  const [mode, setMode] = useState<"clean" | "original">("clean");
  const [status, setStatus] = useState<LiveCleanStatus>("buffering");
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const mediaRef = useRef<HTMLVideoElement | HTMLAudioElement | null>(null);
  const engineRef = useRef<LiveCleanEngine | null>(null);
  const t = MESSAGES[lang];

  const fileUrl = useMemo(() => (open && file ? URL.createObjectURL(file) : ""), [open, file]);

  useEffect(() => {
    return () => {
      if (fileUrl) URL.revokeObjectURL(fileUrl);
    };
  }, [fileUrl]);

  useEffect(() => {
    if (!open || !file || !mediaRef.current) return;
    setMode("clean");
    setStatus("buffering");
    setErrMsg(null);

    const mediaEl = mediaRef.current;
    const engine = new LiveCleanEngine({
      file,
      mediaEl,
      durationSec,
      preset,
      sfxGain,
      loudnorm,
      onStatusChange: (next, msg) => {
        setStatus(next);
        if (msg) setErrMsg(msg);
      },
    });
    engineRef.current = engine;
    engine.start();
    void mediaEl.play().catch(() => {});

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, [open, file, durationSec, preset, sfxGain, loudnorm]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open || !file) return null;

  const handleModeChange = (next: "clean" | "original") => {
    setMode(next);
    engineRef.current?.setMode(next);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title || t.liveModalTitle}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex items-end justify-center bg-[#1A1915]/55 p-0 backdrop-blur-xs sm:items-center sm:p-4"
    >
      <div className="yt-studio-card w-full max-w-xl overflow-hidden rounded-t-3xl border border-[var(--border-hairline)] bg-[var(--bg-card)] shadow-2xl sm:rounded-3xl">
        <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-5 py-4">
          <div className="min-w-0 pe-3">
            <h3 className="font-serif-editorial truncate text-lg font-semibold text-[var(--ink-primary)]">
              {title || t.liveModalTitle}
            </h3>
            <div className="mt-1 flex items-center gap-1.5 text-xs">
              {status === "buffering" && mode === "clean" ? (
                <span className="inline-flex items-center gap-1.5 text-[var(--accent)]">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  {t.liveBuffering}
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-[var(--sage-ink)]">
                  <Radio className="h-3 w-3" />
                  {mode === "clean" ? t.liveReady : t.original}
                </span>
              )}
            </div>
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
          <div className="mb-3.5 space-y-1.5">
            <div className="flex rounded-xl bg-[var(--bg-subtle)] p-1">
              <button
                type="button"
                onClick={() => handleModeChange("clean")}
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
                onClick={() => handleModeChange("original")}
                className={`min-h-[38px] flex-1 rounded-lg text-xs font-semibold transition ${
                  mode === "original"
                    ? "bg-[var(--btn-dark)] text-[var(--btn-dark-ink)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {t.original}
              </button>
            </div>
            <p className="text-center text-[11px] text-[var(--ink-muted)]">{t.liveHint}</p>
          </div>

          {hasVideo ? (
            <video
              ref={(el) => {
                mediaRef.current = el;
              }}
              src={fileUrl}
              controls
              playsInline
              muted={mode === "clean"}
              className="max-h-[52vh] w-full rounded-2xl bg-[#1A1915]"
            />
          ) : (
            <div className="relative overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-4">
              <img
                src={resolveStudioHeroImage(resolvedTheme, snowEnabled)}
                alt=""
                width={1600}
                height={900}
                className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-40"
              />
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0"
                style={{ background: "var(--hero-scrim)" }}
              />
              <audio
                ref={(el) => {
                  mediaRef.current = el;
                }}
                src={fileUrl}
                controls
                muted={mode === "clean"}
                className="relative z-10 w-full"
              />
            </div>
          )}

          {errMsg && (
            <p className="mt-3 rounded-xl border border-[var(--error-border)] bg-[var(--error-soft)] px-3 py-2 text-xs text-[var(--error-ink)]">
              {errMsg}
            </p>
          )}

          <div className="mt-4 flex flex-col gap-2.5 sm:flex-row">
            <button
              type="button"
              onClick={onSaveCleanCopy}
              className="flex min-h-[46px] flex-1 items-center justify-center gap-2 rounded-xl bg-[var(--accent)] px-4 py-2.5 text-sm font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)] active:scale-[0.99]"
            >
              <Download className="h-4 w-4" />
              {t.saveCleanCopy}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
