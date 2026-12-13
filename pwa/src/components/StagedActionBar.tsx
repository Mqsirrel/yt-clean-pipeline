import { Loader2, Play, Radio, Sparkles, X } from "lucide-react";
import type { Messages } from "../lib/i18n.ts";
import type { StagedClip } from "./DropzoneCard.tsx";

interface PreviewAudioState {
  cleanUrl: string;
  origUrl: string;
}

interface Props {
  t: Messages;
  stagedClip: StagedClip | null;
  blockedOffline: boolean;
  previewLoading: boolean;
  previewMode: "clean" | "original";
  previewAudio: PreviewAudioState | null;
  onChangePreviewMode: (mode: "clean" | "original") => void;
  onClosePreview: () => void;
  onWatchLive: () => void;
  onQuickPreview: () => void;
  onRemoveMusic: () => void;
}

/**
 * Staged clip A/B quick-preview deck and primary separation action bar.
 */
export function StagedActionBar({
  t,
  stagedClip,
  blockedOffline,
  previewLoading,
  previewMode,
  previewAudio,
  onChangePreviewMode,
  onClosePreview,
  onWatchLive,
  onQuickPreview,
  onRemoveMusic,
}: Props) {
  if (!stagedClip) return null;

  return (
    <>
      {previewAudio && (
        <div className="yt-well space-y-2.5 rounded-2xl border border-[var(--border-hairline)] p-3.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex rounded-xl bg-[var(--bg-card)]/80 p-0.5 shadow-xs">
              <button
                type="button"
                onClick={() => onChangePreviewMode("clean")}
                className={`min-h-[30px] rounded-lg px-2.5 text-[11px] font-semibold transition ${
                  previewMode === "clean"
                    ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {t.musicRemoved}
              </button>
              <button
                type="button"
                onClick={() => onChangePreviewMode("original")}
                className={`min-h-[30px] rounded-lg px-2.5 text-[11px] font-semibold transition ${
                  previewMode === "original"
                    ? "bg-[var(--btn-dark)] text-[var(--btn-dark-ink)]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                {t.original}
              </button>
            </div>
            <span className="text-[11px] font-medium text-[var(--ink-muted)]">
              {t.previewReady}
            </span>
            <button
              type="button"
              onClick={onClosePreview}
              aria-label={t.closePlayerAria}
              className="rounded-lg p-1 text-[var(--ink-muted)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <audio
            src={previewMode === "clean" ? previewAudio.cleanUrl : previewAudio.origUrl}
            controls
            className="h-9 w-full"
          />
        </div>
      )}

      <div className="space-y-2.5">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={previewLoading || blockedOffline}
            onClick={onWatchLive}
            className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2.5 text-xs font-semibold text-[var(--ink-primary)] transition hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
          >
            <Radio className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span>{t.watchLiveClean}</span>
          </button>
          {stagedClip.info.durationSec > 20 && (
            <button
              type="button"
              disabled={previewLoading || blockedOffline}
              onClick={onQuickPreview}
              className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3.5 py-2.5 text-xs font-semibold text-[var(--ink-primary)] transition hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
            >
              {previewLoading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>{t.previewing}</span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-current" />
                  <span>{t.preview10s}</span>
                </>
              )}
            </button>
          )}
        </div>

        <button
          type="button"
          disabled={blockedOffline || previewLoading}
          onClick={onRemoveMusic}
          style={{ boxShadow: "var(--shadow-cta)" }}
          className="inline-flex min-h-[54px] w-full items-center justify-center gap-2 rounded-2xl bg-[var(--accent)] px-5 py-3.5 text-base font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)] active:scale-[0.99] disabled:opacity-50"
        >
          <Sparkles className="h-4 w-4" />
          <span>{t.removeMusic}</span>
        </button>
      </div>
    </>
  );
}
