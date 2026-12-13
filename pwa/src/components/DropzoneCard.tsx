import { Cloud, Cpu, Film, Loader2, Music, ShieldCheck, Upload } from "lucide-react";
import type { Language, Messages } from "../lib/i18n.ts";
import type { MediaInspection } from "../lib/media.ts";
import type { AudioPreset, RoutingPlan } from "../lib/smartRouter.ts";
import { AcousticBars } from "./AcousticStage.tsx";
import { formatBytes, formatDuration } from "./OfflineLibrary.tsx";

export interface StagedClip {
  file: File;
  info: MediaInspection;
  title: string;
}

interface Props {
  t: Messages;
  lang: Language;
  preset: AudioPreset;
  stagedClip: StagedClip | null;
  stagedPlan: RoutingPlan | null;
  inspectingFile: boolean;
  dragOver: boolean;
  onPickFile: () => void;
}

export function DropzoneCard({
  t,
  lang,
  preset,
  stagedClip,
  stagedPlan,
  inspectingFile,
  dragOver,
  onPickFile,
}: Props) {
  if (stagedClip) {
    return (
      <div className="yt-well rounded-2xl border border-[var(--border-hairline)] p-3.5 transition-colors">
        <div className="flex items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <div
              style={{ boxShadow: "var(--ceramic-bevel)" }}
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] text-[var(--accent)]"
            >
              {stagedClip.info.hasVideo ? (
                <Film className="h-5 w-5" />
              ) : (
                <Music className="h-5 w-5" />
              )}
            </div>
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-[var(--ink-primary)]">
                {stagedClip.title}
              </p>
              <p className="mt-0.5 text-xs text-[var(--ink-secondary)] tabular-nums">
                {formatDuration(stagedClip.info.durationSec) || t.audioOrVideo} ·{" "}
                {formatBytes(stagedClip.file.size, lang)}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onPickFile}
            className="shrink-0 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1.5 text-xs font-semibold text-[var(--accent)] shadow-xs transition hover:border-[var(--border-strong)] hover:bg-[var(--accent-soft)]"
          >
            {t.change}
          </button>
        </div>

        {stagedPlan && (
          <div className="mt-3 flex items-center justify-between gap-2 border-t border-[var(--border-hairline)]/80 pt-2.5 text-xs">
            <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
              {stagedPlan.target === "cloud" ? (
                <Cloud className="h-3.5 w-3.5 text-[var(--accent)]" />
              ) : (
                <Cpu className="h-3.5 w-3.5 text-[var(--accent)]" />
              )}
              <span>{stagedPlan.summaryNote}</span>
            </span>
            {stagedClip.info.durationSec > 0 && !stagedPlan.blockedOffline && (
              <span className="rounded-md bg-[var(--bg-card)] px-2 py-0.5 text-[11px] font-medium tabular-nums text-[var(--ink-secondary)]">
                {t.estSec(stagedPlan.estimatedSec)}
              </span>
            )}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {/* Compact borderless live separation signal deck */}
      <button
        type="button"
        disabled={inspectingFile}
        onClick={onPickFile}
        aria-label={t.dropzoneStageTap}
        className={`yt-well flex w-full cursor-pointer items-center justify-center rounded-2xl border px-4 py-3 transition disabled:cursor-wait ${
          dragOver
            ? "border-[var(--accent)] ring-2 ring-[var(--accent)]/30"
            : "border-[var(--border-hairline)]/75 hover:border-[var(--border-strong)]"
        }`}
      >
        <AcousticBars preset={preset} dragOver={dragOver} />
      </button>

      <button
        type="button"
        disabled={inspectingFile}
        onClick={onPickFile}
        style={{ boxShadow: "var(--shadow-cta)" }}
        className="inline-flex min-h-[54px] w-full items-center justify-center gap-3 rounded-2xl bg-[var(--btn-dark)] px-5 py-3 text-[15px] font-semibold text-[var(--btn-dark-ink)] transition hover:bg-[var(--btn-dark-hover)] active:scale-[0.985] disabled:opacity-60"
      >
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[var(--accent)] text-white shadow-xs">
          {inspectingFile ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Upload className="h-3.5 w-3.5" />
          )}
        </span>
        <span>{inspectingFile ? t.checkingVideo : t.chooseFile}</span>
      </button>

      <div className="flex flex-wrap items-center justify-center gap-2 text-[11px] text-[var(--ink-secondary)]">
        <span
          dir="ltr"
          className="rounded-md border border-[var(--border-hairline)]/80 bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[10px] tracking-tight text-[var(--ink-secondary)]"
        >
          MP4 · MOV · M4A · MP3
        </span>
        <span className="inline-flex items-center gap-1">
          <ShieldCheck className="h-3.5 w-3.5 text-[var(--sage-ink)]" />
          <span>{t.dropzoneHint}</span>
        </span>
      </div>
    </div>
  );
}
