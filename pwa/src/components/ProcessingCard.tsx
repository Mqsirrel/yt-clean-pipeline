import { Check, Cloud, Cpu, XCircle } from "lucide-react";
import type { Messages } from "../lib/i18n.ts";
import type { JobTarget } from "../lib/jobMachine.ts";
import type { AudioPreset } from "../lib/smartRouter.ts";

const WAVE_BARS = [
  { id: "w01", h: 36, delay: "0ms" },
  { id: "w02", h: 64, delay: "90ms" },
  { id: "w03", h: 48, delay: "180ms" },
  { id: "w04", h: 86, delay: "60ms" },
  { id: "w05", h: 54, delay: "240ms" },
  { id: "w06", h: 92, delay: "120ms" },
  { id: "w07", h: 44, delay: "300ms" },
  { id: "w08", h: 78, delay: "40ms" },
  { id: "w09", h: 60, delay: "210ms" },
  { id: "w10", h: 96, delay: "150ms" },
  { id: "w11", h: 52, delay: "270ms" },
  { id: "w12", h: 74, delay: "80ms" },
  { id: "w13", h: 42, delay: "190ms" },
  { id: "w14", h: 68, delay: "110ms" },
  { id: "w15", h: 46, delay: "250ms" },
  { id: "w16", h: 34, delay: "140ms" },
] as const;

interface Props {
  t: Messages;
  clipTitle: string;
  preset: AudioPreset;
  activeTarget: JobTarget;
  stageInfo: { step: number; label: string };
  progressPct: number;
  etaSeconds: number | null;
  elapsedLive: number;
  fallbackNotice: string | null;
  onCancel: () => void;
}

export function ProcessingCard({
  t,
  clipTitle,
  preset,
  activeTarget,
  stageInfo,
  progressPct,
  etaSeconds,
  elapsedLive,
  fallbackNotice,
  onCancel,
}: Props) {
  const clampedPct = Math.max(4, Math.min(100, progressPct));
  const cleanedBars = Math.round((clampedPct / 100) * WAVE_BARS.length);

  return (
    <div className="space-y-4">
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <div
            style={{ boxShadow: "var(--ceramic-bevel)" }}
            className="yt-prism-breathe yt-object-well flex h-14 w-14 shrink-0 items-center justify-center overflow-hidden rounded-2xl border border-[var(--border-hairline)] p-1"
          >
            <img
              src="./images/studio/processing-prism-rgba.webp"
              alt=""
              width={512}
              height={512}
              className="yt-rgba-object h-full w-full object-contain"
            />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-[var(--ink-primary)]">
              {clipTitle || t.yourClip}
            </p>
            <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
              {preset === "speech_sfx" ? t.voiceAndSfx : t.voiceOnly}
            </p>
          </div>
        </div>
        <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)]">
          {activeTarget === "cloud" ? (
            <>
              <Cloud className="h-3 w-3 text-[var(--accent)]" />
              {t.cloudBoost}
            </>
          ) : (
            <>
              <Cpu className="h-3 w-3 text-[var(--accent)]" />
              {t.onYourPhone}
            </>
          )}
        </span>
      </div>

      {/* Acoustic Separation Visualizer */}
      <div
        dir="ltr"
        aria-hidden="true"
        style={{ backgroundImage: "var(--stage-glow)" }}
        className="yt-well relative flex h-16 items-center justify-center gap-1.5 overflow-hidden rounded-2xl border border-[var(--border-hairline)] px-4"
      >
        <div className="pointer-events-none absolute inset-x-4 top-1/2 h-px -translate-y-1/2 bg-[var(--border-hairline)]/85" />
        {WAVE_BARS.map((bar, idx) => {
          const isCleared = idx < cleanedBars;
          const isFrontier = idx === cleanedBars - 1;
          return (
            <span
              key={bar.id}
              style={{ height: `${bar.h}%`, animationDelay: bar.delay }}
              className={`yt-wave-bar relative w-1.5 rounded-full transition-colors duration-300 ${
                isFrontier
                  ? "bg-[var(--accent)] shadow-[0_0_8px_var(--accent)]"
                  : isCleared
                    ? "bg-[var(--sage-ink)]"
                    : "bg-[var(--border-strong)]"
              }`}
            />
          );
        })}
      </div>

      <div className="grid grid-cols-3 gap-2 pt-0.5">
        {(
          [
            { num: 1, label: t.stepRead },
            { num: 2, label: t.stepRemove },
            { num: 3, label: t.stepSave },
          ] as const
        ).map((s) => {
          const done = stageInfo.step > s.num;
          const active = stageInfo.step === s.num;
          return (
            <div
              key={s.num}
              className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 transition ${
                active
                  ? "border-[var(--accent)]/35 bg-[var(--accent-soft)]/50"
                  : done
                    ? "border-[var(--sage-ink)]/20 bg-[var(--sage-soft)]/60"
                    : "border-transparent bg-[var(--bg-subtle)]/60"
              }`}
            >
              <span
                className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold transition ${
                  done
                    ? "bg-[var(--sage-ink)] text-white"
                    : active
                      ? "bg-[var(--accent)] text-[var(--accent-ink)]"
                      : "bg-[var(--bg-card)] text-[var(--ink-muted)]"
                }`}
              >
                {done ? <Check className="h-3 w-3" /> : s.num}
              </span>
              <span
                className={`truncate text-xs ${
                  active
                    ? "font-semibold text-[var(--ink-primary)]"
                    : done
                      ? "font-medium text-[var(--sage-ink)]"
                      : "text-[var(--ink-muted)]"
                }`}
              >
                {s.label}
              </span>
            </div>
          );
        })}
      </div>

      <div className="space-y-2">
        <div className="yt-well relative h-2.5 overflow-hidden rounded-full border border-[var(--border-hairline)]/60">
          <div
            className="relative h-full overflow-hidden rounded-full bg-[var(--accent)] transition-all duration-300"
            style={{ width: `${clampedPct}%` }}
          >
            <span
              aria-hidden="true"
              className="yt-progress-shimmer pointer-events-none absolute inset-y-0 w-1/2 bg-gradient-to-r from-transparent via-white/30 to-transparent"
            />
          </div>
        </div>
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-[var(--ink-primary)]">{stageInfo.label}</span>
          <span className="tabular-nums text-[var(--ink-secondary)]">
            {Math.round(progressPct)}% ·{" "}
            {etaSeconds !== null
              ? t.etaLeft(etaSeconds)
              : t.elapsedSec(Math.round(elapsedLive))}
          </span>
        </div>
      </div>

      {fallbackNotice && (
        <div className="yt-well rounded-xl border border-[var(--border-hairline)] px-3 py-2 text-xs text-[var(--ink-secondary)]">
          {fallbackNotice}
        </div>
      )}

      <p className="text-[11px] text-[var(--ink-muted)]">
        {activeTarget === "cloud" ? t.activeCloudLeaveHint : t.activeKeepOpenHint}
      </p>

      <div className="flex justify-end border-t border-[var(--border-hairline)] pt-3">
        <button
          type="button"
          onClick={onCancel}
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
        >
          <XCircle className="h-3.5 w-3.5" />
          {t.cancel}
        </button>
      </div>
    </div>
  );
}
