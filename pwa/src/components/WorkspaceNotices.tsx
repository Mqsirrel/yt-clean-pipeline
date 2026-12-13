import { Bug, Cloud, Copy, Cpu, FileDown, RotateCcw, X } from "lucide-react";
import {
  formatGpuSecondsShort,
  formatResetCountdown,
  type PoolQuotaSummary,
} from "../lib/hfQuota.ts";
import type { Language, Messages } from "../lib/i18n.ts";
import type { LocalCheckpoint } from "../lib/localCheckpoint.ts";
import type { PendingCloudJob } from "../lib/pendingCloudJob.ts";

interface QuotaCapacityView {
  estCurrentClipRuns: number | null;
  estVideos5Min: number;
  totalVideoMin: number;
}

interface TopNoticesProps {
  t: Messages;
  processing: boolean;
  safeLowRamNotice: boolean;
  safeLowRam: boolean;
  pendingLocalCkpt: LocalCheckpoint | null;
  pendingCloudJob: PendingCloudJob | null;
  diagNotice: string | null;
  onDismissSafeLowRamNotice: () => void;
  onShareDiag: () => void;
  onSaveDiagTxt: () => void;
  onResetSafeLowRam: () => void;
  onResumeLocalCheckpoint: () => void;
  onDismissLocalCheckpoint: () => void;
  onResumeCloudJob: () => void;
  onDismissCloudJob: () => void;
}

/**
 * Operational workspace banners for low-memory recovery and unfinished local/cloud jobs.
 */
export function WorkspaceTopNotices({
  t,
  processing,
  safeLowRamNotice,
  safeLowRam,
  pendingLocalCkpt,
  pendingCloudJob,
  diagNotice,
  onDismissSafeLowRamNotice,
  onShareDiag,
  onSaveDiagTxt,
  onResetSafeLowRam,
  onResumeLocalCheckpoint,
  onDismissLocalCheckpoint,
  onResumeCloudJob,
  onDismissCloudJob,
}: TopNoticesProps) {
  if (processing) return null;

  const localPct =
    pendingLocalCkpt && pendingLocalCkpt.durationSec > 0
      ? Math.min(
          99,
          Math.max(
            1,
            Math.round((pendingLocalCkpt.resumeFromSec / pendingLocalCkpt.durationSec) * 100)
          )
        )
      : 50;

  return (
    <>
      {safeLowRamNotice && (
        <div className="yt-well mb-3 space-y-2 rounded-2xl border border-[var(--border-hairline)] px-3.5 py-2.5 text-xs text-[var(--ink-secondary)]">
          <div className="flex items-center justify-between gap-2">
            <span>{t.safeLowRamNotice}</span>
            <button
              type="button"
              onClick={onDismissSafeLowRamNotice}
              aria-label={t.closePlayerAria}
              className="shrink-0 rounded-lg p-1 hover:bg-[var(--bg-hover)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onShareDiag}
              className="inline-flex min-h-[32px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
            >
              <Bug className="h-3 w-3 text-[var(--accent)]" />
              <span>{t.diagShareCopy}</span>
            </button>
            <button
              type="button"
              onClick={onSaveDiagTxt}
              className="inline-flex min-h-[32px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
            >
              <FileDown className="h-3 w-3 text-[var(--accent)]" />
              <span>{t.diagSaveTxt}</span>
            </button>
            <button
              type="button"
              onClick={onResetSafeLowRam}
              className="inline-flex min-h-[32px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
            >
              <RotateCcw className="h-3 w-3" />
              <span>{t.safeLowRamResetBtn}</span>
            </button>
            {diagNotice && (
              <span className="text-[11px] font-medium text-[var(--sage-ink)]">{diagNotice}</span>
            )}
          </div>
        </div>
      )}

      {safeLowRam && !safeLowRamNotice && (
        <div className="yt-well mb-3 flex items-center justify-between gap-2 rounded-2xl border border-[var(--border-hairline)] px-3.5 py-2 text-xs">
          <span className="text-[var(--ink-secondary)]">{t.safeLowRamActiveLabel}</span>
          <button
            type="button"
            onClick={onResetSafeLowRam}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-[var(--bg-card)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
          >
            <RotateCcw className="h-3 w-3" />
            <span>{t.safeLowRamResetBtn}</span>
          </button>
        </div>
      )}

      {pendingLocalCkpt && (
        <div className="yt-well mb-3 space-y-2 rounded-2xl border border-[var(--border-strong)] px-3.5 py-3 text-xs">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="font-semibold text-[var(--ink-primary)]">
                {t.pendingLocalTitle(localPct)}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">{t.pendingLocalDesc}</p>
            </div>
            <button
              type="button"
              onClick={onDismissLocalCheckpoint}
              aria-label={t.pendingCloudDismissBtn}
              className="shrink-0 rounded-lg p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={onResumeLocalCheckpoint}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>{t.pendingLocalResumeBtn}</span>
            </button>
            <button
              type="button"
              onClick={onDismissLocalCheckpoint}
              className="inline-flex min-h-[36px] items-center rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)]"
            >
              {t.pendingCloudDismissBtn}
            </button>
          </div>
        </div>
      )}

      {pendingCloudJob && (
        <div className="mb-3 space-y-2 rounded-2xl border border-[var(--accent)]/30 bg-[var(--accent-soft)]/50 px-3.5 py-3 text-xs">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="font-semibold text-[var(--ink-primary)]">{t.pendingCloudTitle}</p>
              <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">{t.pendingCloudDesc}</p>
            </div>
            <button
              type="button"
              onClick={onDismissCloudJob}
              aria-label={t.pendingCloudDismissBtn}
              className="shrink-0 rounded-lg p-1 text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={onResumeCloudJob}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-ink)] shadow-xs transition hover:bg-[var(--accent-hover)]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>{t.pendingCloudResumeBtn}</span>
            </button>
            <button
              type="button"
              onClick={onDismissCloudJob}
              className="inline-flex min-h-[36px] items-center rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-hover)]"
            >
              {t.pendingCloudDismissBtn}
            </button>
          </div>
        </div>
      )}
    </>
  );
}

interface QuotaBannerProps {
  t: Messages;
  lang: Language;
  quotaSummary: PoolQuotaSummary;
  quotaCapacity: QuotaCapacityView;
  quotaLoading: boolean;
  onRefreshQuota: () => void;
}

/**
 * Compact Cloud GPU quota readout bar shown when Hugging Face pool tokens are configured.
 */
export function CloudQuotaBanner({
  t,
  lang,
  quotaSummary,
  quotaCapacity,
  quotaLoading,
  onRefreshQuota,
}: QuotaBannerProps) {
  const pct =
    quotaSummary.totalBaseSec > 0
      ? Math.min(
          100,
          Math.max(0, Math.round((quotaSummary.remainingSec / quotaSummary.totalBaseSec) * 100))
        )
      : 0;

  return (
    <div className="yt-well space-y-1.5 rounded-2xl border border-[var(--border-hairline)] px-3.5 py-2.5 text-[11px]">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--ink-primary)]">
          <Cloud className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span>{t.cloudQuotaLabel}</span>
          {quotaSummary.accountsCount > 1 && (
            <span className="rounded-md bg-[var(--bg-card)] px-1.5 py-0.5 text-[10px] text-[var(--ink-secondary)]">
              {t.cloudQuotaAccounts(quotaSummary.accountsCount)}
            </span>
          )}
        </span>
        <div className="flex items-center gap-2">
          <span className="tabular-nums text-[var(--ink-secondary)]">
            {quotaSummary.remainingSec > 0
              ? quotaCapacity.estCurrentClipRuns !== null
                ? t.cloudQuotaClipRuns(
                    formatGpuSecondsShort(quotaSummary.remainingSec, lang),
                    quotaCapacity.estCurrentClipRuns,
                    quotaCapacity.totalVideoMin
                  )
                : t.cloudQuotaSummary(
                    formatGpuSecondsShort(quotaSummary.remainingSec, lang),
                    quotaCapacity.estVideos5Min,
                    quotaCapacity.totalVideoMin
                  )
              : t.cloudQuotaEmpty(formatResetCountdown(quotaSummary.resetsAt, lang))}
            {quotaSummary.source === "estimated" && ` (${t.cloudQuotaEstTag})`}
          </span>
          <button
            type="button"
            onClick={onRefreshQuota}
            disabled={quotaLoading}
            aria-label={t.cloudQuotaRefreshAria}
            className="rounded-md p-0.5 text-[var(--ink-muted)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)] disabled:opacity-50"
          >
            <RotateCcw className={`h-3 w-3 ${quotaLoading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>
      <div className="h-1 overflow-hidden rounded-full bg-[var(--bg-card)]">
        <div
          className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

interface ErrorBannerProps {
  t: Messages;
  errorMsg: string | null;
  cloudErrorCanRetryLocal: boolean;
  hasStagedClip: boolean;
  diagNotice: string | null;
  onRunLocalInstead: () => void;
  onShareDiag: () => void;
  onSaveDiagTxt: () => void;
}

/**
 * Tactile error & diagnostics recovery banner for the main workspace card.
 */
export function WorkspaceErrorBanner({
  t,
  errorMsg,
  cloudErrorCanRetryLocal,
  hasStagedClip,
  diagNotice,
  onRunLocalInstead,
  onShareDiag,
  onSaveDiagTxt,
}: ErrorBannerProps) {
  if (!errorMsg) return null;

  return (
    <div className="mt-4 space-y-2.5 rounded-2xl border border-[var(--error-border)] bg-[var(--error-soft)] p-3.5 text-start text-xs text-[var(--error-ink)]">
      <p className="leading-relaxed">{errorMsg}</p>
      <div className="flex flex-wrap items-center gap-2">
        {cloudErrorCanRetryLocal && hasStagedClip && (
          <button
            type="button"
            onClick={onRunLocalInstead}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-semibold text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
          >
            <Cpu className="h-3.5 w-3.5 text-[var(--accent)]" />
            {t.runLocalInstead}
          </button>
        )}
        <button
          type="button"
          onClick={onShareDiag}
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
        >
          <Copy className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span>{t.diagShareCopy}</span>
        </button>
        <button
          type="button"
          onClick={onSaveDiagTxt}
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] shadow-xs transition hover:bg-[var(--bg-hover)]"
        >
          <FileDown className="h-3.5 w-3.5 text-[var(--accent)]" />
          <span>{t.diagSaveTxt}</span>
        </button>
        {diagNotice && (
          <span className="text-[11px] font-medium text-[var(--ink-primary)]">{diagNotice}</span>
        )}
      </div>
    </div>
  );
}
