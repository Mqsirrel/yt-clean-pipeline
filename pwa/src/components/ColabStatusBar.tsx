import { CheckCircle2, Loader2, X, Zap } from "lucide-react";
import type { ColabControllerStatus } from "../lib/colabClient.ts";
import type { Messages } from "../lib/i18n.ts";

interface Props {
  t: Messages;
  isOnline: boolean;
  hasColabDirect: boolean;
  hasColabPair?: boolean;
  hasColabController: boolean;
  reconnectingPaired?: boolean;
  processingPref: "auto" | "device" | "cloud";
  colabState: ColabControllerStatus;
  connectToast: string | null;
  onDismissToast: () => void;
  onPrewarmColab: () => void;
  onReconnectPaired?: () => void;
  onOpenSettings: () => void;
}

export function ColabStatusBar({
  t,
  isOnline,
  hasColabDirect,
  hasColabPair = false,
  hasColabController,
  reconnectingPaired = false,
  processingPref,
  colabState,
  connectToast,
  onDismissToast,
  onPrewarmColab,
  onReconnectPaired,
  onOpenSettings,
}: Props) {
  const hasColabLink = hasColabDirect || hasColabPair;
  const showBar =
    isOnline && processingPref !== "device" && (hasColabLink || hasColabController);

  return (
    <>
      {connectToast && (
        <div className="flex items-center justify-between gap-2 rounded-2xl bg-[var(--sage-soft)] px-3.5 py-2 text-xs font-medium text-[var(--sage-ink)]">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{connectToast}</span>
          </div>
          <button
            type="button"
            onClick={onDismissToast}
            aria-label={t.closePlayerAria}
            className="rounded-lg p-1 hover:bg-black/5"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {showBar && (
        <div className="flex items-center justify-between gap-2 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3.5 py-2 text-xs">
          <div className="flex min-w-0 items-center gap-2">
            {colabState.status === "waking" ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent)]" />
            ) : colabState.status === "ready" ? (
              <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-500" />
            ) : colabState.status === "error" ? (
              <span className="h-2 w-2 shrink-0 rounded-full bg-amber-500" />
            ) : (
              <Zap className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
            )}
            <span className="truncate font-medium text-[var(--ink-primary)]">
              {colabState.status === "waking"
                ? t.colabPillWaking
                : colabState.status === "ready"
                  ? t.colabPillReady(colabState.gpuTier || colabState.gpuName || "T4")
                  : colabState.status === "error"
                    ? t.colabPillError
                    : t.colabPillSleeping}
            </span>
            {colabState.status === "ready" && (colabState.queueDepth ?? 0) > 0 && (
              <span className="rounded-md bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-secondary)]">
                {t.colabPillQueue((colabState.queueDepth ?? 0) + 1)}
              </span>
            )}
          </div>

          {hasColabLink ? (
            colabState.status !== "ready" && (
              <button
                type="button"
                disabled={reconnectingPaired}
                onClick={hasColabPair && onReconnectPaired ? onReconnectPaired : onOpenSettings}
                className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)] disabled:opacity-50"
              >
                {reconnectingPaired && <Loader2 className="h-3 w-3 animate-spin" />}
                <span>{t.colabReconnectBtn}</span>
              </button>
            )
          ) : (
            (colabState.status === "sleeping" || colabState.status === "error") && (
              <button
                type="button"
                onClick={onPrewarmColab}
                className="shrink-0 rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
              >
                {t.colabPrewarmBtn}
              </button>
            )
          )}
        </div>
      )}
    </>
  );
}
