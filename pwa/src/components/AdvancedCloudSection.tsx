import { useEffect, useState } from "react";
import { ChevronDown, Cloud, Loader2, Power, RotateCcw, Zap } from "lucide-react";
import {
  getColabStatus,
  sleepColab,
  wakeColab,
  type ColabControllerStatus,
} from "../lib/colabClient.ts";
import {
  computeQuotaCapacity,
  formatGpuSecondsShort,
  formatResetCountdown,
  type HFPresetQuota,
  type PoolQuotaSummary,
} from "../lib/hfQuota.ts";
import { checkSpaceHealth } from "../lib/hfSpace.ts";
import type { Language, Messages } from "../lib/i18n.ts";

interface Props {
  t: Messages;
  lang: Language;
  colabUrl: string;
  colabKey: string;
  colabState: ColabControllerStatus;
  onSaveColab: (url: string, key: string) => void;
  onColabStateChange: (next: ColabControllerStatus) => void;
  hfSpaceUrl: string;
  hfToken: string;
  onSaveHf: (spaceUrl: string, token: string) => void;
  quotaSummary?: PoolQuotaSummary | null;
  quotaLoading?: boolean;
  onRefreshQuota?: () => void;
  activeHfPreset?: HFPresetQuota;
  onCloseSettings: () => void;
}

export function AdvancedCloudSection({
  t,
  lang,
  colabUrl,
  colabKey,
  colabState,
  onSaveColab,
  onColabStateChange,
  hfSpaceUrl,
  hfToken,
  onSaveHf,
  quotaSummary,
  quotaLoading = false,
  onRefreshQuota,
  activeHfPreset = "speech_sfx_turbo",
  onCloseSettings,
}: Props) {
  const [open, setOpen] = useState(false);
  const [colabUrlInput, setColabUrlInput] = useState(colabUrl);
  const [colabKeyInput, setColabKeyInput] = useState(colabKey);
  const [colabBusy, setColabBusy] = useState<"status" | "wake" | "sleep" | null>(null);
  const [colabMsg, setColabMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const [urlInput, setUrlInput] = useState(hfSpaceUrl);
  const [tokenInput, setTokenInput] = useState(hfToken);
  const [testing, setTesting] = useState(false);
  const [testMsg, setTestMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const hasCloudBoost = Boolean(hfSpaceUrl.trim() && hfToken.trim());
  const hasAzureColab = Boolean(colabUrl.trim() && colabKey.trim());

  useEffect(() => {
    setColabUrlInput(colabUrl);
    setColabKeyInput(colabKey);
    setColabMsg(null);
    setUrlInput(hfSpaceUrl);
    setTokenInput(hfToken);
    setTestMsg(null);
  }, [colabUrl, colabKey, hfSpaceUrl, hfToken]);

  const localizeHealthMessage = (res: { ok: boolean; message: string }) => {
    const lower = res.message.toLowerCase();
    if (lower.includes("enter your hf")) return t.spaceEnterUrlMsg;
    if (lower.includes("/separate endpoint ready")) return t.spaceConnectedMsg;
    if (res.ok) return t.spaceOnlineMsg;
    const httpMatch = res.message.match(/HTTP (\d+)/i);
    if (httpMatch) return t.spaceHttpErrorMsg(Number(httpMatch[1]));
    return t.spaceUnreachableMsg;
  };

  const handleTest = async () => {
    setTesting(true);
    setTestMsg(null);
    const res = await checkSpaceHealth(urlInput, tokenInput);
    setTesting(false);
    if (res.normalizedUrl) {
      setUrlInput(res.normalizedUrl);
      onSaveHf(res.normalizedUrl, tokenInput.trim());
    }
    setTestMsg({ ok: res.ok, text: localizeHealthMessage(res) });
  };

  const handleColabAction = async (action: "status" | "wake" | "sleep") => {
    onSaveColab(colabUrlInput.trim(), colabKeyInput.trim());
    setColabBusy(action);
    setColabMsg(null);
    try {
      if (action === "status") {
        const st = await getColabStatus(colabUrlInput, colabKeyInput);
        onColabStateChange(st);
        setColabMsg({
          ok: st.oauthOk !== false,
          text: `${st.status.toUpperCase()} · ${st.gpuName || st.gpuTier || "Colab"}${st.oauthMessage ? ` · ${st.oauthMessage}` : ""}`,
        });
      } else if (action === "wake") {
        onColabStateChange({ ...colabState, status: "waking" });
        const wk = await wakeColab(colabUrlInput, colabKeyInput);
        onColabStateChange({
          status: "ready",
          tunnelUrl: wk.tunnelUrl,
          sessionToken: wk.sessionToken,
          gpuTier: wk.gpuTier,
          gpuName: wk.gpuName,
          modelReady: wk.modelReady,
          activeJobs: wk.activeJobs,
          queueDepth: wk.queueDepth,
          idleTimeoutSec: wk.idleTimeoutSec,
          idleRemainingSec: wk.idleTimeoutSec,
          usageSummary: wk.usageSummary,
        });
        setColabMsg({
          ok: true,
          text: `Ready (${wk.gpuName || wk.gpuTier})${wk.usageSummary ? ` · ${wk.usageSummary}` : ""}`,
        });
      } else {
        const sl = await sleepColab(colabUrlInput, colabKeyInput);
        onColabStateChange({ status: "sleeping", gpuTier: colabState.gpuTier });
        setColabMsg({ ok: sl.stopped, text: sl.message || "Colab GPU stopped." });
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setColabMsg({ ok: false, text: msg });
      if (action === "wake") {
        onColabStateChange({ ...colabState, status: "error", lastError: msg });
      }
    } finally {
      setColabBusy(null);
    }
  };

  return (
    <section className="mt-4 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 text-start"
      >
        <div className="min-w-0">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink-primary)]">
            <Cloud className="h-4 w-4 text-[var(--ink-muted)]" />
            <span>{t.advancedCloudTitle}</span>
            {(hasCloudBoost || hasAzureColab) && (
              <span className="rounded-full bg-[var(--sage-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--sage-ink)]">
                {t.cloudActiveBadge}
              </span>
            )}
          </div>
          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">{t.advancedCloudDesc}</p>
        </div>
        <ChevronDown
          className={`h-4 w-4 shrink-0 text-[var(--ink-secondary)] transition-transform ${
            open ? "rotate-180" : ""
          }`}
        />
      </button>

      {open && (
        <div className="mt-3.5 space-y-5 border-t border-[var(--border-hairline)] pt-3.5">
          {/* HF ZeroGPU */}
          <div className="space-y-3">
            <p className="text-xs font-semibold text-[var(--ink-primary)]">{t.colabBackupHfTitle}</p>
            <div>
              <label className="mb-1 block text-xs font-medium text-[var(--ink-primary)]">
                {t.spaceAddress}
              </label>
              <input
                type="text"
                dir="ltr"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="user/space-name or https://…hf.space"
                className="min-h-[40px] w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-start text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[var(--ink-primary)]">
                {t.accessToken}
              </label>
              <textarea
                rows={2}
                dir="ltr"
                autoComplete="off"
                spellCheck={false}
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="hf_..."
                className="w-full resize-none rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-start font-mono text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
              <p className="mt-1 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                {t.cloudMultiTokenHint}
              </p>
            </div>

            {hasCloudBoost && quotaSummary && (() => {
              const cap = computeQuotaCapacity(quotaSummary.remainingSec, activeHfPreset);
              const resetStr = formatResetCountdown(quotaSummary.resetsAt, lang);
              const pctLeft =
                quotaSummary.totalBaseSec > 0
                  ? Math.min(
                      100,
                      Math.max(0, Math.round((quotaSummary.remainingSec / quotaSummary.totalBaseSec) * 100))
                    )
                  : 0;
              return (
                <div className="space-y-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[var(--ink-primary)]">{t.cloudQuotaLabel}</span>
                    {onRefreshQuota && (
                      <button
                        type="button"
                        onClick={onRefreshQuota}
                        disabled={quotaLoading}
                        aria-label={t.cloudQuotaRefreshAria}
                        className="rounded-lg p-1 text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-50"
                      >
                        <RotateCcw className={`h-3.5 w-3.5 ${quotaLoading ? "animate-spin" : ""}`} />
                      </button>
                    )}
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <div className="h-full rounded-full bg-[var(--accent)]" style={{ width: `${pctLeft}%` }} />
                  </div>
                  <p className="tabular-nums text-[var(--ink-secondary)]">
                    {quotaSummary.remainingSec > 0
                      ? t.cloudQuotaSummary(
                          formatGpuSecondsShort(quotaSummary.remainingSec, lang),
                          cap.estVideos5Min,
                          cap.totalVideoMin
                        )
                      : t.cloudQuotaEmpty(resetStr)}
                  </p>
                </div>
              );
            })()}

            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => void handleTest()}
                disabled={testing}
                className="flex min-h-[38px] items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-50"
              >
                {testing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {t.testConnection}
              </button>
              <button
                type="button"
                onClick={() => {
                  onSaveHf(urlInput.trim(), tokenInput.trim());
                  onCloseSettings();
                }}
                className="ms-auto min-h-[38px] rounded-xl bg-[var(--btn-dark)] px-4 py-1.5 text-xs font-semibold text-[var(--btn-dark-ink)] transition hover:bg-[var(--btn-dark-hover)]"
              >
                {t.save}
              </button>
            </div>
            {testMsg && (
              <p
                className={`rounded-xl px-3 py-2 text-xs ${
                  testMsg.ok
                    ? "bg-[var(--sage-soft)] text-[var(--sage-ink)]"
                    : "bg-[var(--error-soft)] text-[var(--error-ink)]"
                }`}
              >
                {testMsg.text}
              </p>
            )}
          </div>

          {/* Azure Wake Controller */}
          <div className="space-y-3 border-t border-[var(--border-hairline)] pt-4">
            <p className="text-xs font-semibold text-[var(--ink-primary)]">{t.colabSettingsTitle}</p>
            <div>
              <label className="mb-1 block text-xs font-medium text-[var(--ink-primary)]">
                {t.colabUrlLabel}
              </label>
              <input
                type="url"
                dir="ltr"
                value={colabUrlInput}
                onChange={(e) => setColabUrlInput(e.target.value)}
                placeholder="https://ytclean-wake....azurecontainerapps.io"
                className="min-h-[40px] w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-start text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[var(--ink-primary)]">
                {t.colabKeyLabel}
              </label>
              <input
                type="password"
                dir="ltr"
                autoComplete="off"
                value={colabKeyInput}
                onChange={(e) => setColabKeyInput(e.target.value)}
                placeholder="••••••••"
                className="min-h-[40px] w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-start font-mono text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => void handleColabAction("status")}
                disabled={colabBusy !== null || !colabUrlInput.trim()}
                className="flex min-h-[36px] items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-50"
              >
                {colabBusy === "status" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {t.colabCheckBtn}
              </button>
              <button
                type="button"
                onClick={() => void handleColabAction("wake")}
                disabled={colabBusy !== null || !colabUrlInput.trim()}
                className="flex min-h-[36px] items-center gap-1.5 rounded-xl bg-[var(--accent)] px-3 py-1.5 text-xs font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)] disabled:opacity-50"
              >
                {colabBusy === "wake" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
                {t.colabWakeBtn}
              </button>
              <button
                type="button"
                onClick={() => void handleColabAction("sleep")}
                disabled={colabBusy !== null || !colabUrlInput.trim()}
                className="flex min-h-[36px] items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-50"
              >
                {colabBusy === "sleep" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Power className="h-3.5 w-3.5" />}
                {t.colabSleepBtn}
              </button>
              <button
                type="button"
                onClick={() => {
                  onSaveColab(colabUrlInput.trim(), colabKeyInput.trim());
                  setColabMsg({ ok: true, text: t.save });
                }}
                className="ms-auto min-h-[36px] rounded-xl bg-[var(--btn-dark)] px-4 py-1.5 text-xs font-semibold text-[var(--btn-dark-ink)] transition hover:bg-[var(--btn-dark-hover)]"
              >
                {t.save}
              </button>
            </div>
            {colabMsg && (
              <p
                className={`rounded-xl px-3 py-2 text-xs ${
                  colabMsg.ok
                    ? "bg-[var(--sage-soft)] text-[var(--sage-ink)]"
                    : "bg-[var(--error-soft)] text-[var(--error-ink)]"
                }`}
              >
                {colabMsg.text}
              </p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
