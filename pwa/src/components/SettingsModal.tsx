import { useEffect, useState } from "react";
import {
  Bell,
  Bug,
  CheckCircle2,
  ChevronDown,
  Copy,
  Download,
  FileDown,
  HardDrive,
  Loader2,
  Monitor,
  Moon,
  Sun,
  Trash2,
  WifiOff,
  X,
} from "lucide-react";
import type { ColabControllerStatus } from "../lib/colabClient.ts";
import {
  clearDiagLogs,
  formatAgentDiagnosticReportAsync,
  primeDiagnosticsEnv,
  saveDiagnosticReportTxt,
  shareOrCopyDiagnosticReport,
} from "../lib/diagnostics.ts";
import type { HFPresetQuota, PoolQuotaSummary } from "../lib/hfQuota.ts";
import { MESSAGES, type Language } from "../lib/i18n.ts";
import {
  ensurePushToken,
  getNotificationPermission,
  isPushSupportedInBrowser,
  requestNotificationPermission,
  type NotifPermission,
} from "../lib/notifications.ts";
import { pickRecommendedOfflineModel, type ThemePreference } from "../lib/smartRouter.ts";
import type { CacheCheckResult, OfflineModelId } from "../workers/separator.worker.ts";
import { AdvancedCloudSection } from "./AdvancedCloudSection.tsx";
import { ColabCloudCard, type ColabPairControls } from "./ColabCloudCard.tsx";

interface Props {
  open: boolean;
  onClose: () => void;
  colabDirectUrl: string;
  colabDirectToken: string;
  colabPair: ColabPairControls;
  onSaveColabDirect: (url: string, token: string) => void;
  onDisconnectColabDirect: () => void;
  colabUrl: string;
  colabKey: string;
  colabState: ColabControllerStatus;
  onSaveColab: (url: string, key: string) => void;
  onColabStateChange: (next: ColabControllerStatus) => void;
  hfSpaceUrl: string;
  hfToken: string;
  onSaveHf: (spaceUrl: string, token: string) => void;
  cacheStatus: CacheCheckResult;
  onPrefetchModel: (model: OfflineModelId) => Promise<void>;
  prefetchState: { model: OfflineModelId | null; pct: number };
  prefetchError: string | null;
  storageSummary: { count: number; totalBytes: number };
  onClearLibrary: () => Promise<void>;
  themePref: ThemePreference;
  onChangeTheme: (theme: ThemePreference) => void;
  lang: Language;
  onChangeLang: (lang: Language) => void;
  isOnline: boolean;
  lastError?: string | null;
  safeLowRam?: boolean;
  onResetSafeLowRam?: () => void;
  quotaSummary?: PoolQuotaSummary | null;
  quotaLoading?: boolean;
  onRefreshQuota?: () => void;
  activeHfPreset?: HFPresetQuota;
  telemetryEnabled: boolean;
  onChangeTelemetry: (enabled: boolean) => void;
  appVersion: string;
  appBuildId: string;
}

export function SettingsModal({
  open, onClose, colabDirectUrl, colabDirectToken, colabPair, onSaveColabDirect, onDisconnectColabDirect,
  colabUrl, colabKey, colabState, onSaveColab, onColabStateChange, hfSpaceUrl, hfToken, onSaveHf,
  cacheStatus, onPrefetchModel, prefetchState, prefetchError, storageSummary, onClearLibrary,
  themePref, onChangeTheme, lang, onChangeLang, isOnline, lastError, safeLowRam = false,
  onResetSafeLowRam, quotaSummary, quotaLoading = false, onRefreshQuota, activeHfPreset = "speech_sfx_turbo",
  telemetryEnabled, onChangeTelemetry, appVersion, appBuildId,
}: Props) {
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [notifPerm, setNotifPerm] = useState<NotifPermission>(() =>
    getNotificationPermission()
  );
  const [diagNotice, setDiagNotice] = useState<string | null>(null);

  const t = MESSAGES[lang];

  useEffect(() => {
    if (open) {
      setConfirmClear(false);
      setNotifPerm(getNotificationPermission());
      setDiagNotice(null);
      void primeDiagnosticsEnv();
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  useEffect(() => {
    if (!confirmClear) return;
    const timer = window.setTimeout(() => setConfirmClear(false), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmClear]);

  if (!open) return null;

  const recommendedModel = pickRecommendedOfflineModel(
    cacheStatus,
    "balanced",
    true,
    "speech_only",
    safeLowRam
  );
  const recommendedSize =
    recommendedModel === "spleeter"
      ? lang === "ar"
        ? "37 م.ب"
        : "37 MB"
      : recommendedModel === "kim"
        ? lang === "ar"
          ? "32 م.ب"
          : "32 MB"
        : recommendedModel === "mdx"
          ? lang === "ar"
            ? "14 م.ب"
            : "14 MB"
          : recommendedModel === "tiger"
            ? lang === "ar"
              ? "7.3 م.ب"
              : "7.3 MB"
            : lang === "ar"
              ? "31 م.ب"
              : "31 MB";
  const isAnyOfflineReady = Boolean(
    cacheStatus.spleeter ||
      cacheStatus.mdx ||
      cacheStatus.kim ||
      cacheStatus.mrx ||
      cacheStatus.tiger
  );
  const isRecommendedReady = Boolean(cacheStatus[recommendedModel]);

  return (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex items-end justify-center bg-[#1A1915]/55 p-0 backdrop-blur-xs sm:items-center sm:p-4"
    >
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-t-3xl border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5 pb-[calc(1.5rem+env(safe-area-inset-bottom))] shadow-2xl sm:rounded-3xl sm:pb-6">
        <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-3.5">
          <h2 className="font-serif-editorial text-lg font-semibold text-[var(--ink-primary)]">
            {t.settings}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label={t.closeSettingsAria}
            className="flex h-9 w-9 items-center justify-center rounded-xl text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* 1. Offline Mode */}
        <section className="mt-4 space-y-3 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-sm font-semibold text-[var(--ink-primary)]">
              <WifiOff className="h-4 w-4 text-[var(--accent)]" />
              <span>{t.offlineMode}</span>
            </div>
            {isAnyOfflineReady && (
              <span className="inline-flex items-center gap-1 rounded-full bg-[var(--sage-soft)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--sage-ink)]">
                <CheckCircle2 className="h-3 w-3" />
                {t.readyOffline}
              </span>
            )}
          </div>

          {!isRecommendedReady ? (
            <button
              type="button"
              disabled={!isOnline || prefetchState.model !== null}
              onClick={() => void onPrefetchModel(recommendedModel)}
              className="flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl bg-[var(--accent)] px-4 py-2.5 text-xs font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)] disabled:opacity-50"
            >
              {prefetchState.model === recommendedModel ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  {t.savingProgress(prefetchState.pct)}
                </>
              ) : (
                <>
                  <Download className="h-4 w-4" />
                  {isOnline ? t.saveForOffline(recommendedSize) : t.reconnectToDownload}
                </>
              )}
            </button>
          ) : (
            <div className="flex items-center gap-2 rounded-xl bg-[var(--sage-soft)] px-3.5 py-2.5 text-xs font-medium text-[var(--sage-ink)]">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>{t.readyForAirplane}</span>
            </div>
          )}

          {prefetchError && (
            <p className="rounded-xl bg-[var(--error-soft)] px-3 py-2 text-xs text-[var(--error-ink)]">
              {prefetchError}
            </p>
          )}

          {/* Collapsible model details */}
          <div className="pt-0.5">
            <button
              type="button"
              onClick={() => setAdvancedOpen((v) => !v)}
              className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:text-[var(--ink-primary)]"
            >
              <span>{t.advancedModels}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${advancedOpen ? "rotate-180" : ""}`}
              />
            </button>

            {advancedOpen && (
              <div className="mt-2.5 space-y-2 border-t border-[var(--border-hairline)] pt-2.5">
                <div className="flex items-center justify-between text-[11px] text-[var(--ink-secondary)]">
                  <span>{t.hwAccel}</span>
                  <span className="rounded-md bg-[var(--bg-subtle)] px-2 py-0.5 font-medium text-[var(--ink-primary)]">
                    {cacheStatus.webgpu ? t.webgpuActive : t.wasmActive}
                  </span>
                </div>
                {(
                  [
                    {
                      id: "mdx" as const,
                      name: t.mdxLabel,
                      cached: Boolean(cacheStatus.mdx),
                    },
                    {
                      id: "kim" as const,
                      name: t.kimLabel,
                      cached: Boolean(cacheStatus.kim),
                    },
                    {
                      id: "spleeter" as const,
                      name: t.spleeterLabel,
                      cached: Boolean(cacheStatus.spleeter),
                    },
                    {
                      id: "mrx" as const,
                      name: t.mrxLabel,
                      cached: cacheStatus.mrx,
                    },
                    {
                      id: "tiger" as const,
                      name: t.tigerLabel,
                      cached: cacheStatus.tiger,
                    },
                  ] as const
                ).map((m) => (
                  <div
                    key={m.id}
                    className="flex items-center justify-between rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2"
                  >
                    <div>
                      <p className="text-xs font-medium text-[var(--ink-primary)]">{m.name}</p>
                      <p className="text-[11px] text-[var(--ink-secondary)]">
                        {m.cached ? t.cached : t.notCached}
                      </p>
                    </div>
                    {m.cached ? (
                      <span className="text-[11px] font-medium text-[var(--sage-ink)]">
                        {t.ready}
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={!isOnline || prefetchState.model !== null}
                        onClick={() => void onPrefetchModel(m.id)}
                        className="rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
                      >
                        {prefetchState.model === m.id ? `${prefetchState.pct}%` : t.cacheBtn}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* 2. Language, Theme & Storage */}
        <section className="mt-4 space-y-3.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
          <div>
            <p className="mb-2 text-xs font-semibold text-[var(--ink-primary)]">{t.language}</p>
            <div className="grid grid-cols-2 gap-1.5 rounded-xl bg-[var(--bg-subtle)] p-1">
              <button
                type="button"
                onClick={() => onChangeLang("en")}
                className={`min-h-[36px] rounded-lg px-3 text-xs font-medium transition ${
                  lang === "en"
                    ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                English
              </button>
              <button
                type="button"
                onClick={() => onChangeLang("ar")}
                className={`min-h-[36px] rounded-lg px-3 text-xs font-medium transition ${
                  lang === "ar"
                    ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                }`}
              >
                العربية
              </button>
            </div>
          </div>

          <div>
            <p className="mb-2 text-xs font-semibold text-[var(--ink-primary)]">{t.appearance}</p>
            <div className="grid grid-cols-3 gap-1.5 rounded-xl bg-[var(--bg-subtle)] p-1">
              {(
                [
                  { id: "light" as const, label: t.light, Icon: Sun },
                  { id: "dark" as const, label: t.dark, Icon: Moon },
                  { id: "system" as const, label: t.system, Icon: Monitor },
                ] as const
              ).map(({ id, label, Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => onChangeTheme(id)}
                  className={`flex min-h-[36px] items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-xs font-medium transition ${
                    themePref === id
                      ? "bg-[var(--bg-card)] text-[var(--ink-primary)] shadow-xs"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span>{label}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink-primary)]">
                <Bell className="h-4 w-4 text-[var(--ink-muted)]" />
                <span>{t.notifSectionLabel}</span>
              </div>
              {notifPerm === "granted" ? (
                <span className="rounded-full bg-[var(--sage-soft)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--sage-ink)]">
                  {t.notifEnabled}
                </span>
              ) : notifPerm === "denied" ? (
                <span className="text-[11px] text-[var(--ink-muted)]">{t.notifBlocked}</span>
              ) : notifPerm === "default" ? (
                <button
                  type="button"
                  onClick={() => {
                    void requestNotificationPermission().then((p) => {
                      setNotifPerm(p);
                      if (p === "granted") {
                        void ensurePushToken(new URL("./", window.location.href).href, lang);
                      }
                    });
                  }}
                  className="rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
                >
                  {t.notifEnableBtn}
                </button>
              ) : null}
            </div>
            {notifPerm === "granted" && isPushSupportedInBrowser() && (
              <p className="text-[11px] font-medium text-[var(--sage-ink)]">
                {t.notifPushReady}
              </p>
            )}
            <p className="text-[11px] leading-relaxed text-[var(--ink-secondary)]">
              {t.notifHint}
            </p>
          </div>

          <div className="flex items-center justify-between border-t border-[var(--border-hairline)] pt-3">
            <div className="flex items-center gap-2 text-xs text-[var(--ink-secondary)]">
              <HardDrive className="h-4 w-4 text-[var(--ink-muted)]" />
              <span>
                {t.savedVideosStorage(
                  storageSummary.count,
                  (storageSummary.totalBytes / (1024 * 1024)).toFixed(1)
                )}
              </span>
            </div>
            {storageSummary.count > 0 && (
              <button
                type="button"
                onClick={() => {
                  if (!confirmClear) {
                    setConfirmClear(true);
                  } else {
                    setConfirmClear(false);
                    void onClearLibrary();
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                  confirmClear
                    ? "bg-[var(--error-soft)] text-[var(--error-ink)]"
                    : "text-[var(--error-ink)] hover:bg-[var(--error-soft)]"
                }`}
              >
                <Trash2 className="h-3.5 w-3.5" />
                {confirmClear ? t.tapToConfirm : t.clearAll}
              </button>
            )}
          </div>
        </section>

        {/* 3. Diagnostics & Feedback */}
        <section className="mt-4 space-y-2.5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink-primary)]">
              <Bug className="h-4 w-4 text-[var(--accent)]" />
              <span>{t.diagTitle}</span>
            </div>
            <button
              type="button"
              onClick={() => {
                clearDiagLogs();
                setDiagNotice(t.diagCleared);
              }}
              className="rounded-lg px-2 py-1 text-[11px] font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
            >
              {t.diagClear}
            </button>
          </div>

          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => {
                void formatAgentDiagnosticReportAsync({ cacheStatus, lastError })
                  .then((report) => shareOrCopyDiagnosticReport(report))
                  .then((res) => {
                    if (res === "shared") setDiagNotice(t.diagShared);
                    else if (res === "copied") setDiagNotice(t.diagCopied);
                  });
              }}
              className="flex min-h-[40px] flex-1 items-center justify-center gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3.5 py-2 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-subtle)]"
            >
              <Copy className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>{t.diagShareCopy}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                void formatAgentDiagnosticReportAsync({ cacheStatus, lastError })
                  .then((report) => saveDiagnosticReportTxt(report))
                  .then((res) => {
                    if (res === "shared") setDiagNotice(t.diagShared);
                    else if (res === "downloaded") setDiagNotice(t.diagSavedTxt);
                  });
              }}
              className="flex min-h-[40px] shrink-0 items-center justify-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-xs font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-subtle)]"
            >
              <FileDown className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>{t.diagSaveTxt}</span>
            </button>
          </div>

          {diagNotice && (
            <p className="rounded-xl bg-[var(--sage-soft)] px-3 py-1.5 text-center text-[11px] font-medium text-[var(--sage-ink)]">
              {diagNotice}
            </p>
          )}
          {safeLowRam && onResetSafeLowRam && (
            <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2">
              <span className="text-[11px] text-[var(--ink-secondary)]">
                {t.safeLowRamActiveLabel}
              </span>
              <button
                type="button"
                onClick={() => {
                  onResetSafeLowRam();
                  setDiagNotice(t.safeLowRamResetDone);
                }}
                className="shrink-0 rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
              >
                {t.safeLowRamResetBtn}
              </button>
            </div>
          )}
          <p className="text-[11px] text-[var(--ink-muted)]">{t.diagPrivacyNote}</p>

          <div className="space-y-1.5 border-t border-[var(--border-hairline)] pt-2.5">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold text-[var(--ink-primary)]">
                  {t.telemetryLabel}
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                    telemetryEnabled
                      ? "bg-[var(--sage-soft)] text-[var(--sage-ink)]"
                      : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                  }`}
                >
                  {telemetryEnabled ? t.telemetryOn : t.telemetryOff}
                </span>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={telemetryEnabled}
                aria-label={t.telemetryLabel}
                onClick={() => onChangeTelemetry(!telemetryEnabled)}
                className={`inline-flex h-6 w-11 shrink-0 items-center rounded-full p-0.5 transition ${
                  telemetryEnabled
                    ? "justify-end bg-[var(--accent)]"
                    : "justify-start bg-[var(--border-hairline)]"
                }`}
              >
                <span className="h-5 w-5 rounded-full bg-white shadow-xs" />
              </button>
            </div>
            <p className="text-[11px] leading-relaxed text-[var(--ink-secondary)]">
              {t.telemetryDesc}
            </p>
          </div>
        </section>

        {/* 4. Primary Cloud GPU (Google Colab 1-Click) */}
        <ColabCloudCard
          t={t}
          directUrl={colabDirectUrl}
          directToken={colabDirectToken}
          colabState={colabState}
          colabPair={colabPair}
          onSaveDirect={onSaveColabDirect}
          onDisconnectDirect={onDisconnectColabDirect}
          onColabStateChange={onColabStateChange}
        />

        {/* 5. Collapsed Advanced / Other Cloud (HF ZeroGPU + Azure Controller) */}
        <AdvancedCloudSection
          t={t}
          lang={lang}
          colabUrl={colabUrl}
          colabKey={colabKey}
          colabState={colabState}
          onSaveColab={onSaveColab}
          onColabStateChange={onColabStateChange}
          hfSpaceUrl={hfSpaceUrl}
          hfToken={hfToken}
          onSaveHf={onSaveHf}
          quotaSummary={quotaSummary}
          quotaLoading={quotaLoading}
          onRefreshQuota={onRefreshQuota}
          activeHfPreset={activeHfPreset}
          onCloseSettings={onClose}
        />

        {/* Version footer */}
        <footer className="mt-4 flex items-center justify-between border-t border-[var(--border-hairline)] px-1 pt-3 text-[11px] text-[var(--ink-muted)]">
          <span className="font-medium text-[var(--ink-secondary)]">
            YT Clean · {t.appVersionLabel} v{appVersion}
          </span>
          <span className="font-mono" dir="ltr">
            {t.buildLabel} {appBuildId}
          </span>
        </footer>
      </div>
    </div>
  );
}
