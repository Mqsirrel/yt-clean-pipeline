import { useEffect, useState } from "react";
import {
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  KeyRound,
  Loader2,
  RefreshCw,
  Unplug,
  Zap,
} from "lucide-react";
import type { ColabControllerStatus } from "../lib/colabClient.ts";
import {
  COLAB_NOTEBOOK_URL,
  checkDirectColabHealth,
  parseColabConnectInput,
} from "../lib/colabConnect.ts";
import { generatePairingCode, isValidPairingCode } from "../lib/colabPairing.ts";
import type { Messages } from "../lib/i18n.ts";

export interface ColabPairControls {
  code: string;
  onSave: (code: string) => void;
  onReconnect: () => Promise<boolean>;
}

interface Props {
  t: Messages;
  directUrl: string;
  directToken: string;
  colabState: ColabControllerStatus;
  colabPair: ColabPairControls;
  onSaveDirect: (url: string, token: string) => void;
  onDisconnectDirect: () => void;
  onColabStateChange: (next: ColabControllerStatus) => void;
}

export function ColabCloudCard({
  t,
  directUrl,
  directToken,
  colabState,
  colabPair,
  onSaveDirect,
  onDisconnectDirect,
  onColabStateChange,
}: Props) {
  const [linkInput, setLinkInput] = useState(() =>
    directUrl ? (directToken ? `${directUrl}#token=${directToken}` : directUrl) : ""
  );
  const [tokenInput, setTokenInput] = useState(directToken);
  const [pairInput, setPairInput] = useState(colabPair.code);
  const [pairCopied, setPairCopied] = useState(false);
  const [pairBusy, setPairBusy] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    setLinkInput(directUrl ? (directToken ? `${directUrl}#token=${directToken}` : directUrl) : "");
    setTokenInput(directToken);
    setMsg(null);
  }, [directUrl, directToken]);

  useEffect(() => {
    setPairInput(colabPair.code);
  }, [colabPair.code]);

  const handleGeneratePair = () => {
    const code = generatePairingCode();
    setPairInput(code);
    colabPair.onSave(code);
    setPairCopied(false);
    setMsg(null);
  };

  const handleCopyPair = async () => {
    const clean = pairInput.trim();
    if (!clean) return;
    try {
      await navigator.clipboard.writeText(clean);
      setPairCopied(true);
      window.setTimeout(() => setPairCopied(false), 2000);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleFindPaired = async () => {
    const clean = pairInput.trim();
    colabPair.onSave(clean);
    if (!isValidPairingCode(clean)) return;
    setPairBusy(true);
    setMsg(null);
    try {
      const found = await colabPair.onReconnect();
      if (!found) {
        setMsg({ ok: false, text: t.colabPairNotFound });
      }
    } finally {
      setPairBusy(false);
    }
  };

  const isConfigured = Boolean(directUrl.trim() && directToken.trim());
  const isReady = isConfigured && colabState.status === "ready";
  const isError = isConfigured && colabState.status === "error";

  const parsedPreview = parseColabConnectInput(linkInput);
  const needsExplicitToken = Boolean(
    parsedPreview && !parsedPreview.token && !tokenInput.trim()
  );

  const handleConnect = async () => {
    const parsed = parseColabConnectInput(linkInput);
    const resolvedUrl = parsed?.tunnelUrl || "";
    const resolvedToken = (parsed?.token || tokenInput).trim();
    if (!resolvedUrl || !resolvedToken) {
      setMsg({
        ok: false,
        text: t.colabConnectInputPlaceholder,
      });
      return;
    }

    onSaveDirect(resolvedUrl, resolvedToken);
    setLinkInput(`${resolvedUrl}#token=${resolvedToken}`);
    setTokenInput(resolvedToken);
    setBusy(true);
    setMsg(null);
    try {
      const next = await checkDirectColabHealth(resolvedUrl, resolvedToken);
      onColabStateChange(next);
      if (next.status === "ready") {
        setMsg({
          ok: true,
          text: t.colabAutoConnectedToast(next.gpuName || next.gpuTier || "T4"),
        });
      } else {
        setMsg({
          ok: false,
          text: next.lastError || t.colabStatusDisconnected,
        });
      }
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = () => {
    onDisconnectDirect();
    setLinkInput("");
    setTokenInput("");
    setMsg(null);
  };

  return (
    <section className="mt-4 space-y-3 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-[var(--ink-primary)]">
          <Zap className="h-4 w-4 text-[var(--accent)]" />
          <span>{t.colabCardTitle}</span>
          <span className="rounded-full bg-[var(--accent-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--accent)]">
            {t.colabPrimaryBadge}
          </span>
        </div>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
            isReady
              ? "bg-[var(--sage-soft)] text-[var(--sage-ink)]"
              : isError
                ? "bg-[var(--error-soft)] text-[var(--error-ink)]"
                : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)]"
          }`}
        >
          {isReady ? (
            <>
              <CheckCircle2 className="h-3 w-3" />
              <span>
                {t.colabStatusReady}
                {colabState.gpuTier ? ` · ${colabState.gpuTier}` : ""}
              </span>
            </>
          ) : isError ? (
            <span>{t.colabStatusDisconnected}</span>
          ) : (
            <span>{t.colabStatusNotConnected}</span>
          )}
        </span>
      </div>

      <a
        href={COLAB_NOTEBOOK_URL}
        target="_blank"
        rel="noopener noreferrer"
        className="flex min-h-[44px] w-full items-center justify-center gap-2 rounded-xl bg-[var(--accent)] px-4 py-2.5 text-xs font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)]"
      >
        <Zap className="h-4 w-4" />
        <span>{t.colabOpenNotebookBtn}</span>
        <ExternalLink className="h-3.5 w-3.5 opacity-80" />
      </a>

      <p className="text-[11px] leading-relaxed text-[var(--ink-secondary)]">
        {t.colabQuickHint}
      </p>

      <div className="space-y-2 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] p-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--ink-primary)]">
            <KeyRound className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span>{t.colabPairTitle}</span>
          </div>
          <button
            type="button"
            onClick={handleGeneratePair}
            className="rounded-lg bg-[var(--bg-subtle)] px-2 py-1 text-[11px] font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
          >
            {t.colabPairGenerateBtn}
          </button>
        </div>
        <div className="flex gap-1.5">
          <input
            type="text"
            dir="ltr"
            autoComplete="off"
            spellCheck={false}
            value={pairInput}
            onChange={(e) => {
              const val = e.target.value;
              setPairInput(val);
              colabPair.onSave(val);
            }}
            placeholder={t.colabPairPlaceholder}
            className="min-h-[38px] min-w-0 flex-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
          />
          <button
            type="button"
            disabled={!pairInput.trim()}
            onClick={() => void handleCopyPair()}
            className="inline-flex min-h-[38px] shrink-0 items-center gap-1 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2.5 py-1.5 text-[11px] font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-40"
          >
            {pairCopied ? <Check className="h-3.5 w-3.5 text-[var(--sage-ink)]" /> : <Copy className="h-3.5 w-3.5" />}
            <span>{pairCopied ? t.colabPairCopied : t.colabPairCopyBtn}</span>
          </button>
        </div>
        <p className="text-[11px] leading-relaxed text-[var(--ink-secondary)]">
          {t.colabPairHint}
        </p>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[10px] text-[var(--ink-muted)]">{t.colabKeepAliveHint}</span>
          <button
            type="button"
            disabled={pairBusy || !isValidPairingCode(pairInput)}
            onClick={() => void handleFindPaired()}
            className="inline-flex min-h-[32px] shrink-0 items-center gap-1.5 rounded-lg bg-[var(--bg-subtle)] px-2.5 py-1 text-[11px] font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)] disabled:opacity-40"
          >
            {pairBusy ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />}
            <span>{t.colabPairFindBtn}</span>
          </button>
        </div>
      </div>

      <div>
        <label className="mb-1 block text-xs font-medium text-[var(--ink-primary)]">
          {t.colabConnectInputLabel}
        </label>
        <input
          type="text"
          dir="ltr"
          autoComplete="off"
          spellCheck={false}
          value={linkInput}
          onChange={(e) => setLinkInput(e.target.value)}
          placeholder={t.colabConnectInputPlaceholder}
          className="min-h-[42px] w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-start font-mono text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
        />
      </div>

      {needsExplicitToken && (
        <div>
          <label className="mb-1 block text-xs font-medium text-[var(--ink-primary)]">
            {t.colabTokenOptionalLabel}
          </label>
          <input
            type="password"
            dir="ltr"
            autoComplete="off"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="••••••••"
            className="min-h-[40px] w-full rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-start font-mono text-xs text-[var(--ink-primary)] placeholder-[var(--ink-muted)] focus:border-[var(--accent)] focus:outline-none"
          />
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => void handleConnect()}
          disabled={busy || !linkInput.trim()}
          className="flex min-h-[40px] flex-1 items-center justify-center gap-1.5 rounded-xl bg-[var(--btn-dark)] px-4 py-2 text-xs font-semibold text-[var(--btn-dark-ink)] transition hover:bg-[var(--btn-dark-hover)] disabled:opacity-50"
        >
          {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          <span>{t.colabConnectBtn}</span>
        </button>
        {isConfigured && (
          <button
            type="button"
            onClick={handleDisconnect}
            disabled={busy}
            className="flex min-h-[40px] items-center gap-1.5 rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3.5 py-2 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)] disabled:opacity-50"
          >
            <Unplug className="h-3.5 w-3.5" />
            <span>{t.colabDisconnectBtn}</span>
          </button>
        )}
      </div>

      {msg && (
        <p
          className={`rounded-xl px-3 py-2 text-xs ${
            msg.ok
              ? "bg-[var(--sage-soft)] text-[var(--sage-ink)]"
              : "bg-[var(--error-soft)] text-[var(--error-ink)]"
          }`}
        >
          {msg.text}
        </p>
      )}
    </section>
  );
}
