import { Component, type ErrorInfo, type ReactNode } from "react";
import {
  formatAgentDiagnosticReportAsync,
  logDiag,
  shareOrCopyDiagnosticReport,
} from "../lib/diagnostics.ts";
import { redactSecrets } from "../lib/redact.ts";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  errorMessage: string;
  copiedNotice: string | null;
}

/**
 * Top-level React ErrorBoundary catching unexpected render/lifecycle exceptions
 * and offering reload + redacted diagnostic export recovery controls.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = {
    hasError: false,
    errorMessage: "",
    copiedNotice: null,
  };

  static getDerivedStateFromError(error: Error): Partial<State> {
    return {
      hasError: true,
      errorMessage: redactSecrets(error?.message || "Unexpected UI error"),
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    logDiag("react_error_boundary", {
      msg: redactSecrets(error?.message || "Unexpected UI error"),
      stack: redactSecrets((info.componentStack || error?.stack || "").slice(0, 300)),
    });
  }

  private handleCopyDiag = () => {
    void formatAgentDiagnosticReportAsync({ lastError: this.state.errorMessage })
      .then((report) => shareOrCopyDiagnosticReport(report))
      .then((res) => {
        this.setState({
          copiedNotice:
            res === "shared"
              ? "Diagnostics shared."
              : res === "copied"
                ? "Diagnostics copied to clipboard."
                : "Unable to copy diagnostics.",
        });
      })
      .catch(() => {
        this.setState({ copiedNotice: "Unable to copy diagnostics." });
      });
  };

  render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="flex min-h-screen items-center justify-center bg-[var(--bg-canvas)] p-6 text-[var(--ink-primary)]">
        <div className="w-full max-w-md rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-card)] p-6 shadow-xl">
          <h1 className="font-serif-editorial text-xl font-semibold text-[var(--ink-primary)]">
            Something went wrong
          </h1>
          <p className="mt-2 text-sm text-[var(--ink-secondary)]">
            YT Clean hit an unexpected interface error. Your saved library and local checkpoints remain safe.
          </p>
          {this.state.errorMessage && (
            <pre className="mt-3 max-h-28 overflow-auto rounded-xl bg-[var(--bg-subtle)] p-3 text-xs text-[var(--ink-secondary)]">
              {this.state.errorMessage}
            </pre>
          )}
          {this.state.copiedNotice && (
            <p className="mt-2 text-xs text-[var(--accent)]">{this.state.copiedNotice}</p>
          )}
          <div className="mt-5 flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="min-h-[42px] flex-1 rounded-xl bg-[var(--accent)] px-4 py-2 text-sm font-semibold text-[var(--accent-ink)] transition hover:bg-[var(--accent-hover)]"
            >
              Reload app
            </button>
            <button
              type="button"
              onClick={this.handleCopyDiag}
              className="min-h-[42px] rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-2 text-sm font-medium text-[var(--ink-primary)] transition hover:bg-[var(--bg-hover)]"
            >
              Copy diagnostics
            </button>
            <button
              type="button"
              onClick={() =>
                this.setState({ hasError: false, errorMessage: "", copiedNotice: null })
              }
              className="min-h-[42px] rounded-xl border border-[var(--border-hairline)] px-4 py-2 text-sm font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-subtle)]"
            >
              Try recovering
            </button>
          </div>
        </div>
      </div>
    );
  }
}
