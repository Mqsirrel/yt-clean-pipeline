import { useEffect, useState } from "react";
import { CheckCircle2, Compass, Moon, Settings, Snowflake, Sun, WifiOff } from "lucide-react";
import type { Messages } from "../lib/i18n.ts";

interface Props {
  t: Messages;
  isOnline: boolean;
  anyOfflineCached: boolean;
  snowEnabled: boolean;
  resolvedTheme: "light" | "dark";
  onToggleLang: () => void;
  onToggleSnow: () => void;
  onToggleTheme: () => void;
  onOpenSettings: () => void;
}

/**
 * Translucent bar-free corner studio header over the spatial hero band,
 * fading into a subtle frosted bar once scrolled down.
 */
export function StudioHeader({
  t,
  isOnline,
  anyOfflineCached,
  snowEnabled,
  resolvedTheme,
  onToggleLang,
  onToggleSnow,
  onToggleTheme,
  onOpenSettings,
}: Props) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className={`fixed inset-x-0 top-0 z-40 transition-colors duration-200 ${
        scrolled
          ? "border-b border-[var(--border-hairline)]/80 bg-[var(--bg-canvas)]/90 backdrop-blur-md"
          : "border-b border-transparent bg-transparent"
      }`}
    >
      <div className="mx-auto flex max-w-xl items-center justify-between gap-2 px-4 py-2.5 pt-[calc(0.65rem+env(safe-area-inset-top))] sm:px-6 lg:max-w-5xl lg:px-10">
        <div className="flex min-w-0 items-center gap-2.5">
          <div
            aria-hidden="true"
            style={{ boxShadow: "var(--ceramic-bevel)" }}
            className="h-8 w-8 shrink-0 overflow-hidden rounded-xl border border-[var(--border-hairline)]/80 bg-[var(--bg-card)]"
          >
            <img
              src="./icons/icon-192.png"
              alt=""
              width={32}
              height={32}
              className="h-full w-full object-cover"
            />
          </div>
          <span
            dir="ltr"
            className="font-serif-editorial truncate text-base font-semibold tracking-tight text-[var(--ink-primary)] sm:text-lg"
          >
            YT Clean
          </span>
        </div>

        <div className="flex items-center gap-1 sm:gap-1.5">
          {!isOnline ? (
            <button
              type="button"
              onClick={onOpenSettings}
              className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full bg-[var(--surface-glass)] px-2.5 py-1 text-xs font-medium text-[var(--ink-secondary)] backdrop-blur-sm transition hover:bg-[var(--bg-card)]"
            >
              <WifiOff className="h-3.5 w-3.5" />
              <span>{t.offline}</span>
            </button>
          ) : (
            anyOfflineCached && (
              <button
                type="button"
                onClick={onOpenSettings}
                className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full bg-[var(--sage-soft)]/90 px-2.5 py-1 text-xs font-medium text-[var(--sage-ink)] backdrop-blur-sm transition hover:brightness-95"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">{t.readyOffline}</span>
                <span className="sm:hidden">{t.readyOfflineShort}</span>
              </button>
            )
          )}

          <div className="flex items-center gap-0.5">
            <a
              href="./showcase"
              aria-label={t.showcaseAria}
              title={t.showcaseAria}
              className="hidden h-8 items-center justify-center gap-1.5 rounded-full px-2.5 text-xs font-medium text-[var(--ink-secondary)] transition hover:bg-[var(--bg-card)]/75 hover:text-[var(--ink-primary)] md:inline-flex"
            >
              <Compass className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>{t.showcaseLink}</span>
            </a>

            <button
              type="button"
              onClick={onToggleLang}
              aria-label={t.switchLangAria}
              className="flex h-8 min-w-[36px] items-center justify-center rounded-full px-2 text-xs font-semibold text-[var(--ink-primary)] transition hover:bg-[var(--bg-card)]/75"
            >
              {t.switchLangLabel}
            </button>

            <button
              type="button"
              onClick={onToggleSnow}
              aria-label={t.toggleSnowAria}
              aria-pressed={snowEnabled}
              title={t.toggleSnowAria}
              className={`flex h-8 w-8 items-center justify-center rounded-full transition ${
                snowEnabled
                  ? "bg-[var(--bg-card)]/85 text-[var(--accent)] shadow-xs"
                  : "text-[var(--ink-secondary)] hover:bg-[var(--bg-card)]/75 hover:text-[var(--ink-primary)]"
              }`}
            >
              <Snowflake className="h-3.5 w-3.5" />
            </button>

            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={t.toggleThemeAria}
              className="flex h-8 w-8 items-center justify-center rounded-full text-[var(--ink-secondary)] transition hover:bg-[var(--bg-card)]/75 hover:text-[var(--ink-primary)]"
            >
              {resolvedTheme === "dark" ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Moon className="h-3.5 w-3.5" />
              )}
            </button>

            <button
              type="button"
              onClick={onOpenSettings}
              aria-label={t.settingsAria}
              className="flex h-8 w-8 items-center justify-center rounded-full text-[var(--ink-secondary)] transition hover:bg-[var(--bg-card)]/75 hover:text-[var(--ink-primary)]"
            >
              <Settings className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
