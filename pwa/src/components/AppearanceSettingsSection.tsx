import { Monitor, Moon, Snowflake, Sun } from "lucide-react";
import { MESSAGES, type Language } from "../lib/i18n.ts";
import type { ThemePreference } from "../lib/smartRouter.ts";

interface Props {
  lang: Language;
  onChangeLang: (lang: Language) => void;
  themePref: ThemePreference;
  onChangeTheme: (theme: ThemePreference) => void;
  snowEnabled: boolean;
  onChangeSnow: (enabled: boolean) => void;
}

/**
 * Language, color scheme, and toggleable winter snow controls for SettingsModal.
 */
export function AppearanceSettingsSection({
  lang,
  onChangeLang,
  themePref,
  onChangeTheme,
  snowEnabled,
  onChangeSnow,
}: Props) {
  const t = MESSAGES[lang];

  return (
    <>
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

      <div className="flex items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <div
            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-xl transition ${
              snowEnabled
                ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                : "bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
            }`}
          >
            <Snowflake className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-[var(--ink-primary)]">{t.snowThemeLabel}</p>
            <p className="text-[11px] leading-snug text-[var(--ink-secondary)]">
              {t.snowThemeDesc}
            </p>
          </div>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={snowEnabled}
          aria-label={t.snowThemeLabel}
          onClick={() => onChangeSnow(!snowEnabled)}
          className={`inline-flex min-h-[32px] shrink-0 items-center gap-1.5 rounded-full px-3 text-[11px] font-semibold transition ${
            snowEnabled
              ? "bg-[var(--accent)] text-[var(--accent-ink)] hover:bg-[var(--accent-hover)]"
              : "bg-[var(--bg-subtle)] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink-primary)]"
          }`}
        >
          <span>{snowEnabled ? t.snowOn : t.snowOff}</span>
        </button>
      </div>
    </>
  );
}
