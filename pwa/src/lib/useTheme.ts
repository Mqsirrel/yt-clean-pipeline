import { useCallback, useEffect, useState } from "react";
import type { ThemePreference } from "./smartRouter.ts";

export const LS_THEME = "ytclean_theme";
export const LS_SNOW = "ytclean_snow";

const ALLOWED_THEMES: readonly ThemePreference[] = ["light", "dark", "system"];

type StorageReader = Pick<Storage, "getItem">;

function defaultStorage(): StorageReader | null {
  try {
    return typeof localStorage !== "undefined" ? localStorage : null;
  } catch {
    return null;
  }
}

export function readInitialThemePref(storage?: StorageReader | null): ThemePreference {
  try {
    const store = storage === undefined ? defaultStorage() : storage;
    const val = store?.getItem(LS_THEME);
    return val && (ALLOWED_THEMES as readonly string[]).includes(val)
      ? (val as ThemePreference)
      : "light";
  } catch {
    return "light";
  }
}

export function readInitialSnowEnabled(storage?: StorageReader | null): boolean {
  try {
    const store = storage === undefined ? defaultStorage() : storage;
    return store?.getItem(LS_SNOW) !== "false";
  } catch {
    return true;
  }
}

export function resolveActualTheme(pref: ThemePreference, prefersDark?: boolean): "light" | "dark" {
  if (pref === "system") {
    const isDark =
      prefersDark !== undefined
        ? prefersDark
        : typeof window !== "undefined" &&
          Boolean(window.matchMedia?.("(prefers-color-scheme: dark)").matches);
    return isDark ? "dark" : "light";
  }
  return pref;
}

export function resolveThemeColor(theme: "light" | "dark", snowEnabled: boolean): string {
  if (theme === "dark") {
    return snowEnabled ? "#0F1722" : "#1B1A18";
  }
  return snowEnabled ? "#F3F7FB" : "#FAF9F5";
}

/**
 * Manages light/dark/system preference and the toggleable winter snow theme overlay.
 */
export function useTheme() {
  const [themePref, setThemePref] = useState<ThemePreference>(() => readInitialThemePref());
  const [resolvedTheme, setResolvedTheme] = useState<"light" | "dark">(() =>
    resolveActualTheme(readInitialThemePref())
  );
  const [snowEnabled, setSnowEnabled] = useState<boolean>(() => readInitialSnowEnabled());

  useEffect(() => {
    const apply = () => {
      const next = resolveActualTheme(themePref);
      setResolvedTheme(next);
      document.documentElement.dataset.theme = next;
      document.documentElement.dataset.snow = snowEnabled ? "on" : "off";
      const meta = document.getElementById("theme-color-meta");
      if (meta) {
        meta.setAttribute("content", resolveThemeColor(next, snowEnabled));
      }
    };
    apply();
    try {
      localStorage.setItem(LS_THEME, themePref);
      localStorage.setItem(LS_SNOW, String(snowEnabled));
    } catch {
      // Ignore storage quota errors
    }
    if (themePref === "system" && window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      mq.addEventListener("change", apply);
      return () => mq.removeEventListener("change", apply);
    }
  }, [themePref, snowEnabled]);

  const toggleTheme = useCallback(() => {
    setThemePref(resolvedTheme === "dark" ? "light" : "dark");
  }, [resolvedTheme]);

  const toggleSnow = useCallback(() => {
    setSnowEnabled((prev) => !prev);
  }, []);

  return {
    themePref,
    setThemePref,
    resolvedTheme,
    snowEnabled,
    setSnowEnabled,
    toggleTheme,
    toggleSnow,
  };
}
