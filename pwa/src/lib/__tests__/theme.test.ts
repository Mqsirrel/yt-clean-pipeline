import { describe, expect, it } from "vitest";
import {
  LS_SNOW,
  LS_THEME,
  readInitialSnowEnabled,
  readInitialThemePref,
  resolveActualTheme,
  resolveThemeColor,
} from "../useTheme.ts";

function makeStorage(values: Record<string, string>) {
  return {
    getItem(key: string) {
      return Object.prototype.hasOwnProperty.call(values, key) ? values[key] : null;
    },
  };
}

function throwingStorage() {
  return {
    getItem() {
      throw new Error("storage blocked");
    },
  };
}

describe("theme and snow helpers", () => {
  it("resolves light, dark, and system theme preferences", () => {
    expect(resolveActualTheme("light", true)).toBe("light");
    expect(resolveActualTheme("dark", false)).toBe("dark");
    expect(resolveActualTheme("system", true)).toBe("dark");
    expect(resolveActualTheme("system", false)).toBe("light");
  });

  it("computes browser theme-color for all theme and snow combinations", () => {
    expect(resolveThemeColor("light", false)).toBe("#FAF9F5");
    expect(resolveThemeColor("light", true)).toBe("#F3F7FB");
    expect(resolveThemeColor("dark", false)).toBe("#1B1A18");
    expect(resolveThemeColor("dark", true)).toBe("#0F1722");
  });

  it("defaults snow theme to enabled unless explicitly stored as false", () => {
    expect(readInitialSnowEnabled(makeStorage({}))).toBe(true);
    expect(readInitialSnowEnabled(makeStorage({ [LS_SNOW]: "true" }))).toBe(true);
    expect(readInitialSnowEnabled(makeStorage({ [LS_SNOW]: "unexpected" }))).toBe(true);
    expect(readInitialSnowEnabled(makeStorage({ [LS_SNOW]: "false" }))).toBe(false);
    expect(readInitialSnowEnabled(throwingStorage())).toBe(true);
  });

  it("reads theme preference with safe light fallback", () => {
    expect(readInitialThemePref(makeStorage({}))).toBe("light");
    expect(readInitialThemePref(makeStorage({ [LS_THEME]: "dark" }))).toBe("dark");
    expect(readInitialThemePref(makeStorage({ [LS_THEME]: "system" }))).toBe("system");
    expect(readInitialThemePref(makeStorage({ [LS_THEME]: "invalid" }))).toBe("light");
    expect(readInitialThemePref(throwingStorage())).toBe("light");
  });
});
