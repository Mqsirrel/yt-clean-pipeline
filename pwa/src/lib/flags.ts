/**
 * Centralized typed registry of persisted PWA feature/crash-guard flags in localStorage.
 */
export const LS_INFLIGHT_SEP = "ytclean_inflight_sep";
export const LS_SAFE_LOW_RAM = "ytclean_safe_low_ram";
export const LS_SAFE_LOW_RAM_VER = "ytclean_safe_low_ram_ver";
export const LS_SAFE_LOW_RAM_AT = "ytclean_safe_low_ram_at";
export const SAFE_LOW_RAM_TTL_MS = 24 * 60 * 60 * 1000;

export function safeGetStorageItem(
  key: string,
  storage?: Pick<Storage, "getItem">
): string | null {
  try {
    return (storage ?? globalThis.localStorage)?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

export function safeSetStorageItem(
  key: string,
  value: string,
  storage?: Pick<Storage, "setItem">
): void {
  try {
    (storage ?? globalThis.localStorage)?.setItem(key, value);
  } catch {
    // Ignore storage access errors (private browsing / quota)
  }
}

export function safeRemoveStorageItem(
  key: string,
  storage?: Pick<Storage, "removeItem">
): void {
  try {
    (storage ?? globalThis.localStorage)?.removeItem(key);
  } catch {
    // Ignore storage access errors
  }
}

export function clearSafeLowRamFlags(storage?: Pick<Storage, "removeItem">): void {
  safeRemoveStorageItem(LS_SAFE_LOW_RAM, storage);
  safeRemoveStorageItem(LS_SAFE_LOW_RAM_VER, storage);
  safeRemoveStorageItem(LS_SAFE_LOW_RAM_AT, storage);
  safeRemoveStorageItem(LS_INFLIGHT_SEP, storage);
}
