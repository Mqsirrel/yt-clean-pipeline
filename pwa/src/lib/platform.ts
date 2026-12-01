export function isMobileOrIos(): boolean {
  const nav = globalThis.navigator as
    | (Navigator & { maxTouchPoints?: number })
    | undefined;
  if (!nav?.userAgent) return false;
  if (/iPad|iPhone|iPod|Android/i.test(nav.userAgent)) return true;
  if (/Macintosh/i.test(nav.userAgent) && (nav.maxTouchPoints ?? 0) > 1) return true;
  return false;
}
