export interface QaTextBox {
  label: string;
  color: string;
  fontSize: string;
  fontWeight: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  opacity?: number;
  allowBusyBg?: boolean;
}

declare global {
  interface Window {
    __QA_TEXT_BOXES__?: QaTextBox[];
  }
}

export interface QaConfig {
  isScreenshot: boolean;
  forcedP: number | null;
  reducedMotion: boolean;
}

export function readQaConfig(): QaConfig {
  const params = new URLSearchParams(window.location.search);
  const pRaw = params.get("p");
  const forcedP =
    pRaw !== null && pRaw.trim() !== "" && Number.isFinite(Number(pRaw))
      ? Math.max(0, Math.min(1, Number(pRaw)))
      : null;

  const isScreenshot = params.get("screenshot") === "1";
  const reducedMotion =
    params.get("reducedMotion") === "1" ||
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  return { isScreenshot, forcedP, reducedMotion };
}

function isEffectiveVisible(el: Element): boolean {
  let cur: Element | null = el;
  while (cur && cur.nodeType === 1) {
    const cs = getComputedStyle(cur);
    if (cs.display === "none" || cs.visibility === "hidden" || cs.visibility === "collapse") {
      return false;
    }
    if (Number.parseFloat(cs.opacity || "1") <= 0.02) {
      return false;
    }
    cur = cur.parentElement;
  }
  return true;
}

export function collectVisibleTextBoxes(): QaTextBox[] {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const selector =
    "h1, h2, p, a, button, .cover-title, .brand-mark";
  const boxes: QaTextBox[] = [];

  for (const el of document.querySelectorAll(selector)) {
    if (el.closest("dialog:not([open])")) continue;
    if (!isEffectiveVisible(el)) continue;
    const text = (el.textContent || "").trim();
    if (!text) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) continue;
    if (rect.right <= 0 || rect.left >= vw || rect.bottom <= 0 || rect.top >= vh) continue;

    const cs = getComputedStyle(el);
    const label =
      el.id ||
      el.className?.toString().split(/\s+/).filter(Boolean).slice(0, 2).join(".") ||
      el.tagName.toLowerCase();

    boxes.push({
      label,
      color: cs.color,
      fontSize: cs.fontSize,
      fontWeight: cs.fontWeight,
      x0: Math.max(0, rect.left),
      y0: Math.max(0, rect.top),
      x1: Math.min(vw, rect.right),
      y1: Math.min(vh, rect.bottom),
      opacity: Number.parseFloat(cs.opacity || "1"),
      allowBusyBg: el.id === "cover-title",
    });
  }

  return boxes;
}

export async function waitForVisibleImagesAndFonts(loaderEl: HTMLElement | null, isScreenshot: boolean): Promise<void> {
  if (isScreenshot && loaderEl) {
    loaderEl.style.display = "none";
  }

  const visibleImgs = Array.from(document.querySelectorAll<HTMLImageElement>("img")).filter((img) =>
    isEffectiveVisible(img)
  );

  await Promise.all(
    visibleImgs.map(
      (img) =>
        new Promise<void>((resolve) => {
          if (img.complete && img.naturalWidth > 0) {
            resolve();
            return;
          }
          const done = () => resolve();
          img.addEventListener("load", done, { once: true });
          img.addEventListener("error", done, { once: true });
          window.setTimeout(done, 8000);
        })
    )
  );

  if (document.fonts?.ready) {
    await document.fonts.ready.catch(() => {});
  }

  if (!isScreenshot && loaderEl) {
    loaderEl.classList.add("is-ready");
  }

  await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
  window.__QA_TEXT_BOXES__ = collectVisibleTextBoxes();
  document.body.id = "screenshot-ready";
}
