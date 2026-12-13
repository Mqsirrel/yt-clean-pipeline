import "./showcase.css";
import { SHOWCASE_COPY, type ShowcaseLang } from "./scenes.ts";
import { createStageRenderer, type StageNodes } from "./stageEngine.ts";
import { readQaConfig, waitForVisibleImagesAndFonts } from "./qaBridge.ts";

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing showcase element #${id}`);
  return el as T;
}

function getInitialLang(): ShowcaseLang {
  try {
    const saved = localStorage.getItem("ytclean_lang");
    if (saved === "ar" || saved === "en") return saved;
  } catch {
    // Ignore storage access errors
  }
  return document.documentElement.lang === "ar" ? "ar" : "en";
}

function applyCopy(lang: ShowcaseLang): void {
  const copy = SHOWCASE_COPY[lang];
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";

  byId("nav-wordmark").textContent = copy.brand;
  byId("lang-toggle-btn").textContent = copy.langBtn;
  byId("open-specs-btn").textContent = copy.specsBtn;
  byId("open-studio-nav").textContent = copy.openStudioBtn;
  byId("cover-title").textContent = copy.coverTitle;
  byId("finale-open-btn").textContent = copy.openStudioBtn;
  byId("finale-specs-btn").textContent = copy.specsBtn;
  byId("specs-title").textContent = copy.specsTitle;
  byId("dialog-open-studio").textContent = copy.openStudioBtn;

  for (const [key, beat] of Object.entries(copy.beats)) {
    byId(`beat-${key}-h`).textContent = beat.headline;
    byId(`beat-${key}-p`).textContent = beat.body;
  }

  const specsBody = byId("specs-body");
  specsBody.replaceChildren(
    ...copy.specsParagraphs.map((item) => {
      const p = document.createElement("p");
      const strong = document.createElement("strong");
      strong.textContent = `${item.lead} `;
      p.append(strong, document.createTextNode(item.text));
      return p;
    })
  );
}

function warmDecodeOffscreenLayers(): void {
  const imgs = Array.from(document.querySelectorAll<HTMLImageElement>(".plane")).slice(3);
  const run = () => {
    for (const img of imgs) {
      if (typeof img.decode === "function") {
        void img.decode().catch(() => {});
      }
    }
  };
  if (typeof window.requestIdleCallback === "function") {
    window.requestIdleCallback(run);
  } else {
    globalThis.setTimeout(run, 350);
  }
}

function main(): void {
  const qa = readQaConfig();
  let lang = getInitialLang();
  applyCopy(lang);

  const sceneGroup = (n: number) => ({
    root: byId(`scene-${n}`),
    scene: byId(`s${n}-scene`),
    mid: byId(`s${n}-mid`),
    near: byId(`s${n}-near`),
  });

  const nodes: StageNodes = {
    cornerNav: byId("corner-nav"),
    coverTitle: byId("cover-title"),
    scenes: [sceneGroup(1), sceneGroup(2), sceneGroup(3), sceneGroup(4), sceneGroup(5)],
    wipeColumn: byId("wipe-column"),
    doorsLeft: byId("doors-left"),
    doorsRight: byId("doors-right"),
    overheadBaffle: byId("overhead-baffle"),
    beats: [byId("beat-1"), byId("beat-2"), byId("beat-3"), byId("beat-4"), byId("beat-5")],
  };

  const render = createStageRenderer(nodes);

  const specsDialog = byId<HTMLDialogElement>("specs-dialog");
  const openSpecs = () => {
    if (!specsDialog.open) specsDialog.showModal();
  };
  byId("open-specs-btn").addEventListener("click", openSpecs);
  byId("finale-specs-btn").addEventListener("click", openSpecs);
  byId("close-specs-btn").addEventListener("click", () => specsDialog.close());
  specsDialog.addEventListener("click", (e) => {
    if (e.target === specsDialog) specsDialog.close();
  });

  byId("lang-toggle-btn").addEventListener("click", () => {
    lang = lang === "en" ? "ar" : "en";
    try {
      localStorage.setItem("ytclean_lang", lang);
    } catch {
      // Ignore storage errors
    }
    applyCopy(lang);
  });

  byId("nav-wordmark").addEventListener("click", (e) => {
    e.preventDefault();
    window.scrollTo({ top: 0, behavior: qa.reducedMotion ? "auto" : "smooth" });
  });

  const computeScrollP = (): number => {
    if (qa.forcedP !== null) return qa.forcedP;
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    return window.scrollY / maxScroll;
  };

  let targetP = computeScrollP();
  let currentP = targetP;
  let targetPx = 0;
  let targetPy = 0;
  let currentPx = 0;
  let currentPy = 0;
  let rafId = 0;

  const allowPointer =
    !qa.reducedMotion &&
    !qa.isScreenshot &&
    Boolean(window.matchMedia?.("(pointer: fine)").matches);

  const tick = () => {
    rafId = 0;
    if (qa.isScreenshot || qa.reducedMotion) {
      currentP = targetP;
      currentPx = 0;
      currentPy = 0;
      render(currentP, 0, 0, true);
      return;
    }

    currentP += (targetP - currentP) * 0.16;
    currentPx += (targetPx - currentPx) * 0.12;
    currentPy += (targetPy - currentPy) * 0.12;
    render(currentP, currentPx, currentPy, false);

    if (
      Math.abs(targetP - currentP) > 0.0002 ||
      Math.abs(targetPx - currentPx) > 0.002 ||
      Math.abs(targetPy - currentPy) > 0.002
    ) {
      rafId = requestAnimationFrame(tick);
    }
  };

  const schedule = () => {
    if (!rafId) rafId = requestAnimationFrame(tick);
  };

  if (qa.forcedP !== null) {
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    window.scrollTo(0, qa.forcedP * maxScroll);
  }

  render(currentP, 0, 0, qa.reducedMotion || qa.isScreenshot);

  window.addEventListener(
    "scroll",
    () => {
      targetP = computeScrollP();
      schedule();
    },
    { passive: true }
  );

  if (allowPointer) {
    window.addEventListener(
      "pointermove",
      (e) => {
        targetPx = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
        targetPy = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
        schedule();
      },
      { passive: true }
    );
  }

  const loader = document.getElementById("stage-loader");
  void waitForVisibleImagesAndFonts(loader, qa.isScreenshot).then(() => {
    if (!qa.isScreenshot) {
      warmDecodeOffscreenLayers();
    }
  });
}

main();
