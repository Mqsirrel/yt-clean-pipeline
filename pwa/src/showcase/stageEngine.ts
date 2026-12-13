import { SHOWCASE_WINDOWS, WIPE_COLUMN_SPINE } from "./scenes.ts";

interface SceneElements {
  root: HTMLElement;
  scene: HTMLElement;
  mid: HTMLElement;
  near: HTMLElement;
}

export interface StageNodes {
  cornerNav: HTMLElement;
  coverTitle: HTMLElement;
  scenes: [SceneElements, SceneElements, SceneElements, SceneElements, SceneElements];
  wipeColumn: HTMLElement;
  doorsLeft: HTMLElement;
  doorsRight: HTMLElement;
  overheadBaffle: HTMLElement;
  beats: [HTMLElement, HTMLElement, HTMLElement, HTMLElement, HTMLElement];
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

const smoothstep = (edge0: number, edge1: number, x: number): number => {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
};

function hideScene(s: SceneElements): void {
  if (s.root.style.visibility !== "hidden") {
    s.root.style.visibility = "hidden";
    s.root.style.clipPath = "none";
    s.root.style.transform = "none";
    s.scene.style.transform = "none";
    s.mid.style.transform = "none";
    s.near.style.transform = "none";
    s.near.style.filter = "none";
  }
}

function showScene(
  s: SceneElements,
  localT: number,
  px: number,
  py: number,
  opts: { zIndex: number; clipPath?: string; rootY?: number; nearBlurPx?: number }
): void {
  s.root.style.visibility = "visible";
  s.root.style.zIndex = String(opts.zIndex);
  s.root.style.clipPath = opts.clipPath ?? "none";
  s.root.style.transform = opts.rootY ? `translate3d(0, ${opts.rootY.toFixed(3)}%, 0)` : "none";

  const drift = localT - 0.5;
  s.scene.style.transform = `translate3d(${(px * 0.45).toFixed(2)}px, ${(drift * -18 + py * 0.4).toFixed(2)}px, 0)`;
  s.mid.style.transform = `translate3d(${(-px * 1.1).toFixed(2)}px, ${(drift * -42 - py * 0.9).toFixed(2)}px, 0)`;
  s.near.style.transform = `translate3d(${(-px * 2.2).toFixed(2)}px, ${(drift * -78 - py * 1.8).toFixed(2)}px, 0)`;

  if (opts.nearBlurPx && opts.nearBlurPx > 0.25) {
    s.near.style.filter = `blur(${opts.nearBlurPx.toFixed(2)}px)`;
  } else if (s.near.style.filter !== "none") {
    s.near.style.filter = "none";
  }
}

function hideWipe(el: HTMLElement): void {
  if (el.style.visibility !== "hidden") {
    el.style.visibility = "hidden";
    el.style.transform = "none";
  }
}

function updateBeat(el: HTMLElement, start: number, end: number, p: number, isFinale = false): void {
  const fadeInEnd = Math.min(end, start + 0.018);
  const fadeOutStart = isFinale ? end + 1 : Math.max(start, end - 0.024);
  let alpha = 0;

  if (p >= start && p <= end) {
    if (p < fadeInEnd) {
      alpha = smoothstep(start, fadeInEnd, p);
    } else if (!isFinale && p > fadeOutStart) {
      alpha = 1 - smoothstep(fadeOutStart, end, p);
    } else {
      alpha = 1;
    }
  }

  if (alpha <= 0.01) {
    el.style.opacity = "0";
    el.style.visibility = "hidden";
    el.classList.remove("is-active");
  } else {
    el.style.opacity = alpha.toFixed(3);
    el.style.visibility = "visible";
    el.classList.add("is-active");
  }
}

export function createStageRenderer(nodes: StageNodes) {
  return function renderAtProgress(
    rawP: number,
    pointerX: number,
    pointerY: number,
    reducedMotion: boolean
  ): void {
    const p = clamp01(rawP);
    const px = reducedMotion ? 0 : pointerX * 14;
    const py = reducedMotion ? 0 : pointerY * 9;

    // Bar-free corner header hidden & inert at p = 0; reveals smoothly on scroll
    const showNav = p > 0.03;
    nodes.cornerNav.classList.toggle("is-visible", showNav);
    nodes.cornerNav.toggleAttribute("inert", !showNav);
    nodes.cornerNav.setAttribute("aria-hidden", showNav ? "false" : "true");

    // Sandwiched cover title (between s1-scene and s1-mid)
    const [cf0, cf1] = SHOWCASE_WINDOWS.coverFade;
    const coverFade = smoothstep(cf0, cf1, p);
    if (coverFade >= 0.99) {
      nodes.coverTitle.style.opacity = "0";
      nodes.coverTitle.style.visibility = "hidden";
    } else {
      nodes.coverTitle.style.visibility = "visible";
      nodes.coverTitle.style.opacity = (1 - coverFade).toFixed(3);
      nodes.coverTitle.style.transform = `translate3d(${(-px * 0.7).toFixed(2)}px, ${(-coverFade * 42 - py * 0.5).toFixed(2)}px, 0)`;
    }

    const [s1, s2, s3, s4, s5] = nodes.scenes;
    const [w1s, w1e] = SHOWCASE_WINDOWS.wipe1;
    const [d2s, d2e] = SHOWCASE_WINDOWS.doors2;
    const [b3s, b3e] = SHOWCASE_WINDOWS.baffle3;
    const [t4s, t4e] = SHOWCASE_WINDOWS.tilt4;

    hideWipe(nodes.wipeColumn);
    hideWipe(nodes.doorsLeft);
    hideWipe(nodes.doorsRight);
    hideWipe(nodes.overheadBaffle);

    if (p < w1s) {
      // Scene 1 solo
      showScene(s1, clamp01(p / w1s), px, py, { zIndex: 1 });
      hideScene(s2);
      hideScene(s3);
      hideScene(s4);
      hideScene(s5);
    } else if (p <= w1e) {
      // Transition 1: Fluted column lateral wipe right-to-left (zero ghosting)
      const t = clamp01((p - w1s) / (w1e - w1s));
      const txPct = WIPE_COLUMN_SPINE.startTxPct + t * (WIPE_COLUMN_SPINE.endTxPct - WIPE_COLUMN_SPINE.startTxPct);
      const spineCenterPct = clamp01((WIPE_COLUMN_SPINE.centerPct + txPct) / 100) * 100;

      showScene(s1, 1, px, py, { zIndex: 1 });
      showScene(s2, 0, px, py, {
        zIndex: 2,
        clipPath: `inset(0 0 0 ${spineCenterPct.toFixed(3)}%)`,
      });
      hideScene(s3);
      hideScene(s4);
      hideScene(s5);

      nodes.wipeColumn.style.visibility = "visible";
      nodes.wipeColumn.style.transform = `translate3d(${txPct.toFixed(3)}%, 0, 0)`;
    } else if (p < d2s) {
      // Scene 2 solo
      hideScene(s1);
      showScene(s2, clamp01((p - w1e) / (d2s - w1e)), px, py, { zIndex: 1 });
      hideScene(s3);
      hideScene(s4);
      hideScene(s5);
    } else if (p <= d2e) {
      // Transition 2: Symmetrical parting studio doors
      const t = clamp01((p - d2s) / (d2e - d2s));
      const closing = t <= 0.5;
      const u = closing ? smoothstep(0, 0.5, t) : smoothstep(0.5, 1, t);
      const doorOffset = closing ? 55 * (1 - u) : 55 * u;

      hideScene(s1);
      if (closing) {
        showScene(s2, 1, px, py, { zIndex: 1 });
        hideScene(s3);
      } else {
        hideScene(s2);
        showScene(s3, 0, px, py, { zIndex: 1 });
      }
      hideScene(s4);
      hideScene(s5);

      nodes.doorsLeft.style.visibility = "visible";
      nodes.doorsLeft.style.transform = `translate3d(${(-doorOffset).toFixed(3)}%, 0, 0)`;
      nodes.doorsRight.style.visibility = "visible";
      nodes.doorsRight.style.transform = `translate3d(${doorOffset.toFixed(3)}%, 0, 0)`;
    } else if (p < b3s) {
      // Scene 3 solo (overhead baffle rests cleanly along top edge ready to lift)
      hideScene(s1);
      hideScene(s2);
      showScene(s3, clamp01((p - d2e) / (b3s - d2e)), px, py, { zIndex: 1 });
      hideScene(s4);
      hideScene(s5);

      nodes.overheadBaffle.style.visibility = "visible";
      nodes.overheadBaffle.style.transform = `translate3d(0, -7%, 0)`;
    } else if (p <= b3e) {
      // Transition 3: Overhead acoustic cloud baffle lifts smoothly off top edge
      const t = smoothstep(b3s, b3e, p);
      hideScene(s1);
      hideScene(s2);
      showScene(s3, 1, px, py, { zIndex: 1 });
      showScene(s4, 0, px, py, {
        zIndex: 2,
        clipPath: `inset(${((1 - t) * 100).toFixed(3)}% 0 0 0)`,
        nearBlurPx: reducedMotion ? 0 : (1 - t) * 5,
      });
      hideScene(s5);

      nodes.overheadBaffle.style.visibility = "visible";
      nodes.overheadBaffle.style.transform = `translate3d(0, ${(-7 - t * 28).toFixed(3)}%, 0)`;
    } else if (p < t4s) {
      // Scene 4 solo
      const localT = clamp01((p - b3e) / (t4s - b3e));
      hideScene(s1);
      hideScene(s2);
      hideScene(s3);
      showScene(s4, localT, px, py, { zIndex: 1 });
      hideScene(s5);
    } else if (p <= t4e) {
      // Transition 4: Continuous upward camera tilt from dark gallery to sunlit terrace
      const t = smoothstep(t4s, t4e, p);
      hideScene(s1);
      hideScene(s2);
      hideScene(s3);
      showScene(s4, 1, px, py, { zIndex: 1, rootY: t * 100 });
      showScene(s5, 0, px, py, { zIndex: 2, rootY: (t - 1) * 100 });
    } else {
      // Scene 5 finale
      const localT = clamp01((p - t4e) / (1 - t4e));
      hideScene(s1);
      hideScene(s2);
      hideScene(s3);
      hideScene(s4);
      showScene(s5, localT, px, py, { zIndex: 1 });
    }

    // Story copy beats aligned to rest windows
    const [b1, b2, b3, b4, b5] = nodes.beats;
    updateBeat(b1, SHOWCASE_WINDOWS.beat1[0], SHOWCASE_WINDOWS.beat1[1], p);
    updateBeat(b2, SHOWCASE_WINDOWS.beat2[0], SHOWCASE_WINDOWS.beat2[1], p);
    updateBeat(b3, SHOWCASE_WINDOWS.beat3[0], SHOWCASE_WINDOWS.beat3[1], p);
    updateBeat(b4, SHOWCASE_WINDOWS.beat4[0], SHOWCASE_WINDOWS.beat4[1], p);
    updateBeat(b5, SHOWCASE_WINDOWS.beat5[0], SHOWCASE_WINDOWS.beat5[1], p, true);
  };
}
