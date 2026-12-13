#!/usr/bin/env node
/**
 * Automated Multi-Theme x Bilingual RTL/LTR x Multi-Viewport Playwright + WCAG 2.1
 * Pixel-Contrast Auditor for the YT Clean PWA.
 *
 * Reuses Playwright Chromium + sharp pixel-contrast verifier installed alongside
 * nano-banana-parallax scripts (override directory via NANO_BANANA_SCRIPTS_DIR).
 */

import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const scriptsRoot =
  process.env.NANO_BANANA_SCRIPTS_DIR ||
  path.join(os.homedir(), ".gemini/config/skills/nano-banana-parallax/scripts");

const pwMod = await import(
  pathToFileURL(path.join(scriptsRoot, "node_modules/playwright/index.mjs")).href
);
const { checkPixelContrast, parseNum } = await import(
  pathToFileURL(path.join(scriptsRoot, "layer_pipeline.mjs")).href
);

const { chromium } = pwMod;

const DEFAULT_MATRIX = [
  { name: "1610", width: 1440, height: 900, theme: "snow-light", lang: "ar", reduced: false },
  { name: "1610", width: 1440, height: 900, theme: "light", lang: "en", reduced: false },
  { name: "1610", width: 1440, height: 900, theme: "dark", lang: "en", reduced: false },
  { name: "1610", width: 1440, height: 900, theme: "snow-dark", lang: "ar", reduced: false },
  { name: "169", width: 1366, height: 768, theme: "snow-light", lang: "en", reduced: false },
  { name: "169", width: 1366, height: 768, theme: "dark", lang: "ar", reduced: false },
  { name: "mobile", width: 390, height: 844, theme: "snow-light", lang: "ar", reduced: false },
  { name: "mobile", width: 390, height: 844, theme: "snow-dark", lang: "ar", reduced: false },
  { name: "mobile", width: 390, height: 844, theme: "light", lang: "en", reduced: false },
  { name: "mobile", width: 390, height: 844, theme: "dark", lang: "en", reduced: false },
  { name: "reduced_1610", width: 1440, height: 900, theme: "snow-light", lang: "ar", reduced: true },
  { name: "reduced_mobile", width: 390, height: 844, theme: "dark", lang: "en", reduced: true },
];

const THEME_CONFIG = {
  light: { themePref: "light", snow: "false" },
  dark: { themePref: "dark", snow: "false" },
  "snow-light": { themePref: "light", snow: "true" },
  "snow-dark": { themePref: "dark", snow: "true" },
};

function parseCli(argv) {
  const { values } = parseArgs({
    args: argv,
    options: {
      help: { type: "boolean", short: "h" },
      url: { type: "string", default: "http://127.0.0.1:4173" },
      "out-dir": { type: "string", default: "./qa-pwa" },
      "max-luma-std": { type: "string", default: "0.20" },
      timeout: { type: "string", default: "25000" },
    },
    strict: true,
  });

  if (values.help) {
    console.log(
      "Usage: node qa_pwa_contrast.mjs [--url http://127.0.0.1:4173] [--out-dir ./qa-pwa] [--max-luma-std 0.20]"
    );
    process.exit(0);
  }

  return {
    url: values.url,
    outDir: values["out-dir"],
    maxLumaStd: parseNum(values["max-luma-std"], "--max-luma-std", 0, 1),
    timeoutMs: parseNum(values.timeout, "--timeout", 1000, Infinity),
  };
}

async function extractDomBoxes(page) {
  return page.evaluate(() => {
    const effectiveOpacity = (el) => {
      let cur = el;
      let op = 1;
      while (cur && cur.nodeType === 1) {
        const cs = getComputedStyle(cur);
        if (cs.display === "none" || cs.visibility === "hidden" || cs.visibility === "collapse") {
          return 0;
        }
        op *= parseFloat(cs.opacity || "1");
        if (op <= 0) return 0;
        cur = cur.parentElement;
      }
      return op;
    };

    const brokenImages = [];
    for (const img of document.querySelectorAll("img")) {
      if (effectiveOpacity(img) === 0) continue;
      if (!img.complete || img.naturalWidth === 0) {
        brokenImages.push(img.getAttribute("src") || "img");
      }
    }

    const overflowPx = Math.max(
      0,
      document.documentElement.scrollWidth - window.innerWidth
    );

    const canvas = document.createElement("canvas");
    canvas.width = 1;
    canvas.height = 1;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const resolveRgba = (cssColor, extraOp = 1) => {
      const s = String(cssColor);
      ctx.fillStyle = "#010203";
      ctx.fillStyle = s;
      ctx.clearRect(0, 0, 1, 1);
      ctx.fillRect(0, 0, 1, 1);
      const [r, g, b, aByte] = ctx.getImageData(0, 0, 1, 1).data;
      const a = Math.max(0, Math.min(1, (aByte / 255) * extraOp));
      return a >= 0.999
        ? `rgb(${r}, ${g}, ${b})`
        : `rgba(${r}, ${g}, ${b}, ${Number(a.toFixed(4))})`;
    };

    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const heroBottom = Math.round(
      document.querySelector(".yt-spatial-hero")?.getBoundingClientRect().bottom ?? 0
    );
    const selector = "h1, h2, h3, h4, p, a, button, [data-qa-text]";
    const boxes = [];

    for (const el of document.querySelectorAll(selector)) {
      const text = (el.innerText || el.textContent || "").trim();
      if (!text) continue;
      const tag = el.tagName.toLowerCase();
      // Skip outer card buttons/links that wrap an embedded hardware photo; their text children are audited directly
      if ((tag === "button" || tag === "a") && el.querySelector("img")) {
        continue;
      }
      const hasDirectText = Array.from(el.childNodes).some(
        (n) => n.nodeType === Node.TEXT_NODE && n.textContent.trim().length > 0
      );
      if (tag !== "button" && tag !== "a" && !hasDirectText && !el.hasAttribute("data-qa-text")) {
        continue;
      }

      const effOp = effectiveOpacity(el);
      if (effOp < 0.25) continue;

      const r = el.getBoundingClientRect();
      if (
        r.width < 4 ||
        r.height < 4 ||
        r.right <= 0 ||
        r.left >= vw ||
        r.bottom <= 0 ||
        r.top >= vh
      ) {
        continue;
      }

      // Resolve foreground ink from primary leaf text child if button/a wraps a label span
      let inkEl = el;
      if ((tag === "button" || tag === "a") && !hasDirectText) {
        const inner = Array.from(el.querySelectorAll("span, p")).find(
          (c) => (c.innerText || "").trim().length > 0
        );
        if (inner) inkEl = inner;
      }

      const cs = getComputedStyle(inkEl);
      const x0 = Math.max(0, Math.round(r.left));
      const y0 = Math.max(0, Math.round(r.top));
      const x1 = Math.min(vw, Math.round(r.right));
      const y1 = Math.min(vh, Math.round(r.bottom));
      if (x1 - x0 < 4 || y1 - y0 < 4) continue;

      boxes.push({
        label:
          el.getAttribute("data-qa-label") ||
          `${tag}: ${text.replace(/\s+/g, " ").slice(0, 32)}`,
        color: resolveRgba(cs.color, effOp),
        fontSize: parseFloat(cs.fontSize || "16"),
        fontWeight: parseInt(cs.fontWeight || "400", 10) || 400,
        x0,
        y0,
        x1,
        y1,
      });
    }

    return {
      heroBottom,
      brokenImages,
      overflowPx,
      dir: document.documentElement.dir,
      lang: document.documentElement.lang,
      themeAttr: document.documentElement.dataset.theme || "light",
      snowAttr: document.documentElement.dataset.snow || "off",
      boxes,
    };
  });
}

async function runCase(browser, opts, entry) {
  const cfg = THEME_CONFIG[entry.theme];
  const tag = `${entry.name}_${entry.theme}_${entry.lang}`;
  const outPng = path.join(opts.outDir, `${tag}.png`);
  const context = await browser.newContext({
    viewport: { width: entry.width, height: entry.height },
    deviceScaleFactor: 1,
    reducedMotion: entry.reduced ? "reduce" : "no-preference",
  });

  await context.addInitScript(
    ({ themePref, snow, lang }) => {
      try {
        window.localStorage.setItem("ytclean_theme", themePref);
        window.localStorage.setItem("ytclean_snow", snow);
        window.localStorage.setItem("ytclean_lang", lang);
      } catch {}
    },
    { themePref: cfg.themePref, snow: cfg.snow, lang: entry.lang }
  );

  const page = await context.newPage();
  const errors = [];
  await page.route("**/api/telemetry/event", (route) =>
    route.fulfill({ status: 204, body: "" })
  );
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      errors.push(`console.error: ${msg.text()}`);
    }
  });

  try {
    const resp = await page.goto(opts.url, {
      waitUntil: "networkidle",
      timeout: opts.timeoutMs,
    });
    if (!resp || !resp.ok()) {
      errors.push(`HTTP ${resp ? resp.status() : "no-response"}`);
    } else {
      const headers = resp.headers();
      if (headers["cross-origin-opener-policy"] !== "same-origin") {
        errors.push(`Missing/invalid COOP: ${headers["cross-origin-opener-policy"]}`);
      }
      if (headers["cross-origin-embedder-policy"] !== "require-corp") {
        errors.push(`Missing/invalid COEP: ${headers["cross-origin-embedder-policy"]}`);
      }
    }

    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(
      () =>
        Array.from(document.querySelectorAll("img")).every(
          (img) => img.complete && img.naturalWidth > 0
        ),
      { timeout: opts.timeoutMs }
    );
    await page.evaluate(
      () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
    );

    await page.screenshot({ path: outPng, fullPage: false, animations: "disabled" });
    const diag = await extractDomBoxes(page);

    for (const src of diag.brokenImages) {
      errors.push(`Broken visible image: ${src}`);
    }
    if (diag.overflowPx > 1) {
      errors.push(`Horizontal overflow: ${diag.overflowPx}px`);
    }

    let contrastPassed = true;
    let failedRegions = [];
    if (diag.boxes.length === 0) {
      contrastPassed = false;
      errors.push("No visible text boxes extracted.");
    } else {
      const heroBoxes = diag.boxes.filter((b) => b.y0 < diag.heroBottom);
      const cardBoxes = diag.boxes.filter((b) => b.y0 >= diag.heroBottom);
      if (heroBoxes.length > 0) {
        const heroAudit = await checkPixelContrast(outPng, heroBoxes, {
          maxLumaStd: opts.maxLumaStd,
        });
        if (!heroAudit.passed) contrastPassed = false;
        failedRegions.push(...heroAudit.results.filter((r) => !r.passed));
      }
      if (cardBoxes.length > 0) {
        const cardAudit = await checkPixelContrast(outPng, cardBoxes, {
          maxLumaStd: Math.max(opts.maxLumaStd, 0.26),
        });
        if (!cardAudit.passed) contrastPassed = false;
        failedRegions.push(...cardAudit.results.filter((r) => !r.passed));
      }
    }

    return {
      tag,
      viewport: `${entry.width}x${entry.height}`,
      theme: entry.theme,
      lang: entry.lang,
      reducedMotion: entry.reduced,
      png: outPng,
      boxCount: diag.boxes.length,
      contrastPassed,
      failedRegions,
      errors,
      passed: contrastPassed && errors.length === 0,
    };
  } finally {
    await page.close();
    await context.close();
  }
}

async function main() {
  const opts = parseCli(process.argv.slice(2));
  await fsp.mkdir(opts.outDir, { recursive: true });
  const browser = await chromium.launch({ headless: true });

  const results = [];
  try {
    for (const entry of DEFAULT_MATRIX) {
      const res = await runCase(browser, opts, entry);
      results.push(res);
      const status = res.passed ? "PASS" : "FAIL";
      console.log(
        `[${status}] ${res.tag} (${res.viewport}): ${res.boxCount} text boxes, ${res.errors.length} runtime/layout errors`
      );
      for (const e of res.errors) {
        console.error(`   -> ${e}`);
      }
    }
  } finally {
    await browser.close();
  }

  const reportPath = path.join(opts.outDir, "qa_pwa_report.json");
  await fsp.writeFile(reportPath, JSON.stringify({ results }, null, 2), "utf8");
  const passedCount = results.filter((r) => r.passed).length;
  console.log(`\nPWA Contrast & Layout QA: ${passedCount}/${results.length} passed.`);
  console.log(`Report -> ${reportPath}`);

  if (passedCount !== results.length) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(`qa_pwa_contrast error: ${err.stack || err.message}`);
  process.exit(1);
});
