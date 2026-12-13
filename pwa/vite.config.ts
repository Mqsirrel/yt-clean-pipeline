import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const pkgJson = JSON.parse(readFileSync(resolve(__dirname, "package.json"), "utf8")) as {
  version?: string;
};
const appVersion = pkgJson.version || "2.0.0";

/**
 * Strip duplicate ORT .wasm files from dist/assets/ (already served via public/ort/
 * and chunked below Cloudflare Workers' 25 MiB file limit) and stub unused WebGL + RoFormer engines.
 */
function cloudflareOrtPlugin(): Plugin {
  const virtualWebglId = "\0virtual-ort-webgl-stub";
  const virtualRoformerId = "\0virtual-roformer-stub";
  return {
    name: "cloudflare-ort-plugin",
    enforce: "pre",
    resolveId(id, importer) {
      if (id === "onnxruntime-web/webgl" || /ort\.webgl/i.test(id)) {
        return virtualWebglId;
      }
      if (id === "@audio/neural-separate/roformer.js") {
        return resolve(__dirname, "node_modules/@audio/neural-separate/roformer.js");
      }
      if (
        (id === "./roformer.js" || /[/\\]roformer\.js$/i.test(id)) &&
        importer?.includes("neural-separate")
      ) {
        return virtualRoformerId;
      }
      return null;
    },
    load(id) {
      if (id === virtualWebglId) {
        return "export default {};";
      }
      if (id === virtualRoformerId) {
        return "export async function gpu() { return null; } export async function engine() { return null; }";
      }
      return null;
    },
    generateBundle(_opts, bundle) {
      for (const key of Object.keys(bundle)) {
        if (/ort-wasm-simd-threaded.*\.wasm$/i.test(key)) {
          delete bundle[key];
        }
      }
    },
  };
}

/**
 * Emits dist/precache-manifest.json and injects a content-hashed CACHE_NAME + full
 * asset list (including worker & ORT JS chunks) into dist/sw.js on every build.
 */
function precacheManifestPlugin(): Plugin {
  let outDir = resolve("dist");
  return {
    name: "precache-manifest-plugin",
    configResolved(cfg) {
      outDir = resolve(cfg.root, cfg.build.outDir);
    },
    closeBundle() {
      const assetsDir = join(outDir, "assets");
      const emittedAssets = existsSync(assetsDir)
        ? readdirSync(assetsDir)
            .filter(
              (f) =>
                /\.(js|css)$/i.test(f) &&
                !/^desktop-roformer-/i.test(f) &&
                !/^showcase-/i.test(f)
            )
            .sort()
            .map((f) => `./assets/${f}`)
        : [];

      const studioDir = join(outDir, "images", "studio");
      const studioAssets = existsSync(studioDir)
        ? readdirSync(studioDir)
            .filter((f) => /\.webp$/i.test(f))
            .sort()
            .map((f) => `./images/studio/${f}`)
        : [];

      const assets = [
        "./",
        "./index.html",
        "./manifest.webmanifest",
        "./icon.svg",
        "./icons/apple-touch-icon.png",
        "./icons/icon-192.png",
        ...studioAssets,
        ...emittedAssets,
      ];

      const hasher = createHash("sha256");
      for (const rel of assets) {
        if (rel === "./") continue;
        const abs = join(outDir, rel.slice(2));
        if (existsSync(abs)) {
          hasher.update(rel);
          hasher.update(readFileSync(abs));
        }
      }
      const cacheName = `ytclean-pwa-${hasher.digest("hex").slice(0, 8)}`;

      writeFileSync(
        join(outDir, "precache-manifest.json"),
        JSON.stringify({ cacheName, assets }, null, 2)
      );

      const swPath = join(outDir, "sw.js");
      if (existsSync(swPath)) {
        let sw = readFileSync(swPath, "utf8");
        sw = sw.replace('"__PRECACHE_VERSION__"', JSON.stringify(cacheName));
        sw = sw.replace("/*__PRECACHE_ASSETS__*/ []", JSON.stringify(assets));
        writeFileSync(swPath, sw);
      }
    },
  };
}

/**
 * Load standalone Worker HTML templates (e.g. src/lib/analytics/dashboard.html) as string exports
 * during Vite/Vitest runs, matching Wrangler's Text module rule.
 */
function rawAnalyticsHtmlPlugin(): Plugin {
  return {
    name: "raw-analytics-html-plugin",
    enforce: "pre",
    load(id) {
      const cleanId = id.split("?")[0];
      if (/[/\\]src[/\\]lib[/\\]analytics[/\\][^/\\]+\.html$/i.test(cleanId)) {
        const html = readFileSync(cleanId, "utf8");
        return `export default ${JSON.stringify(html)};`;
      }
      return null;
    },
  };
}

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "./",
  plugins: [react(), tailwindcss(), cloudflareOrtPlugin(), rawAnalyticsHtmlPlugin(), precacheManifestPlugin()],
  worker: {
    format: "es",
    plugins: () => [cloudflareOrtPlugin()],
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("roformerLocalEngine") || id.includes("neural-separate/roformer")) {
            return "desktop-roformer";
          }
          return undefined;
        },
      },
    },
  },
  build: {
    rollupOptions: {
      input: {
        main: resolve(__dirname, "index.html"),
        showcase: resolve(__dirname, "showcase.html"),
      },
      output: {
        manualChunks(id) {
          if (id.includes("roformerLocalEngine") || id.includes("neural-separate/roformer")) {
            return "desktop-roformer";
          }
          if (id.includes("node_modules/mediabunny")) {
            return "vendor-mediabunny";
          }
          if (id.includes("node_modules/react") || id.includes("node_modules/scheduler")) {
            return "vendor-react";
          }
          if (id.includes("node_modules/lucide-react")) {
            return "vendor-icons";
          }
          return undefined;
        },
      },
    },
  },
  define: {
    __APP_VERSION__: JSON.stringify(appVersion),
    __APP_BUILD_ID__: JSON.stringify(
      process.env.CF_PAGES_COMMIT_SHA?.slice(0, 7) ||
        process.env.GITHUB_SHA?.slice(0, 7) ||
        new Date().toISOString().slice(0, 16).replace(/[:T]/g, "")
    ),
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web", "@audio/neural-separate", "@audio/neural-runtime"],
  },
});
