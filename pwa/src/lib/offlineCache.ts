import type { CacheCheckResult, OfflineModelId } from "../workers/separator.worker.ts";
import {
  getModelEntry,
  getSameOriginFastMrxRoute,
  getSameOriginModelRoute,
  getSameOriginVadRoute,
  MODELS_MANIFEST,
} from "./modelsManifest.ts";

export const MODEL_CACHE_NAME = "audio-neural";
export const PWA_CACHE_NAME = "ytclean-pwa-v1";

export const MODEL_FILES: Record<OfflineModelId, string> = {
  spleeter: MODELS_MANIFEST.models.spleeter.file,
  mdx: MODELS_MANIFEST.models.mdx.file,
  kim: MODELS_MANIFEST.models.kim.file,
  mrx: MODELS_MANIFEST.models.mrx.file,
  tiger: MODELS_MANIFEST.models.tiger.file,
  vocft: MODELS_MANIFEST.models.vocft.file,
  insthq5: MODELS_MANIFEST.models.insthq5.file,
  scnet: MODELS_MANIFEST.models.scnet.file,
  roformer: MODELS_MANIFEST.models.roformer.file,
  dual_prior: MODELS_MANIFEST.models.vocft.file,
};

export const OFFLINE_MODEL_URLS: Record<OfflineModelId, string> = {
  spleeter: MODELS_MANIFEST.models.spleeter.upstreamUrl ?? "",
  mdx: MODELS_MANIFEST.models.mdx.upstreamUrl ?? "",
  kim: MODELS_MANIFEST.models.kim.upstreamUrl ?? "",
  mrx: MODELS_MANIFEST.models.mrx.upstreamUrl ?? "",
  tiger: MODELS_MANIFEST.models.tiger.upstreamUrl ?? "",
  vocft: MODELS_MANIFEST.models.vocft.upstreamUrl ?? "",
  insthq5: MODELS_MANIFEST.models.insthq5.upstreamUrl ?? "",
  scnet: MODELS_MANIFEST.models.scnet.upstreamUrl ?? "",
  roformer: MODELS_MANIFEST.models.roformer.upstreamUrl ?? "",
  dual_prior: MODELS_MANIFEST.models.vocft.upstreamUrl ?? "",
};

export function getFastMrxUrl(baseUrl?: string): string {
  const base =
    baseUrl ??
    (typeof window !== "undefined" ? new URL("./", window.location.href).href : "https://localhost/");
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}${getSameOriginFastMrxRoute().slice(1)}`;
}

export function getSameOriginModelUrl(model: OfflineModelId, baseUrl?: string): string {
  const base =
    baseUrl ??
    (typeof window !== "undefined" ? new URL("./", window.location.href).href : "https://localhost/");
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}${getSameOriginModelRoute(model).slice(1)}`;
}

export function getSameOriginVadUrl(baseUrl?: string): string {
  const base =
    baseUrl ??
    (typeof window !== "undefined" ? new URL("./", window.location.href).href : "https://localhost/");
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return `${normalizedBase}${getSameOriginVadRoute().slice(1)}`;
}

export async function detectWebGpuMainThread(): Promise<boolean> {
  try {
    const nav = navigator as Navigator & {
      gpu?: {
        requestAdapter: () => Promise<{
          info?: { isFallbackAdapter?: boolean; architecture?: string };
        } | null>;
      };
    };
    if (!nav?.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) return false;
    if (adapter.info?.isFallbackAdapter || adapter.info?.architecture === "swiftshader") {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

export async function checkOfflineCacheStatus(baseUrl?: string): Promise<CacheCheckResult> {
  const webgpu = await detectWebGpuMainThread();
  if (typeof caches === "undefined") {
    return { spleeter: false, mdx: false, kim: false, mrx: false, tiger: false, webgpu };
  }
  try {
    const store = await caches.open(MODEL_CACHE_NAME);
    const [
      spleeterSame,
      mdxSame,
      kimSame,
      vocftSame,
      insthq5Same,
      scnetSame,
      roformerSame,
      mrxFast,
      mrxSame,
      mrxHosted,
      tigerSame,
      tigerHosted,
    ] = await Promise.all([
      store.match(getSameOriginModelUrl("spleeter", baseUrl)),
      store.match(getSameOriginModelUrl("mdx", baseUrl)),
      store.match(getSameOriginModelUrl("kim", baseUrl)),
      store.match(getSameOriginModelUrl("vocft", baseUrl)),
      store.match(getSameOriginModelUrl("insthq5", baseUrl)),
      store.match(getSameOriginModelUrl("scnet", baseUrl)),
      store.match(getSameOriginModelUrl("roformer", baseUrl)),
      store.match(getFastMrxUrl(baseUrl)),
      store.match(getSameOriginModelUrl("mrx", baseUrl)),
      store.match(OFFLINE_MODEL_URLS.mrx),
      store.match(getSameOriginModelUrl("tiger", baseUrl)),
      store.match(OFFLINE_MODEL_URLS.tiger),
    ]);
    return {
      spleeter: Boolean(spleeterSame),
      mdx: Boolean(mdxSame),
      kim: Boolean(kimSame),
      vocft: Boolean(vocftSame),
      insthq5: Boolean(insthq5Same),
      scnet: Boolean(scnetSame),
      roformer: Boolean(roformerSame),
      dual_prior: Boolean(vocftSame && insthq5Same),
      mrx: Boolean(mrxFast || mrxSame || mrxHosted),
      tiger: Boolean(tigerSame || tigerHosted),
      webgpu,
    };
  } catch {
    return { spleeter: false, mdx: false, kim: false, mrx: false, tiger: false, webgpu };
  }
}

/**
 * Construct a clean, non-redirected HTTP 200 Response from a Blob before calling cache.put().
 * Avoids iOS Safari/PWA WebKit bugs when caching redirected responses alongside getReader().
 */
export async function putCleanResponseInCache(
  store: Cache,
  cacheKey: string,
  blob: Blob,
  contentType: string
): Promise<void> {
  const fresh = new Response(blob, {
    status: 200,
    statusText: "OK",
    headers: {
      "Content-Type": contentType,
      "Content-Length": String(blob.size),
    },
  });
  await store.put(cacheKey, fresh);
}

/**
 * Stream a Response into a Blob with progress reporting and clean fallback when
 * ReadableStream getReader() is unavailable.
 */
export async function downloadResponseToBlob(
  res: Response,
  contentType: string,
  onProgress?: (loaded: number, total: number | null) => void
): Promise<Blob> {
  const total = Number(res.headers.get("content-length")) || null;
  const reader = res.body?.getReader?.();
  if (!reader) {
    const blob = await res.blob();
    const typed = blob.type === contentType ? blob : new Blob([blob], { type: contentType });
    onProgress?.(typed.size, total || typed.size);
    return typed;
  }

  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (value && value.length > 0) {
      chunks.push(value);
      loaded += value.length;
      onProgress?.(loaded, total);
    }
  }
  const parts: BlobPart[] = chunks.map(
    (c) => c.buffer.slice(c.byteOffset, c.byteOffset + c.byteLength) as ArrayBuffer
  );
  return new Blob(parts, { type: contentType });
}

export async function fetchPrecacheManifest(
  baseUrl: string
): Promise<{ cacheName: string; assets: string[] }> {
  try {
    const res = await fetch(`${baseUrl}precache-manifest.json`, {
      mode: "same-origin",
      cache: "no-store",
    });
    if (res.ok) {
      const data = (await res.json()) as {
        cacheName?: string;
        assets?: unknown[];
      };
      const cacheName =
        typeof data?.cacheName === "string" && data.cacheName
          ? data.cacheName
          : PWA_CACHE_NAME;
      const assets = Array.isArray(data?.assets)
        ? data.assets.filter((item): item is string => typeof item === "string")
        : [];
      return { cacheName, assets };
    }
  } catch {
    // Dev mode or preview server without precache-manifest.json
  }
  return { cacheName: PWA_CACHE_NAME, assets: [] };
}

async function cacheRuntimeAsset(
  pwaStore: Cache,
  url: string,
  contentType: string
): Promise<void> {
  const hit = await pwaStore.match(url);
  if (hit) return;
  const res = await fetch(url, { mode: "same-origin" });
  if (!res.ok) {
    throw new Error(`Runtime asset failed (${res.status})`);
  }
  const blob = await res.blob();
  await putCleanResponseInCache(pwaStore, url, blob, contentType);
}

function guessContentType(url: string): string {
  if (/\.mjs$/i.test(url) || /\.js$/i.test(url)) return "text/javascript";
  if (/\.css$/i.test(url)) return "text/css";
  if (/\.svg$/i.test(url)) return "image/svg+xml";
  if (/\.webmanifest$/i.test(url)) return "application/manifest+json";
  if (/\.html?$/i.test(url)) return "text/html; charset=utf-8";
  if (/\.wasm$/i.test(url)) return "application/wasm";
  return "application/octet-stream";
}

async function cacheSplitWebGpuWasm(pwaStore: Cache, baseUrl: string): Promise<void> {
  const virtualWasmUrl = `${baseUrl}ort/ort-wasm-simd-threaded.asyncify.wasm`;
  const hit = await pwaStore.match(virtualWasmUrl);
  if (hit) return;

  const [r0, r1] = await Promise.all([
    fetch(`${virtualWasmUrl}.part0`, { mode: "same-origin" }),
    fetch(`${virtualWasmUrl}.part1`, { mode: "same-origin" }),
  ]);
  if (!r0.ok || !r1.ok) {
    throw new Error("Failed to download WebGPU runtime chunks.");
  }
  const [b0, b1] = await Promise.all([r0.blob(), r1.blob()]);
  const combined = new Blob([b0, b1], { type: "application/wasm" });
  await putCleanResponseInCache(pwaStore, virtualWasmUrl, combined, "application/wasm");
}

/**
 * Download and store the neural separation model (via same-origin /models/ proxy),
 * the versioned precache bundle (HTML, worker & ORT JS chunks), and ONNX WASM binaries
 * so fresh installs work 100% in Airplane Mode on the very first run.
 */
export async function prefetchOfflineBundle(
  model: OfflineModelId,
  onProgress?: (pct: number) => void
): Promise<CacheCheckResult> {
  if (typeof caches === "undefined") {
    throw new Error("Offline storage is unavailable in Private Browsing.");
  }

  try {
    await navigator.storage?.persist?.().catch(() => false);
  } catch {
    // Best effort only
  }

  onProgress?.(2);
  const baseUrl = new URL("./", window.location.href).href;
  const sameOriginUrl = getSameOriginModelUrl(model, baseUrl);
  const fastMrxUrl = model === "mrx" ? getFastMrxUrl(baseUrl) : null;
  const modelStore = await caches.open(MODEL_CACHE_NAME);
  const existingModel =
    (fastMrxUrl ? await modelStore.match(fastMrxUrl) : undefined) ||
    (await modelStore.match(sameOriginUrl));

  if (!existingModel) {
    let targetKey = sameOriginUrl;
    let res: Response | null = null;
    if (fastMrxUrl) {
      const fastRes = await fetch(fastMrxUrl, { mode: "same-origin", cache: "no-store" }).catch(
        () => null
      );
      const fastCt = fastRes?.headers.get("content-type") || "";
      if (fastRes && fastRes.ok && !fastCt.includes("text/html")) {
        res = fastRes;
        targetKey = fastMrxUrl;
      }
    }
    if (!res) {
      res = await fetch(sameOriginUrl, { mode: "same-origin", cache: "no-store" });
      const ct = res.headers.get("content-type") || "";
      // Fallback for local vite preview when Cloudflare Worker proxy isn't active
      if ((!res.ok || ct.includes("text/html")) && OFFLINE_MODEL_URLS[model]) {
        res = await fetch(OFFLINE_MODEL_URLS[model], {
          mode: "cors",
          credentials: "omit",
          cache: "no-store",
        });
      }
    }
    if (!res.ok) {
      throw new Error(`Model download failed (${res.status})`);
    }
    const blob = await downloadResponseToBlob(res, "application/octet-stream", (loaded, total) => {
      if (total && total > 0) {
        const pct = Math.min(72, Math.max(4, Math.round((loaded / total) * 72)));
        onProgress?.(pct);
      }
    });
    await putCleanResponseInCache(modelStore, targetKey, blob, "application/octet-stream");
  }
  onProgress?.(74);

  // Also cache bundled Silero VAD v5 (~2.2 MB) so Airplane Mode speech-only runs stay dead-clean.
  const vadUrl = getSameOriginVadUrl(baseUrl);
  try {
    const vadCached = await modelStore.match(vadUrl);
    if (!vadCached) {
      const vadRes = await fetch(vadUrl, { mode: "same-origin", cache: "no-store" });
      const vadCt = vadRes.headers.get("content-type") || "";
      if (vadRes.ok && !vadCt.includes("text/html")) {
        const vadBlob = await downloadResponseToBlob(vadRes, "application/octet-stream");
        await putCleanResponseInCache(modelStore, vadUrl, vadBlob, "application/octet-stream");
      }
    }
  } catch {
    // Best effort: separation still works if VAD asset is unavailable
  }

  const manifest = await fetchPrecacheManifest(baseUrl);
  const pwaStore = await caches.open(manifest.cacheName);

  const bundleUrls = manifest.assets
    .map((rel) => new URL(rel, baseUrl).href)
    .filter((href, idx, arr) => arr.indexOf(href) === idx);

  if (bundleUrls.length > 0) {
    await Promise.all(
      bundleUrls.map((assetUrl) =>
        cacheRuntimeAsset(pwaStore, assetUrl, guessContentType(assetUrl))
      )
    );
  }
  onProgress?.(82);

  await Promise.all([
    cacheRuntimeAsset(pwaStore, `${baseUrl}ort/ort-wasm-simd-threaded.mjs`, "text/javascript"),
    cacheRuntimeAsset(pwaStore, `${baseUrl}ort/ort-wasm-simd-threaded.wasm`, "application/wasm"),
  ]);
  onProgress?.(92);

  const webgpu = await detectWebGpuMainThread();
  if (webgpu && getModelEntry(model).supportsWebGpu) {
    await Promise.all([
      cacheRuntimeAsset(
        pwaStore,
        `${baseUrl}ort/ort-wasm-simd-threaded.asyncify.mjs`,
        "text/javascript"
      ),
      cacheSplitWebGpuWasm(pwaStore, baseUrl),
    ]);
  }
  onProgress?.(100);

  return checkOfflineCacheStatus(baseUrl);
}
