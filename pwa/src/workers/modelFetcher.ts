import { models } from "@audio/neural-separate";
import {
  getModelEntry,
  getSameOriginFastMrxRoute,
  getSameOriginModelRoute,
  getSameOriginVadRoute,
  type ModelVariant,
  type OfflineModelId,
} from "../lib/modelsManifest.ts";
import {
  readCachedVerifiedBytes,
  readResponseToBytes,
  storeVerifiedBytes,
} from "./modelCache.ts";

export interface CacheCheckResult {
  spleeter?: boolean;
  mdx?: boolean;
  kim?: boolean;
  vocft?: boolean;
  insthq5?: boolean;
  scnet?: boolean;
  roformer?: boolean;
  dual_prior?: boolean;
  mrx: boolean;
  tiger: boolean;
  webgpu: boolean;
  webgpuF16?: boolean;
}

export function getHostedModelUrl(model: OfflineModelId): string {
  const entry = getModelEntry(model);
  if (entry.upstreamUrl) {
    return entry.upstreamUrl;
  }
  return getSameOriginModelUrl(model, "https://localhost/");
}

export function getSameOriginFastMrxUrl(baseUrl: string): string {
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}${getSameOriginFastMrxRoute().slice(1)}`;
}

export function getSameOriginModelUrl(model: OfflineModelId, baseUrl: string): string {
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}${getSameOriginModelRoute(model).slice(1)}`;
}

export function getSameOriginVadUrl(baseUrl: string): string {
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}${getSameOriginVadRoute().slice(1)}`;
}

export function createModelFetcher(deps: {
  fetchFn: typeof fetch;
  openCache: (name: string) => Promise<Cache | null>;
  getDefaultBaseUrl: () => string;
  computeSha256: (bytes: Uint8Array) => Promise<string>;
  detectWebGpu: () => Promise<{ webgpu: boolean; webgpuF16: boolean }>;
}) {
  const { fetchFn, openCache, getDefaultBaseUrl, computeSha256, detectWebGpu } = deps;

  async function checkCacheStatus(): Promise<CacheCheckResult> {
    const { webgpu, webgpuF16 } = await detectWebGpu();
    const store = await openCache("audio-neural");
    if (!store) {
      return { spleeter: false, mdx: false, kim: false, mrx: false, tiger: false, webgpu, webgpuF16 };
    }
    const baseUrl = getDefaultBaseUrl();
    const matchUrl = (url: string) => store.match(url).then(Boolean);
    const [spleeter, mdx, kim, vocft, insthq5, scnet, roformer, mrxFast, mrxSame, mrxHosted, tigerSame, tigerHosted] =
      await Promise.all([
        matchUrl(getSameOriginModelUrl("spleeter", baseUrl)),
        matchUrl(getSameOriginModelUrl("mdx", baseUrl)),
        matchUrl(getSameOriginModelUrl("kim", baseUrl)),
        matchUrl(getSameOriginModelUrl("vocft", baseUrl)),
        matchUrl(getSameOriginModelUrl("insthq5", baseUrl)),
        matchUrl(getSameOriginModelUrl("scnet", baseUrl)),
        matchUrl(getSameOriginModelUrl("roformer", baseUrl)),
        matchUrl(getSameOriginFastMrxUrl(baseUrl)),
        matchUrl(getSameOriginModelUrl("mrx", baseUrl)),
        matchUrl(getHostedModelUrl("mrx")),
        matchUrl(getSameOriginModelUrl("tiger", baseUrl)),
        matchUrl(getHostedModelUrl("tiger")),
      ]);
    return {
      spleeter,
      mdx,
      kim,
      vocft,
      insthq5,
      scnet,
      roformer,
      dual_prior: vocft && insthq5,
      mrx: mrxFast || mrxSame || mrxHosted,
      tiger: tigerSame || tigerHosted,
      webgpu,
      webgpuF16,
    };
  }

  async function fetchModelBytesSafe(
    model: OfflineModelId,
    baseUrl: string
  ): Promise<{ bytes: Uint8Array; variant: ModelVariant; fallbackReason?: string }> {
    const store = await openCache("audio-neural");
    const entry = getModelEntry(model);

    if (entry.bundled) {
      const variant = entry.variant;
      const modelUrl = getSameOriginModelUrl(model, baseUrl);
      if (store) {
        const cached = await readCachedVerifiedBytes(store, modelUrl, entry.sha256, computeSha256);
        if (cached) {
          return { bytes: cached, variant };
        }
      }
      const res = await fetchFn(modelUrl, { mode: "same-origin" });
      const ct = res.headers.get("content-type") || "";
      if (!res.ok || ct.includes("text/html")) {
        throw new Error(`Failed to download ${model} (${res.status})`);
      }
      const bytes = await readResponseToBytes(res);
      if (entry.sha256) {
        const actual = await computeSha256(bytes);
        if (actual !== entry.sha256) {
          throw new Error(`Model checksum mismatch for ${model}`);
        }
      }
      if (store) {
        await storeVerifiedBytes(store, modelUrl, bytes, entry.sha256);
      }
      return { bytes, variant };
    }

    const expectedSha = models[model as "mrx" | "tiger"].sha256;
    const sameOriginUrl = getSameOriginModelUrl(model, baseUrl);
    const hostedUrl = getHostedModelUrl(model);

    // Prefer native dynamic-INT8 MRX (mrx-dq.int8.onnx) when available
    let dqReason: string | undefined;
    if (model === "mrx" && entry.fastVariant) {
      const fastMeta = entry.fastVariant;
      const fastUrl = getSameOriginFastMrxUrl(baseUrl);
      if (store) {
        const fastCached = await readCachedVerifiedBytes(store, fastUrl, fastMeta.sha256, computeSha256);
        if (fastCached) {
          return { bytes: fastCached, variant: fastMeta.variant };
        }
      }

      const fastRes = await fetchFn(fastUrl, { mode: "same-origin" }).catch(() => null);
      const fastCt = fastRes?.headers.get("content-type") || "";
      if (fastRes && fastRes.ok && !fastCt.includes("text/html")) {
        const fastBytes = await readResponseToBytes(fastRes);
        const fastActualSha = await computeSha256(fastBytes);
        if (fastActualSha === fastMeta.sha256) {
          if (store) {
            await storeVerifiedBytes(store, fastUrl, fastBytes, fastMeta.sha256);
          }
          return { bytes: fastBytes, variant: fastMeta.variant };
        }
        dqReason = "mrx_dq_sha_mismatch";
      } else if (fastRes) {
        dqReason = fastCt.includes("text/html")
          ? "mrx_dq_html"
          : `mrx_dq_http_${fastRes.status}`;
      } else {
        dqReason = "mrx_dq_fetch_error";
      }
    }

    const fallbackVariant: ModelVariant = entry.variant;

    if (store) {
      const cachedSame = await readCachedVerifiedBytes(store, sameOriginUrl, expectedSha, computeSha256);
      if (cachedSame) {
        return { bytes: cachedSame, variant: fallbackVariant, fallbackReason: dqReason };
      }
      const cachedHosted = await readCachedVerifiedBytes(store, hostedUrl, expectedSha, computeSha256);
      if (cachedHosted) {
        return { bytes: cachedHosted, variant: fallbackVariant, fallbackReason: dqReason };
      }
    }

    let res = await fetchFn(sameOriginUrl, { mode: "same-origin" }).catch(() => null);
    const ct = res?.headers.get("content-type") || "";
    if (!res || !res.ok || ct.includes("text/html")) {
      res = await fetchFn(hostedUrl, { mode: "cors", credentials: "omit" });
    }
    if (!res.ok) {
      throw new Error(`Failed to download ${model} (${res.status})`);
    }

    const bytes = await readResponseToBytes(res);
    if (expectedSha) {
      const actual = await computeSha256(bytes);
      if (actual !== expectedSha) {
        throw new Error(`Model checksum mismatch for ${model}`);
      }
    }

    if (store) {
      await storeVerifiedBytes(store, sameOriginUrl, bytes, expectedSha);
    }

    return { bytes, variant: fallbackVariant, fallbackReason: dqReason };
  }

  return { checkCacheStatus, fetchModelBytesSafe };
}
