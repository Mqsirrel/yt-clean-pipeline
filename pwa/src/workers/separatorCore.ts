import separate, {
  models,
  REVISIONS,
  type Session as SeparateSession,
} from "@audio/neural-separate";
import { crossfadeWindowInto, mixAndNormalizeStems } from "../lib/audioMath.ts";
import kimFastMeta from "./kimFastMeta.json";
import mdxFastMeta from "./mdxFastMeta.json";
import mrxDqMeta from "./mrxDqMeta.json";
import { separateMdxChunk } from "./mdxFastEngine.ts";
import { separateMrxChunkFused } from "./mrxFastEngine.ts";
import { createOrtSession, type OrtSession } from "./ortSession.ts";
import { separateSpleeterChunk } from "./spleeterFastEngine.ts";
import spleeterFastMeta from "./spleeterFastMeta.json";

export type OfflineModelId = "spleeter" | "mdx" | "kim" | "mrx" | "tiger";
export type ModelVariant =
  | "spleeter-wiener"
  | "mdx-9703"
  | "kim-vocal2"
  | "mrx-dq"
  | "mrx-legacy"
  | "tiger";

export interface CacheCheckResult {
  spleeter?: boolean;
  mdx?: boolean;
  kim?: boolean;
  mrx: boolean;
  tiger: boolean;
  webgpu: boolean;
  webgpuF16?: boolean;
}

export interface StageEventInfo {
  stage: "model_load_start" | "model_load_done" | "fallback";
  backend: "webgpu" | "wasm";
  threads: number;
  loadMs?: number;
  modelVariant?: ModelVariant;
  fallbackFrom?: string;
  fallbackTo?: string;
  reason?: string;
}

export type WorkerRequest =
  | { type: "check_cache" }
  | { type: "prefetch"; model: OfflineModelId }
  | { type: "release_session" }
  | {
      type: "separate_chunk";
      id: string;
      channelData: Float32Array[];
      sampleRate: number;
      model: OfflineModelId;
      preset: "speech_sfx" | "speech_only";
      sfxGain: number;
      loudnorm: boolean;
      postCleanup?: boolean;
      denoiseTta?: boolean;
      cascadeSpleeter?: boolean;
      lowRam?: boolean;
      forceSingleThread?: boolean;
      baseUrl: string;
    }
  | {
      type: "separate";
      id: string;
      channelData: Float32Array[];
      sampleRate: number;
      model: OfflineModelId;
      preset: "speech_sfx" | "speech_only";
      sfxGain: number;
      loudnorm: boolean;
      denoiseTta?: boolean;
      cascadeSpleeter?: boolean;
      lowRam?: boolean;
      forceSingleThread?: boolean;
      baseUrl: string;
    };

export interface SeparatorCoreDeps {
  loadSession?: (
    modelBytes: Uint8Array,
    opts: {
      backend: "wasm" | "webgpu";
      threads?: number;
      wasmPaths?: string | Record<string, string>;
      sessionOptions?: Record<string, unknown>;
      logLevel?: "verbose" | "info" | "warning" | "error" | "fatal";
    }
  ) => Promise<OrtSession>;
  separateFn?: typeof separate;
  fetchFn?: typeof fetch;
  openCache?: (name: string) => Promise<Cache | null>;
  matchAnyCache?: (url: string) => Promise<Response | undefined>;
  hasWebGpu?: () => Promise<boolean>;
  isCrossOriginIsolated?: () => boolean;
  getHardwareConcurrency?: () => number;
  getDefaultBaseUrl?: () => string;
  computeSha256?: (bytes: Uint8Array) => Promise<string>;
  resolveWebGpuWasm?: (
    baseUrl: string
  ) => Promise<{ mjs: string; wasm: string; revoke: () => void }>;
}

const WINDOW_SEC = 4.0;
const OVERLAP_SEC = 0.4;

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export function resolveSafeWasmThreads(
  crossOriginIsolated: boolean,
  hardwareConcurrency: number,
  lowRam = false,
  forceSingleThread = false
): number {
  if (!crossOriginIsolated || forceSingleThread) return 1;
  const cores =
    Number.isFinite(hardwareConcurrency) && hardwareConcurrency > 0
      ? hardwareConcurrency
      : 2;
  if (lowRam) {
    return Math.min(2, Math.max(1, cores));
  }
  return Math.min(4, Math.max(1, Math.floor(cores / 2)));
}

export function defaultIsLowRamDevice(): boolean {
  const nav = globalThis.navigator as
    | (Navigator & { maxTouchPoints?: number })
    | undefined;
  if (!nav?.userAgent) return false;
  if (/iPad|iPhone|iPod|Android/i.test(nav.userAgent)) return true;
  if (/Macintosh/i.test(nav.userAgent) && (nav.maxTouchPoints ?? 0) > 1) return true;
  return false;
}

export function getHostedModelUrl(model: OfflineModelId): string {
  if (model === "spleeter" || model === "mdx" || model === "kim") {
    return getSameOriginModelUrl(model, "https://localhost/");
  }
  const preset = models[model];
  const rev = REVISIONS[model];
  return `https://huggingface.co/${preset.repo}/resolve/${rev}/${preset.file}`;
}

export function getSameOriginFastMrxUrl(baseUrl: string): string {
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}models/mrx/${mrxDqMeta.file}`;
}

export function getSameOriginModelUrl(model: OfflineModelId, baseUrl: string): string {
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  if (model === "spleeter") {
    return `${normalizedBase}models/spleeter/${spleeterFastMeta.file}`;
  }
  if (model === "mdx") {
    return `${normalizedBase}models/mdx/${mdxFastMeta.file}`;
  }
  if (model === "kim") {
    return `${normalizedBase}models/kim/${kimFastMeta.file}`;
  }
  const preset = models[model];
  return `${normalizedBase}models/${model}/${preset.file}`;
}

async function defaultComputeSha256(bytes: Uint8Array): Promise<string> {
  const buffer =
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer instanceof ArrayBuffer
      ? bytes.buffer
      : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const digest = await crypto.subtle.digest("SHA-256", buffer as ArrayBuffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function defaultDetectWebGpuAdapter(): Promise<{
  webgpu: boolean;
  webgpuF16: boolean;
}> {
  try {
    const nav = globalThis.navigator as Navigator & {
      gpu?: {
        requestAdapter: () => Promise<{
          info?: { isFallbackAdapter?: boolean; architecture?: string };
          features?: { has?: (feat: string) => boolean };
        } | null>;
      };
    };
    if (!nav?.gpu) return { webgpu: false, webgpuF16: false };
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) return { webgpu: false, webgpuF16: false };
    if (adapter.info?.isFallbackAdapter || adapter.info?.architecture === "swiftshader") {
      return { webgpu: false, webgpuF16: false };
    }
    return {
      webgpu: true,
      webgpuF16: Boolean(adapter.features?.has?.("shader-f16")),
    };
  } catch {
    return { webgpu: false, webgpuF16: false };
  }
}

async function defaultHasWebGpuAdapter(): Promise<boolean> {
  return (await defaultDetectWebGpuAdapter()).webgpu;
}

export function createSeparatorCore(deps: SeparatorCoreDeps = {}) {
  const loadSession = deps.loadSession ?? createOrtSession;
  const separateFn = deps.separateFn ?? separate;
  const customSeparateFn = Boolean(deps.separateFn);
  const fetchFn = deps.fetchFn ?? ((input, init) => globalThis.fetch(input, init));
  const openCache =
    deps.openCache ??
    (async (name: string) =>
      typeof caches !== "undefined" ? caches.open(name) : null);
  const matchAnyCache =
    deps.matchAnyCache ??
    (async (url: string) =>
      typeof caches !== "undefined" ? caches.match(url) : undefined);
  const hasWebGpu = deps.hasWebGpu ?? defaultHasWebGpuAdapter;
  const detectWebGpu = async (): Promise<{ webgpu: boolean; webgpuF16: boolean }> => {
    if (deps.hasWebGpu) {
      return { webgpu: await deps.hasWebGpu(), webgpuF16: false };
    }
    return defaultDetectWebGpuAdapter();
  };
  const isCrossOriginIsolated =
    deps.isCrossOriginIsolated ?? (() => Boolean(globalThis.crossOriginIsolated));
  const getHardwareConcurrency =
    deps.getHardwareConcurrency ??
    (() => globalThis.navigator?.hardwareConcurrency ?? 2);
  const getDefaultBaseUrl =
    deps.getDefaultBaseUrl ??
    (() =>
      typeof self !== "undefined" && self.location?.href
        ? new URL("../", self.location.href).href
        : "https://localhost/");
  const computeSha256 = deps.computeSha256 ?? defaultComputeSha256;

  const webgpuFailedModels = new Set<OfflineModelId>();

  async function shouldUseWebGpu(
    model: OfflineModelId,
    effectiveLowRam: boolean,
    forceSingleThread: boolean
  ): Promise<boolean> {
    if (webgpuFailedModels.has(model) || forceSingleThread) return false;
    if (model === "spleeter" || model === "mdx" || model === "kim") {
      return hasWebGpu();
    }
    if (model === "tiger") {
      return !effectiveLowRam && (await hasWebGpu());
    }
    return false;
  }

  interface SessionEntry {
    key: string;
    real: OrtSession;
    revokeBlob: (() => void) | null;
  }

  let activeSession: SessionEntry | null = null;
  let cascadeSession: SessionEntry | null = null;

  function freeSessionEntry(entry: SessionEntry | null): void {
    if (!entry) return;
    try {
      entry.real.free();
    } catch {
      // Ignore double-free errors
    }
    try {
      entry.revokeBlob?.();
    } catch {
      // Ignore URL revoke errors
    }
  }

  function releaseActiveSession(): void {
    freeSessionEntry(activeSession);
    activeSession = null;
    freeSessionEntry(cascadeSession);
    cascadeSession = null;
  }

  async function resolveWebGpuWasm(
    baseUrl: string
  ): Promise<{ mjs: string; wasm: string; revoke: () => void }> {
    if (deps.resolveWebGpuWasm) {
      return deps.resolveWebGpuWasm(baseUrl);
    }
    const ortBase = `${baseUrl}ort/`;
    const mjs = `${ortBase}ort-wasm-simd-threaded.asyncify.mjs`;
    const virtualWasmUrl = `${ortBase}ort-wasm-simd-threaded.asyncify.wasm`;

    let blob: Blob | null = null;
    const hit = await matchAnyCache(virtualWasmUrl);
    if (hit) {
      const cachedBlob = await hit.blob();
      blob =
        cachedBlob.type === "application/wasm"
          ? cachedBlob
          : new Blob([cachedBlob], { type: "application/wasm" });
    }

    if (!blob) {
      const [r0, r1] = await Promise.all([
        fetchFn(`${virtualWasmUrl}.part0`),
        fetchFn(`${virtualWasmUrl}.part1`),
      ]);
      if (!r0.ok || !r1.ok) {
        throw new Error("Failed to load WebGPU WASM runtime chunks.");
      }
      const [b0, b1] = await Promise.all([r0.blob(), r1.blob()]);
      blob = new Blob([b0, b1], { type: "application/wasm" });
      const store = await openCache("ytclean-pwa-wasm");
      if (store) {
        await store
          .put(
            virtualWasmUrl,
            new Response(blob, {
              status: 200,
              statusText: "OK",
              headers: {
                "Content-Type": "application/wasm",
                "Content-Length": String(blob.size),
              },
            })
          )
          .catch(() => {});
      }
    }

    const blobUrl = URL.createObjectURL(blob);
    return {
      mjs,
      wasm: blobUrl,
      revoke: () => URL.revokeObjectURL(blobUrl),
    };
  }

  async function checkCacheStatus(): Promise<CacheCheckResult> {
    const { webgpu, webgpuF16 } = await detectWebGpu();
    const store = await openCache("audio-neural");
    if (!store) {
      return { spleeter: false, mdx: false, kim: false, mrx: false, tiger: false, webgpu, webgpuF16 };
    }
    const baseUrl = getDefaultBaseUrl();
    const [spleeterSame, mdxSame, kimSame, mrxFast, mrxSame, mrxHosted, tigerSame, tigerHosted] =
      await Promise.all([
        store.match(getSameOriginModelUrl("spleeter", baseUrl)),
        store.match(getSameOriginModelUrl("mdx", baseUrl)),
        store.match(getSameOriginModelUrl("kim", baseUrl)),
        store.match(getSameOriginFastMrxUrl(baseUrl)),
        store.match(getSameOriginModelUrl("mrx", baseUrl)),
        store.match(getHostedModelUrl("mrx")),
        store.match(getSameOriginModelUrl("tiger", baseUrl)),
        store.match(getHostedModelUrl("tiger")),
      ]);
    return {
      spleeter: Boolean(spleeterSame),
      mdx: Boolean(mdxSame),
      kim: Boolean(kimSame),
      mrx: Boolean(mrxFast || mrxSame || mrxHosted),
      tiger: Boolean(tigerSame || tigerHosted),
      webgpu,
      webgpuF16,
    };
  }

  async function readCachedVerifiedBytes(
    store: Cache,
    key: string,
    expectedSha: string | null | undefined
  ): Promise<Uint8Array | null> {
    const hit = await store.match(key);
    if (!hit) return null;
    const bytes = new Uint8Array(await hit.arrayBuffer());
    const verifiedHeader = hit.headers.get("X-Verified-Sha256");
    if (!expectedSha || verifiedHeader === expectedSha) {
      return bytes;
    }
    if ((await computeSha256(bytes)) === expectedSha) {
      const stampedBlob = new Blob([bytes.buffer as ArrayBuffer], {
        type: "application/octet-stream",
      });
      await store
        .put(
          key,
          new Response(stampedBlob, {
            status: 200,
            statusText: "OK",
            headers: {
              "Content-Type": "application/octet-stream",
              "Content-Length": String(stampedBlob.size),
              "X-Verified-Sha256": expectedSha,
            },
          })
        )
        .catch(() => {});
      return bytes;
    }
    await store.delete(key).catch(() => {});
    return null;
  }

  async function readResponseToBytes(res: Response): Promise<Uint8Array> {
    // Never call res.clone() inside Worker on iOS Safari; read into Uint8Array once.
    const reader = res.body?.getReader?.();
    if (!reader) {
      return new Uint8Array(await res.arrayBuffer());
    }
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.length > 0) {
        chunks.push(value);
        loaded += value.length;
      }
    }
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.length;
    }
    return bytes;
  }

  async function storeVerifiedBytes(
    store: Cache,
    key: string,
    bytes: Uint8Array,
    sha: string | null | undefined
  ): Promise<void> {
    const blob = new Blob([bytes.buffer as ArrayBuffer], {
      type: "application/octet-stream",
    });
    const headers: Record<string, string> = {
      "Content-Type": "application/octet-stream",
      "Content-Length": String(blob.size),
    };
    if (sha) {
      headers["X-Verified-Sha256"] = sha;
    }
    await store
      .put(
        key,
        new Response(blob, {
          status: 200,
          statusText: "OK",
          headers,
        })
      )
      .catch(() => {});
  }

  async function fetchModelBytesSafe(
    model: OfflineModelId,
    baseUrl: string
  ): Promise<{ bytes: Uint8Array; variant: ModelVariant; fallbackReason?: string }> {
    const store = await openCache("audio-neural");

    if (model === "spleeter" || model === "mdx" || model === "kim") {
      const fastMeta =
        model === "spleeter" ? spleeterFastMeta : model === "mdx" ? mdxFastMeta : kimFastMeta;
      const variant: ModelVariant =
        model === "spleeter" ? "spleeter-wiener" : model === "mdx" ? "mdx-9703" : "kim-vocal2";
      const modelUrl = getSameOriginModelUrl(model, baseUrl);
      if (store) {
        const cached = await readCachedVerifiedBytes(store, modelUrl, fastMeta.sha256);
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
      if (fastMeta.sha256) {
        const actual = await computeSha256(bytes);
        if (actual !== fastMeta.sha256) {
          throw new Error(`Model checksum mismatch for ${model}`);
        }
      }
      if (store) {
        await storeVerifiedBytes(store, modelUrl, bytes, fastMeta.sha256);
      }
      return { bytes, variant };
    }

    const expectedSha = models[model].sha256;
    const sameOriginUrl = getSameOriginModelUrl(model, baseUrl);
    const hostedUrl = getHostedModelUrl(model);

    // Prefer native dynamic-INT8 MRX (mrx-dq.int8.onnx) when available
    let dqReason: string | undefined;
    if (model === "mrx") {
      const fastUrl = getSameOriginFastMrxUrl(baseUrl);
      if (store) {
        const fastCached = await readCachedVerifiedBytes(store, fastUrl, mrxDqMeta.sha256);
        if (fastCached) {
          return { bytes: fastCached, variant: "mrx-dq" };
        }
      }

      const fastRes = await fetchFn(fastUrl, { mode: "same-origin" }).catch(() => null);
      const fastCt = fastRes?.headers.get("content-type") || "";
      if (fastRes && fastRes.ok && !fastCt.includes("text/html")) {
        const fastBytes = await readResponseToBytes(fastRes);
        const fastActualSha = await computeSha256(fastBytes);
        if (fastActualSha === mrxDqMeta.sha256) {
          if (store) {
            await storeVerifiedBytes(store, fastUrl, fastBytes, mrxDqMeta.sha256);
          }
          return { bytes: fastBytes, variant: "mrx-dq" };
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

    const fallbackVariant: ModelVariant = model === "tiger" ? "tiger" : "mrx-legacy";

    if (store) {
      const cachedSame = await readCachedVerifiedBytes(store, sameOriginUrl, expectedSha);
      if (cachedSame) {
        return { bytes: cachedSame, variant: fallbackVariant, fallbackReason: dqReason };
      }
      const cachedHosted = await readCachedVerifiedBytes(store, hostedUrl, expectedSha);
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

  function wrapSeparateSession(real: OrtSession): SeparateSession {
    return {
      inputs: real.inputs.map((i) => ({
        name: i.name,
        dims: i.dims?.map((d) => (typeof d === "number" ? d : -1)),
      })),
      outputs: real.outputs.map((o) => ({ name: o.name })),
      run: (feeds) =>
        real.run(
          feeds as Parameters<OrtSession["run"]>[0]
        ) as ReturnType<SeparateSession["run"]>,
      // No-op free so separate() keeps the ONNX session alive across streaming chunks/windows.
      free() {},
    };
  }

  async function getOrCreateRealSession(
    model: OfflineModelId,
    device: "webgpu" | "wasm",
    baseUrl: string,
    lowRam = false,
    forceSingleThread = false,
    onStage?: (info: StageEventInfo) => void,
    slot: "main" | "cascade" = "main"
  ): Promise<OrtSession> {
    const key = `${model}:${device}:${lowRam ? "lr" : "std"}:${forceSingleThread ? "1t" : "mt"}:${baseUrl}`;
    const existing = slot === "cascade" ? cascadeSession : activeSession;
    if (existing?.key === key) {
      return existing.real;
    }

    if (slot === "cascade") {
      freeSessionEntry(cascadeSession);
      cascadeSession = null;
    } else {
      releaseActiveSession();
    }

    let wasmPaths: string | { mjs: string; wasm: string } = `${baseUrl}ort/`;
    let revokeBlob: (() => void) | null = null;
    if (device === "webgpu") {
      const wg = await resolveWebGpuWasm(baseUrl);
      wasmPaths = { mjs: wg.mjs, wasm: wg.wasm };
      revokeBlob = wg.revoke;
    }

    // WebGPU executes kernels on the GPU; forcing 1 WASM host thread avoids multi-GB
    // shared WebAssembly.Memory allocation on iOS Safari's asyncify WebGPU build.
    const desiredThreads =
      device === "webgpu"
        ? 1
        : resolveSafeWasmThreads(
            isCrossOriginIsolated(),
            getHardwareConcurrency(),
            lowRam,
            forceSingleThread
          );
    let actualThreads = desiredThreads;
    const tLoad = performance.now();

    try {
      const { bytes: modelBytes, variant, fallbackReason } = await fetchModelBytesSafe(
        model,
        baseUrl
      );
      if (fallbackReason) {
        onStage?.({
          stage: "fallback",
          backend: device,
          threads: desiredThreads,
          modelVariant: variant,
          fallbackFrom: "mrx-dq",
          fallbackTo: variant,
          reason: fallbackReason,
        });
      }
      onStage?.({
        stage: "model_load_start",
        backend: device,
        threads: desiredThreads,
        modelVariant: variant,
      });

      const sessionOptions = {
        enableCpuMemArena: false,
        enableMemPattern: false,
        // Compact native weights (spleeter-wiener, mdx-9703, mrx-dq) benefit cleanly from
        // full ONNX graph optimizations; legacy/tiger keep "disabled" to prevent ConstantFolding
        // expanding INT8 weights to Float32 (+485 MB spike).
        graphOptimizationLevel:
          variant === "spleeter-wiener" ||
          variant === "mdx-9703" ||
          variant === "kim-vocal2" ||
          variant === "mrx-dq"
            ? "all"
            : "disabled",
      };

      let real: OrtSession;
      try {
        real = await loadSession(modelBytes, {
          backend: device,
          threads: desiredThreads,
          sessionOptions,
          wasmPaths,
        });
      } catch (firstErr) {
        if (desiredThreads > 1 && device === "wasm") {
          actualThreads = 1;
          onStage?.({
            stage: "fallback",
            backend: "wasm",
            threads: 1,
            modelVariant: variant,
            fallbackFrom: `threads:${desiredThreads}`,
            fallbackTo: "threads:1",
            reason: firstErr instanceof Error ? firstErr.message : String(firstErr),
          });
          real = await loadSession(modelBytes, {
            backend: "wasm",
            threads: 1,
            sessionOptions,
            wasmPaths,
          });
        } else {
          throw firstErr;
        }
      }
      onStage?.({
        stage: "model_load_done",
        backend: device,
        threads: actualThreads,
        loadMs: Math.round(performance.now() - tLoad),
        modelVariant: variant,
      });
      const entry: SessionEntry = { key, real, revokeBlob };
      if (slot === "cascade") {
        cascadeSession = entry;
      } else {
        activeSession = entry;
      }
      return real;
    } catch (err) {
      revokeBlob?.();
      throw err;
    }
  }

  async function runChunkCore(params: {
    sliceData: Float32Array[];
    sampleRate: number;
    model: OfflineModelId;
    device: "webgpu" | "wasm";
    preset: "speech_sfx" | "speech_only";
    sfxGain: number;
    loudnorm: boolean;
    postCleanup: boolean;
    denoiseTta?: boolean;
    cascadeSpleeter?: boolean;
    lowRam: boolean;
    forceSingleThread: boolean;
    baseUrl: string;
    onStage?: (info: StageEventInfo) => void;
    onChunkProgress?: (chunk: number, totalChunks: number) => void;
  }): Promise<Float32Array[]> {
    if (params.model === "spleeter") {
      const session = await getOrCreateRealSession(
        "spleeter",
        params.device,
        params.baseUrl,
        params.lowRam,
        params.forceSingleThread,
        params.onStage
      );
      const clean = await separateSpleeterChunk(params.sliceData, {
        session,
        hfAirPreserve: true,
        maskPower: 1.15,
      });
      return mixAndNormalizeStems(clean, null, {
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: params.loudnorm,
        inPlace: true,
        postCleanup: params.postCleanup,
        sampleRate: params.sampleRate,
      });
    }

    if (params.model === "mdx" || params.model === "kim") {
      const session = await getOrCreateRealSession(
        params.model,
        params.device,
        params.baseUrl,
        params.lowRam,
        params.forceSingleThread,
        params.onStage
      );
      let clean = await separateMdxChunk(
        params.sliceData,
        params.model === "kim"
          ? {
              session,
              config: {
                nFft: kimFastMeta.nFft,
                hop: kimFastMeta.hop,
                dimF: kimFastMeta.dimF,
                dimT: kimFastMeta.dimT,
                compensate: kimFastMeta.compensate,
                denoiseTta: Boolean(params.denoiseTta),
              },
            }
          : { session, denoiseTta: Boolean(params.denoiseTta) }
      );
      if (params.model === "kim" && params.cascadeSpleeter) {
        try {
          const spleeterSession = await getOrCreateRealSession(
            "spleeter",
            params.device,
            params.baseUrl,
            params.lowRam,
            params.forceSingleThread,
            params.onStage,
            "cascade"
          );
          clean = await separateSpleeterChunk(clean, {
            session: spleeterSession,
            hfAirPreserve: true,
            maskPower: 1.15,
          });
        } catch (cascadeErr) {
          params.onStage?.({
            stage: "fallback",
            backend: params.device,
            threads: params.device === "webgpu" ? 1 : resolveSafeWasmThreads(
              isCrossOriginIsolated(),
              getHardwareConcurrency(),
              params.lowRam,
              params.forceSingleThread
            ),
            fallbackFrom: "kim+spleeter",
            fallbackTo: "kim",
            reason: cascadeErr instanceof Error ? cascadeErr.message : String(cascadeErr),
          });
        }
      }
      return mixAndNormalizeStems(clean, null, {
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: params.loudnorm,
        inPlace: true,
        postCleanup: params.postCleanup,
        sampleRate: params.sampleRate,
      });
    }

    // Fast fused Float32 MRX path with direct ort.Tensor.dispose()
    if (params.model === "mrx" && !customSeparateFn) {
      const session = await getOrCreateRealSession(
        "mrx",
        params.device,
        params.baseUrl,
        params.lowRam,
        params.forceSingleThread,
        params.onStage
      );
      const fused = await separateMrxChunkFused(params.sliceData, {
        session,
        preset: params.preset,
        sfxGain: params.sfxGain,
      });
      return mixAndNormalizeStems(fused, null, {
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: params.loudnorm,
        inPlace: true,
        postCleanup: params.postCleanup,
        sampleRate: params.sampleRate,
      });
    }

    const targets =
      params.preset === "speech_only" ? ["dialogue"] : ["dialogue", "effects"];
    const chunkOpts = params.model === "mrx" ? { chunk: 4, overlap: 0.5 } : {};
    const sepRes = await separateFn(params.sliceData, {
      sampleRate: params.sampleRate,
      model: params.model as "mrx" | "tiger",
      device: params.device,
      targets,
      ...chunkOpts,
      weights: `${params.baseUrl}models/`,
      session: async () =>
        wrapSeparateSession(
          await getOrCreateRealSession(
            params.model,
            params.device,
            params.baseUrl,
            params.lowRam,
            params.forceSingleThread,
            params.onStage
          )
        ),
      progress: params.onChunkProgress
        ? ({ chunk, totalChunks }) => params.onChunkProgress?.(chunk, totalChunks)
        : undefined,
    });

    return mixAndNormalizeStems(
      sepRes.stems.dialogue,
      sepRes.stems.effects ?? null,
      {
        preset: params.preset,
        sfxGain: params.sfxGain,
        loudnorm: params.loudnorm,
        inPlace: true,
        postCleanup: params.postCleanup,
        sampleRate: params.sampleRate,
      }
    );
  }

  async function prefetchModel(
    model: OfflineModelId,
    post: (payload: unknown, transfers?: Transferable[]) => void
  ): Promise<void> {
    const isSameOriginModel = model === "spleeter" || model === "mdx" || model === "kim";
    const url = isSameOriginModel
      ? getSameOriginModelUrl(model, getDefaultBaseUrl())
      : getHostedModelUrl(model);
    const store = await openCache("audio-neural");
    if (store) {
      const hit = await store.match(url);
      if (hit) {
        const len = Number(hit.headers.get("content-length") || 1);
        post({ type: "prefetch_progress", model, loaded: len, total: len });
        post({ type: "prefetch_done", model });
        return;
      }
    }

    const fetchOpts: RequestInit = isSameOriginModel
      ? { mode: "same-origin" }
      : { mode: "cors", credentials: "omit" };
    const res = await fetchFn(url, fetchOpts);
    if (!res.ok) {
      throw new Error(`Failed to download ${model} (${res.status})`);
    }
    const total = Number(res.headers.get("content-length")) || null;
    const reader = res.body?.getReader?.();
    let blob: Blob;
    if (reader) {
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (value && value.length > 0) {
          chunks.push(value);
          loaded += value.length;
          post({ type: "prefetch_progress", model, loaded, total });
        }
      }
      const parts: BlobPart[] = chunks.map(
        (c) => c.buffer.slice(c.byteOffset, c.byteOffset + c.byteLength) as ArrayBuffer
      );
      blob = new Blob(parts, { type: "application/octet-stream" });
    } else {
      blob = await res.blob();
      post({
        type: "prefetch_progress",
        model,
        loaded: blob.size,
        total: total || blob.size,
      });
    }
    if (store) {
      await store.put(
        url,
        new Response(blob, {
          status: 200,
          statusText: "OK",
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(blob.size),
          },
        })
      );
    }
    post({ type: "prefetch_done", model });
  }

  async function handleMessage(
    msg: WorkerRequest,
    post: (payload: unknown, transfers?: Transferable[]) => void
  ): Promise<void> {
    try {
      if (msg.type === "check_cache") {
        const status = await checkCacheStatus();
        post({ type: "cache_status", status });
        return;
      }

      if (msg.type === "prefetch") {
        await prefetchModel(msg.model, post);
        const status = await checkCacheStatus();
        post({ type: "cache_status", status });
        return;
      }

      if (msg.type === "release_session") {
        releaseActiveSession();
        post({ type: "session_released" });
        return;
      }

      if (msg.type === "separate_chunk") {
        const effectiveLowRam = Boolean(msg.lowRam ?? defaultIsLowRamDevice());
        const forceSingleThread = Boolean(msg.forceSingleThread);
        const useWebGpu = await shouldUseWebGpu(msg.model, effectiveLowRam, forceSingleThread);
        const isGpuConvOnly = msg.model === "mdx" || msg.model === "kim";
        let activeModel: OfflineModelId =
          isGpuConvOnly && !useWebGpu ? "spleeter" : msg.model;
        let backendUsed: "webgpu" | "wasm" = useWebGpu ? "webgpu" : "wasm";
        const reportStage = (info: StageEventInfo) => {
          post({ type: "stage", id: msg.id, ...info });
        };

        let finalChannels: Float32Array[];
        try {
          finalChannels = await runChunkCore({
            sliceData: msg.channelData,
            sampleRate: msg.sampleRate,
            model: activeModel,
            device: backendUsed,
            preset: msg.preset,
            sfxGain: msg.sfxGain,
            loudnorm: msg.loudnorm,
            postCleanup: msg.postCleanup ?? true,
            denoiseTta: Boolean(msg.denoiseTta),
            cascadeSpleeter: activeModel === "kim" && Boolean(msg.cascadeSpleeter),
            lowRam: effectiveLowRam,
            forceSingleThread,
            baseUrl: msg.baseUrl,
            onStage: reportStage,
          });
        } catch (err) {
          if (backendUsed === "webgpu") {
            webgpuFailedModels.add(activeModel);
            const nextModel: OfflineModelId =
              activeModel === "mdx" || activeModel === "kim" ? "spleeter" : activeModel;
            backendUsed = "wasm";
            reportStage({
              stage: "fallback",
              backend: "wasm",
              threads: resolveSafeWasmThreads(
                isCrossOriginIsolated(),
                getHardwareConcurrency(),
                effectiveLowRam,
                forceSingleThread
              ),
              fallbackFrom: `${activeModel}:webgpu`,
              fallbackTo: `${nextModel}:wasm`,
              reason: err instanceof Error ? err.message : String(err),
            });
            activeModel = nextModel;
            finalChannels = await runChunkCore({
              sliceData: msg.channelData,
              sampleRate: msg.sampleRate,
              model: activeModel,
              device: "wasm",
              preset: msg.preset,
              sfxGain: msg.sfxGain,
              loudnorm: msg.loudnorm,
              postCleanup: msg.postCleanup ?? true,
              denoiseTta: Boolean(msg.denoiseTta),
              cascadeSpleeter: false,
              lowRam: effectiveLowRam,
              forceSingleThread,
              baseUrl: msg.baseUrl,
              onStage: reportStage,
            });
          } else {
            throw err;
          }
        }

        const transfers = finalChannels.map((c) => c.buffer);
        post(
          {
            type: "chunk_done",
            id: msg.id,
            channelData: finalChannels,
            sampleRate: msg.sampleRate,
            backendUsed,
          },
          transfers
        );
        return;
      }

      if (msg.type === "separate") {
        const t0 = performance.now();
        const effectiveLowRam = Boolean(msg.lowRam ?? defaultIsLowRamDevice());
        const forceSingleThread = Boolean(msg.forceSingleThread);
        const useWebGpu = await shouldUseWebGpu(msg.model, effectiveLowRam, forceSingleThread);
        const isGpuConvOnly = msg.model === "mdx" || msg.model === "kim";
        let activeModel: OfflineModelId =
          isGpuConvOnly && !useWebGpu ? "spleeter" : msg.model;
        let backendUsed: "webgpu" | "wasm" = useWebGpu ? "webgpu" : "wasm";
        const reportStage = (info: StageEventInfo) => {
          post({ type: "stage", id: msg.id, ...info });
        };

        const separateWindowWithFallback = async (
          sliceData: Float32Array[],
          winIndex: number,
          totalWindows: number,
          applyLoudnorm: boolean
        ) => {
          const basePct = 22 + (winIndex / totalWindows) * 64;
          const winSpan = 64 / totalWindows;
          const reportChunk = (chunk: number, totalChunks: number) => {
            const frac = (chunk - 0.5) / Math.max(1, totalChunks);
            const pct = Math.min(86, Math.round(basePct + frac * winSpan));
            post({
              type: "progress",
              id: msg.id,
              pct,
              detail: "Removing music…",
            });
          };

          try {
            return await runChunkCore({
              sliceData,
              sampleRate: msg.sampleRate,
              model: activeModel,
              device: backendUsed,
              preset: msg.preset,
              sfxGain: msg.sfxGain,
              loudnorm: applyLoudnorm,
              postCleanup: true,
              denoiseTta: Boolean(msg.denoiseTta),
              cascadeSpleeter: activeModel === "kim" && Boolean(msg.cascadeSpleeter),
              lowRam: effectiveLowRam,
              forceSingleThread,
              baseUrl: msg.baseUrl,
              onStage: reportStage,
              onChunkProgress: reportChunk,
            });
          } catch (err) {
            if (backendUsed === "webgpu") {
              webgpuFailedModels.add(activeModel);
              const nextModel: OfflineModelId =
                activeModel === "mdx" || activeModel === "kim" ? "spleeter" : activeModel;
              backendUsed = "wasm";
              reportStage({
                stage: "fallback",
                backend: "wasm",
                threads: resolveSafeWasmThreads(
                  isCrossOriginIsolated(),
                  getHardwareConcurrency(),
                  effectiveLowRam,
                  forceSingleThread
                ),
                fallbackFrom: `${activeModel}:webgpu`,
                fallbackTo: `${nextModel}:wasm`,
                reason: err instanceof Error ? err.message : String(err),
              });
              activeModel = nextModel;
              post({
                type: "progress",
                id: msg.id,
                pct: Math.round(basePct),
                detail: "Removing music…",
              });
              return await runChunkCore({
                sliceData,
                sampleRate: msg.sampleRate,
                model: activeModel,
                device: "wasm",
                preset: msg.preset,
                sfxGain: msg.sfxGain,
                loudnorm: applyLoudnorm,
                postCleanup: true,
                denoiseTta: Boolean(msg.denoiseTta),
                cascadeSpleeter: false,
                lowRam: effectiveLowRam,
                forceSingleThread,
                baseUrl: msg.baseUrl,
                onStage: reportStage,
                onChunkProgress: reportChunk,
              });
            }
            throw err;
          }
        };

        try {
          const totalFrames = msg.channelData[0]?.length ?? 0;
          const numChannels = msg.channelData.length;
          const winSec =
            activeModel === "spleeter" || activeModel === "tiger"
              ? 11.88
              : activeModel === "kim"
                ? 11.12
                : activeModel === "mdx"
                  ? 5.94
                  : WINDOW_SEC;
          const ovSec = activeModel === "tiger" ? 1.0 : OVERLAP_SEC;
          const windowFrames = Math.round(winSec * msg.sampleRate);
          const overlapFrames = Math.round(ovSec * msg.sampleRate);

          let finalChannels: Float32Array[];

          if (totalFrames <= windowFrames + overlapFrames) {
            finalChannels = await separateWindowWithFallback(
              msg.channelData,
              0,
              1,
              msg.loudnorm
            );
          } else {
            const step = Math.max(1, windowFrames - overlapFrames);
            const starts: number[] = [];
            for (let s = 0; s < totalFrames; s += step) {
              starts.push(s);
              if (s + windowFrames >= totalFrames) break;
            }

            finalChannels = Array.from(
              { length: numChannels },
              () => new Float32Array(totalFrames)
            );

            for (let w = 0; w < starts.length; w++) {
              const start = starts[w];
              const end = Math.min(totalFrames, start + windowFrames);
              const sliceData = msg.channelData.map((ch) => ch.subarray(start, end));

              const mixedWindow = await separateWindowWithFallback(
                sliceData,
                w,
                starts.length,
                false
              );

              const fadeIn = w > 0 ? overlapFrames : 0;
              const fadeOut = w < starts.length - 1 ? overlapFrames : 0;
              crossfadeWindowInto(finalChannels, mixedWindow, start, fadeIn, fadeOut);

              if (w < starts.length - 1) {
                await sleep(15);
              }
            }

            for (let ch = 0; ch < msg.channelData.length; ch++) {
              msg.channelData[ch] = new Float32Array(0);
            }

            if (msg.loudnorm) {
              finalChannels = mixAndNormalizeStems(finalChannels, null, {
                preset: "speech_only",
                sfxGain: 0,
                loudnorm: true,
                inPlace: true,
                postCleanup: false,
                sampleRate: msg.sampleRate,
              });
            }
          }

          const elapsedSec = Number(((performance.now() - t0) / 1000).toFixed(2));
          const transfers = finalChannels.map((c) => c.buffer);
          const modelUsedLabel =
            activeModel === "spleeter"
              ? "Spleeter-Wiener (FP16)"
              : activeModel === "kim"
                ? msg.cascadeSpleeter
                  ? "Kim Vocal 2 + Spleeter (FP16)"
                  : "Kim Vocal 2 MDX (FP16)"
                : activeModel === "mdx"
                  ? "UVR MDX-Net 9703 (FP16)"
                  : activeModel === "tiger"
                    ? "TIGER-DnR (INT8)"
                    : "MRX-DnR (INT8)";
          post(
            {
              type: "done",
              id: msg.id,
              channelData: finalChannels,
              sampleRate: msg.sampleRate,
              modelUsed: modelUsedLabel,
              backendUsed,
              elapsedSec,
            },
            transfers
          );
        } finally {
          releaseActiveSession();
        }
      }
    } catch (err) {
      post({
        type: "error",
        id:
          msg.type === "separate" || msg.type === "separate_chunk"
            ? msg.id
            : undefined,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }

  return {
    handleMessage,
    releaseActiveSession,
    hasActiveSession: () => Boolean(activeSession),
  };
}
