import separate, {
  type Session as SeparateSession,
} from "@audio/neural-separate";
import { crossfadeWindowInto, mixAndNormalizeStems } from "../lib/audioMath.ts";
import {
  getModelEntry,
  type ModelVariant,
  type OfflineModelId,
} from "../lib/modelsManifest.ts";
import { isMobileOrIos } from "../lib/platform.ts";
import { createAuxSessionPool } from "./auxSessions.ts";
import { clearFastFftCache } from "./fastFft.ts";
import { runGtcrnRestorerInPlace } from "./gtcrnRestorer.ts";
import { clearMdxEnginePool } from "./mdxFastEngine.ts";
import { runMdxFamilyChunk } from "./mdxRunner.ts";
import {
  defaultComputeSha256,
  prefetchModelToCache,
  resolveWebGpuWasmFromCacheOrFetch,
} from "./modelCache.ts";
import {
  type CacheCheckResult,
  createModelFetcher,
  getHostedModelUrl,
  getSameOriginFastMrxUrl,
  getSameOriginModelUrl,
  getSameOriginVadUrl,
} from "./modelFetcher.ts";
import { clearMrxEnginePool, separateMrxChunkFused } from "./mrxFastEngine.ts";
import { detectMusicActivity } from "./musicActivityDetector.ts";
import { createOrtSession, type OrtSession, type WebGpuSessionOptions } from "./ortSession.ts";
import { clearSmoothFftCache } from "./smoothFft.ts";
import { clearSpleeterEnginePool, separateSpleeterChunk } from "./spleeterFastEngine.ts";
import { runSileroVadGateInPlace } from "./vadGate.ts";

export type { CacheCheckResult, ModelVariant, OfflineModelId };
export {
  getHostedModelUrl,
  getSameOriginFastMrxUrl,
  getSameOriginModelUrl,
  getSameOriginVadUrl,
};

/**
 * Release all cached STFT/FFT scratch buffers and pooled Float32Arrays across worker engines.
 */
export function clearEnginePools(): void {
  clearMdxEnginePool();
  clearSpleeterEnginePool();
  clearMrxEnginePool();
  clearFastFftCache();
  clearSmoothFftCache();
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
  | { type: "check_cache"; id?: string }
  | { type: "prefetch"; id?: string; model: OfflineModelId }
  | { type: "release_session"; id?: string }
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
      vadGate?: boolean;
      smartBypass?: boolean;
      voicePolish?: boolean;
      prevHadMusic?: boolean;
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
      vadGate?: boolean;
      smartBypass?: boolean;
      voicePolish?: boolean;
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
      webgpuOptions?: WebGpuSessionOptions;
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
  loadVadSession?: (baseUrl: string) => Promise<OrtSession | null>;
  loadMadSession?: (baseUrl: string) => Promise<OrtSession | null>;
  loadGtcrnSession?: (baseUrl: string) => Promise<OrtSession | null>;
  resolveWebGpuWasm?: (
    baseUrl: string
  ) => Promise<{ mjs: string; wasm: string; revoke: () => void }>;
}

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
  return isMobileOrIos();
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
    const entry = getModelEntry(model);
    if (!entry.supportsWebGpu) return false;
    if (!entry.bundled) {
      return !effectiveLowRam && (await hasWebGpu());
    }
    return hasWebGpu();
  }

  interface SessionEntry {
    key: string;
    real: OrtSession;
    revokeBlob: (() => void) | null;
  }

  let activeSession: SessionEntry | null = null;
  let cascadeSession: SessionEntry | null = null;
  const auxPool = createAuxSessionPool({
    loadSession: loadSession as never,
    fetchFn,
    openCache,
    computeSha256,
    hasInjectedLoadSession: Boolean(deps.loadSession),
    hasCustomFetchFn: Boolean(deps.fetchFn),
    loadVadSessionOverride: deps.loadVadSession,
    loadMadSessionOverride: deps.loadMadSession,
    loadGtcrnSessionOverride: deps.loadGtcrnSession,
  });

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
    auxPool.releaseAll();
    clearEnginePools();
  }

  async function resolveWebGpuWasm(
    baseUrl: string
  ): Promise<{ mjs: string; wasm: string; revoke: () => void }> {
    if (deps.resolveWebGpuWasm) {
      return deps.resolveWebGpuWasm(baseUrl);
    }
    return resolveWebGpuWasmFromCacheOrFetch({
      baseUrl,
      matchAnyCache,
      fetchFn,
      openCache,
    });
  }

  const { checkCacheStatus, fetchModelBytesSafe } = createModelFetcher({
    fetchFn,
    openCache,
    getDefaultBaseUrl,
    computeSha256,
    detectWebGpu,
  });

  async function finalizeMixedChunk(
    dialogue: Float32Array[],
    effects: Float32Array[] | null,
    opts: {
      preset: "speech_sfx" | "speech_only";
      sfxGain: number;
      loudnorm: boolean;
      postCleanup: boolean;
      vadGate?: boolean;
      voicePolish?: boolean;
      sampleRate: number;
      baseUrl: string;
    }
  ): Promise<Float32Array[]> {
    const useVad = opts.postCleanup && opts.preset === "speech_only" && (opts.vadGate ?? true);
    const usePolish = opts.postCleanup && opts.preset === "speech_only" && (opts.voicePolish ?? false);
    const [vadSess, gtcrnSess] = await Promise.all([
      useVad ? auxPool.getOrCreateVadSession(opts.baseUrl) : Promise.resolve(null),
      usePolish ? auxPool.getOrCreateGtcrnSession(opts.baseUrl) : Promise.resolve(null),
    ]);
    let out = mixAndNormalizeStems(dialogue, effects, {
      preset: opts.preset,
      sfxGain: opts.sfxGain,
      loudnorm: vadSess || gtcrnSess ? false : opts.loudnorm,
      inPlace: true,
      postCleanup: opts.postCleanup,
      skipSoftBleedGate: Boolean(vadSess),
      sampleRate: opts.sampleRate,
    });
    if (gtcrnSess) {
      await runGtcrnRestorerInPlace(out, opts.sampleRate, gtcrnSess);
    }
    if (vadSess) {
      await runSileroVadGateInPlace(out, opts.sampleRate, vadSess);
    }
    if ((vadSess || gtcrnSess) && opts.loudnorm) {
      out = mixAndNormalizeStems(out, null, {
        preset: "speech_only",
        sfxGain: 0,
        loudnorm: true,
        inPlace: true,
        postCleanup: false,
        sampleRate: opts.sampleRate,
      });
    }
    return out;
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

      const manifestEntry = getModelEntry(model);
      const isFastVariant = variant === manifestEntry.fastVariant?.variant;
      const graphOpt = isFastVariant
        ? manifestEntry.fastVariant!.graphOptimizationLevel
        : manifestEntry.graphOptimizationLevel;
      const sessionOptions = {
        enableCpuMemArena: false,
        enableMemPattern: device === "webgpu" && manifestEntry.enableWebGpuMemPattern,
        // Compact native weights benefit cleanly from full ONNX graph optimizations;
        // legacy/tiger keep "disabled" to prevent ConstantFolding expanding INT8 weights (+485 MB).
        graphOptimizationLevel: graphOpt,
      };
      const isFixedTileMdx =
        (model === "mdx" || model === "kim" || model === "vocft" || model === "insthq5") &&
        Boolean(manifestEntry.mdx);
      const isNonWebKitBrowser =
        typeof navigator !== "undefined" &&
        !/iphone|ipad|ipod/i.test(navigator.userAgent || "") &&
        !("WebKitCSSMatrix" in globalThis && !/chrome|edg/i.test(navigator.userAgent || ""));
      const webgpuOptions: WebGpuSessionOptions | undefined =
        device === "webgpu"
          ? {
              ...(manifestEntry.preferredWebGpuLayout
                ? { preferredLayout: manifestEntry.preferredWebGpuLayout }
                : {}),
              validationMode: "disabled",
              ...(isFixedTileMdx && isNonWebKitBrowser ? { enableGraphCapture: true } : {}),
            }
          : undefined;

      let real: OrtSession;
      try {
        real = await loadSession(modelBytes, {
          backend: device,
          threads: desiredThreads,
          sessionOptions,
          webgpuOptions,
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
    vadGate?: boolean;
    smartBypass?: boolean;
    voicePolish?: boolean;
    prevHadMusic?: boolean;
    denoiseTta?: boolean;
    cascadeSpleeter?: boolean;
    lowRam: boolean;
    forceSingleThread: boolean;
    baseUrl: string;
    onStage?: (info: StageEventInfo) => void;
    onChunkProgress?: (chunk: number, totalChunks: number) => void;
  }): Promise<{ channelData: Float32Array[]; chunkAction: "passthrough" | "mute" | "separate" }> {
    if ((params.smartBypass ?? true) && !customSeparateFn) {
      const [madSession, vadSession] = await Promise.all([
        auxPool.getOrCreateMadSession(params.baseUrl),
        params.preset === "speech_only"
          ? auxPool.getOrCreateVadSession(params.baseUrl)
          : Promise.resolve(null),
      ]);
      if (madSession) {
        const decision = await detectMusicActivity(params.sliceData, params.sampleRate, {
          madSession,
          vadSession,
          preset: params.preset,
          prevHadMusic: params.prevHadMusic,
        });
        if (decision.action === "passthrough") {
          const out = mixAndNormalizeStems(params.sliceData, null, {
            preset: params.preset,
            sfxGain: 0,
            loudnorm: params.loudnorm,
            inPlace: true,
            postCleanup: false,
            sampleRate: params.sampleRate,
          });
          return { channelData: out, chunkAction: "passthrough" };
        }
        if (decision.action === "mute") {
          const floorGain = Math.pow(10, -52 / 20);
          for (let ch = 0; ch < params.sliceData.length; ch++) {
            const arr = params.sliceData[ch];
            for (let i = 0; i < arr.length; i++) arr[i] *= floorGain;
          }
          return { channelData: params.sliceData, chunkAction: "mute" };
        }
      }
    }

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
      return {
        channelData: await finalizeMixedChunk(clean, null, {
          preset: "speech_only",
          sfxGain: 0,
          loudnorm: params.loudnorm,
          postCleanup: params.postCleanup,
          vadGate: params.vadGate,
          voicePolish: params.voicePolish,
          sampleRate: params.sampleRate,
          baseUrl: params.baseUrl,
        }),
        chunkAction: "separate",
      };
    }

    if (params.model === "roformer") {
      const { createDesktopRoformerSession, separateRoformerChunk } = await import(
        "./roformerLocalEngine.ts"
      );
      let rofSess = activeSession?.key === "roformer:webgpu" ? activeSession.real : null;
      if (!rofSess) {
        activeSession?.real.free();
        const handle = await createDesktopRoformerSession(params.baseUrl);
        rofSess = handle.session;
        activeSession = { key: "roformer:webgpu", real: rofSess, revokeBlob: null };
      }
      const clean = await separateRoformerChunk(params.sliceData, rofSess, {
        sampleRate: params.sampleRate,
      });
      return {
        channelData: await finalizeMixedChunk(clean, null, {
          preset: "speech_only",
          sfxGain: 0,
          loudnorm: params.loudnorm,
          postCleanup: params.postCleanup,
          vadGate: params.vadGate,
          voicePolish: params.voicePolish,
          sampleRate: params.sampleRate,
          baseUrl: params.baseUrl,
        }),
        chunkAction: "separate",
      };
    }

    if (
      params.model === "mdx" ||
      params.model === "kim" ||
      params.model === "vocft" ||
      params.model === "dual_prior" ||
      params.model === "scnet"
    ) {
      const clean = await runMdxFamilyChunk({
        sliceData: params.sliceData,
        sampleRate: params.sampleRate,
        model: params.model,
        device: params.device,
        baseUrl: params.baseUrl,
        lowRam: params.lowRam,
        forceSingleThread: params.forceSingleThread,
        denoiseTta: params.denoiseTta,
        cascadeSpleeter: params.cascadeSpleeter,
        getOrCreateSession: (m, dev, baseUrl, lowRam, force1, slot) =>
          getOrCreateRealSession(
            m,
            dev,
            baseUrl,
            lowRam,
            force1,
            params.onStage,
            slot === "cascade" ? "cascade" : "main"
          ),
        onCascadeFallback: (reason) => {
          params.onStage?.({
            stage: "fallback",
            backend: params.device,
            threads:
              params.device === "webgpu"
                ? 1
                : resolveSafeWasmThreads(
                    isCrossOriginIsolated(),
                    getHardwareConcurrency(),
                    params.lowRam,
                    params.forceSingleThread
                  ),
            fallbackFrom: "kim+spleeter",
            fallbackTo: "kim",
            reason,
          });
        },
      });
      return {
        channelData: await finalizeMixedChunk(clean, null, {
          preset: "speech_only",
          sfxGain: 0,
          loudnorm: params.loudnorm,
          postCleanup: params.postCleanup,
          vadGate: params.vadGate,
          voicePolish: params.voicePolish,
          sampleRate: params.sampleRate,
          baseUrl: params.baseUrl,
        }),
        chunkAction: "separate",
      };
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
        musicInhibit: 1.5,
      });
      return {
        channelData: await finalizeMixedChunk(fused, null, {
          preset: params.preset,
          sfxGain: 0,
          loudnorm: params.loudnorm,
          postCleanup: params.postCleanup,
          vadGate: params.vadGate,
          voicePolish: params.voicePolish,
          sampleRate: params.sampleRate,
          baseUrl: params.baseUrl,
        }),
        chunkAction: "separate",
      };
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

    return {
      channelData: await finalizeMixedChunk(
        sepRes.stems.dialogue,
        sepRes.stems.effects ?? null,
        {
          preset: params.preset,
          sfxGain: params.sfxGain,
          loudnorm: params.loudnorm,
          postCleanup: params.postCleanup,
          vadGate: params.vadGate,
          voicePolish: params.voicePolish,
          sampleRate: params.sampleRate,
          baseUrl: params.baseUrl,
        }
      ),
      chunkAction: "separate",
    };
  }

  async function prefetchModel(
    model: OfflineModelId,
    post: (payload: unknown, transfers?: Transferable[]) => void,
    id?: string
  ): Promise<void> {
    const targets: OfflineModelId[] = model === "dual_prior" ? ["vocft", "insthq5"] : [model];
    for (const targetModel of targets) {
      await prefetchModelToCache({
        model: targetModel,
        baseUrl: getDefaultBaseUrl(),
        hostedUrl: getHostedModelUrl(targetModel),
        fetchFn,
        openCache,
        post,
        id,
      });
    }
  }

  async function handleMessage(
    msg: WorkerRequest,
    post: (payload: unknown, transfers?: Transferable[]) => void
  ): Promise<void> {
    try {
      if (msg.type === "check_cache") {
        const status = await checkCacheStatus();
        post({ type: "cache_status", id: msg.id, status });
        return;
      }

      if (msg.type === "prefetch") {
        await prefetchModel(msg.model, post, msg.id);
        const status = await checkCacheStatus();
        post({ type: "cache_status", id: msg.id, status });
        return;
      }

      if (msg.type === "release_session") {
        releaseActiveSession();
        post({ type: "session_released", id: msg.id });
        return;
      }

      if (msg.type === "separate_chunk" || msg.type === "separate") {
        const effectiveLowRam = Boolean(msg.lowRam ?? defaultIsLowRamDevice());
        const forceSingleThread = Boolean(msg.forceSingleThread);
        const useWebGpu = await shouldUseWebGpu(msg.model, effectiveLowRam, forceSingleThread);
        const isGpuConvOnly = getModelEntry(msg.model).webGpuOnly;
        let activeModel: OfflineModelId =
          isGpuConvOnly && !useWebGpu ? "spleeter" : msg.model;
        let backendUsed: "webgpu" | "wasm" = useWebGpu ? "webgpu" : "wasm";
        const reportStage = (info: StageEventInfo) => {
          post({ type: "stage", id: msg.id, ...info });
        };

        const runWithFallback = async (params: {
          sliceData: Float32Array[];
          applyLoudnorm: boolean;
          postCleanup: boolean;
          prevHadMusic?: boolean;
          onChunkProgress?: (chunk: number, totalChunks: number) => void;
          onBeforeRetry?: () => void;
        }): Promise<{ channelData: Float32Array[]; chunkAction: "passthrough" | "mute" | "separate" }> => {
          const invoke = (model: OfflineModelId, device: "webgpu" | "wasm", allowCascade: boolean) =>
            runChunkCore({
              sliceData: params.sliceData,
              sampleRate: msg.sampleRate,
              model,
              device,
              preset: msg.preset,
              sfxGain: msg.sfxGain,
              loudnorm: params.applyLoudnorm,
              postCleanup: params.postCleanup,
              vadGate: msg.vadGate,
              smartBypass: msg.smartBypass,
              voicePolish: msg.voicePolish,
              prevHadMusic: params.prevHadMusic,
              denoiseTta: Boolean(msg.denoiseTta),
              cascadeSpleeter: allowCascade && model === "kim" && Boolean(msg.cascadeSpleeter),
              lowRam: effectiveLowRam,
              forceSingleThread,
              baseUrl: msg.baseUrl,
              onStage: reportStage,
              onChunkProgress: params.onChunkProgress,
            });

          try {
            return await invoke(activeModel, backendUsed, true);
          } catch (err) {
            if (backendUsed !== "webgpu") {
              throw err;
            }
            let lastErr: unknown = err;
            webgpuFailedModels.add(activeModel);

            // Try fast MDX on WebGPU before dropping all the way to WASM when Kim WebGPU fails.
            if (activeModel === "kim" && !webgpuFailedModels.has("mdx")) {
              reportStage({
                stage: "fallback",
                backend: "webgpu",
                threads: 1,
                fallbackFrom: "kim:webgpu",
                fallbackTo: "mdx:webgpu",
                reason: lastErr instanceof Error ? lastErr.message : String(lastErr),
              });
              activeModel = "mdx";
              params.onBeforeRetry?.();
              try {
                return await invoke("mdx", "webgpu", false);
              } catch (mdxErr) {
                webgpuFailedModels.add("mdx");
                lastErr = mdxErr;
              }
            }

            const nextModel: OfflineModelId =
              activeModel === "roformer" || activeModel === "dual_prior"
                ? "scnet"
                : activeModel === "vocft" || activeModel === "mdx" || activeModel === "kim"
                  ? "spleeter"
                  : activeModel;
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
              reason: lastErr instanceof Error ? lastErr.message : String(lastErr),
            });
            activeModel = nextModel;
            params.onBeforeRetry?.();
            return await invoke(activeModel, "wasm", false);
          }
        };

        if (msg.type === "separate_chunk") {
          const res = await runWithFallback({
            sliceData: msg.channelData,
            applyLoudnorm: msg.loudnorm,
            postCleanup: msg.postCleanup ?? true,
            prevHadMusic: msg.prevHadMusic,
          });
          const transfers = res.channelData.map((c) => c.buffer);
          post(
            {
              type: "chunk_done",
              id: msg.id,
              channelData: res.channelData,
              sampleRate: msg.sampleRate,
              backendUsed,
              chunkAction: res.chunkAction,
            },
            transfers
          );
          return;
        }

        const t0 = performance.now();
        let prevHadMusic = false;
        const separateWindowWithFallback = async (
          sliceData: Float32Array[],
          winIndex: number,
          totalWindows: number,
          applyLoudnorm: boolean
        ) => {
          const basePct = 22 + (winIndex / totalWindows) * 64;
          const winSpan = 64 / totalWindows;
          const res = await runWithFallback({
            sliceData,
            applyLoudnorm,
            postCleanup: true,
            prevHadMusic,
            onChunkProgress: (chunk, totalChunks) => {
              const frac = (chunk - 0.5) / Math.max(1, totalChunks);
              const pct = Math.min(86, Math.round(basePct + frac * winSpan));
              post({
                type: "progress",
                id: msg.id,
                pct,
                detail: "Removing music…",
              });
            },
            onBeforeRetry: () => {
              post({
                type: "progress",
                id: msg.id,
                pct: Math.round(basePct),
                detail: "Removing music…",
              });
            },
          });
          prevHadMusic = res.chunkAction !== "passthrough";
          return res.channelData;
        };

        try {
          const totalFrames = msg.channelData[0]?.length ?? 0;
          const numChannels = msg.channelData.length;
          const activeEntry = getModelEntry(activeModel);
          const winSec = effectiveLowRam
            ? activeEntry.windowSec.lowRam
            : activeEntry.windowSec.standard;
          const ovSec = effectiveLowRam
            ? activeEntry.overlapSec.lowRam
            : activeEntry.overlapSec.standard;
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
          const activeMeta = getModelEntry(activeModel);
          const modelUsedLabel =
            msg.cascadeSpleeter && activeMeta.cascadeDisplayLabel
              ? activeMeta.cascadeDisplayLabel
              : activeMeta.displayLabel;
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
        id: msg.id,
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
