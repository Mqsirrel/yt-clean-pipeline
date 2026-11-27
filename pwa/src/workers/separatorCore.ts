import separate, {
  models,
  REVISIONS,
  type Session as SeparateSession,
} from "@audio/neural-separate";
import { crossfadeWindowInto, mixAndNormalizeStems } from "../lib/audioMath.ts";
import { separateMrxChunkFused } from "./mrxFastEngine.ts";
import { createOrtSession, type OrtSession } from "./ortSession.ts";

export type OfflineModelId = "mrx" | "tiger";

export interface CacheCheckResult {
  mrx: boolean;
  tiger: boolean;
  webgpu: boolean;
}

export interface StageEventInfo {
  stage: "model_load_start" | "model_load_done";
  backend: "webgpu" | "wasm";
  threads: number;
  loadMs?: number;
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
      lowRam?: boolean;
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
      lowRam?: boolean;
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
  lowRam = false
): number {
  if (lowRam || !crossOriginIsolated) return 1;
  const cores =
    Number.isFinite(hardwareConcurrency) && hardwareConcurrency > 0
      ? hardwareConcurrency
      : 2;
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
  const preset = models[model];
  const rev = REVISIONS[model];
  return `https://huggingface.co/${preset.repo}/resolve/${rev}/${preset.file}`;
}

export function getSameOriginModelUrl(model: OfflineModelId, baseUrl: string): string {
  const preset = models[model];
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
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

async function defaultHasWebGpuAdapter(): Promise<boolean> {
  try {
    const nav = globalThis.navigator as Navigator & {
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

  let activeSession: {
    key: string;
    real: OrtSession;
    revokeBlob: (() => void) | null;
  } | null = null;

  function releaseActiveSession(): void {
    if (!activeSession) return;
    try {
      activeSession.real.free();
    } catch {
      // Ignore double-free errors
    }
    try {
      activeSession.revokeBlob?.();
    } catch {
      // Ignore URL revoke errors
    }
    activeSession = null;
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
    const webgpu = await hasWebGpu();
    const store = await openCache("audio-neural");
    if (!store) {
      return { mrx: false, tiger: false, webgpu };
    }
    const baseUrl = getDefaultBaseUrl();
    const [mrxSame, mrxHosted, tigerSame, tigerHosted] = await Promise.all([
      store.match(getSameOriginModelUrl("mrx", baseUrl)),
      store.match(getHostedModelUrl("mrx")),
      store.match(getSameOriginModelUrl("tiger", baseUrl)),
      store.match(getHostedModelUrl("tiger")),
    ]);
    return {
      mrx: Boolean(mrxSame || mrxHosted),
      tiger: Boolean(tigerSame || tigerHosted),
      webgpu,
    };
  }

  async function fetchModelBytesSafe(
    model: OfflineModelId,
    baseUrl: string
  ): Promise<Uint8Array> {
    const expectedSha = models[model].sha256;
    const sameOriginUrl = getSameOriginModelUrl(model, baseUrl);
    const hostedUrl = getHostedModelUrl(model);
    const store = await openCache("audio-neural");

    if (store) {
      const hitSame = await store.match(sameOriginUrl);
      const hitHosted = hitSame ? null : await store.match(hostedUrl);
      const hit = hitSame || hitHosted;
      const hitKey = hitSame ? sameOriginUrl : hostedUrl;
      if (hit) {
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
              hitKey,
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
        await store.delete(hitKey).catch(() => {});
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

    // Never call res.clone() inside Worker on iOS Safari; read into Uint8Array once.
    let bytes: Uint8Array;
    const reader = res.body?.getReader?.();
    if (reader) {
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
      bytes = new Uint8Array(loaded);
      let offset = 0;
      for (const c of chunks) {
        bytes.set(c, offset);
        offset += c.length;
      }
    } else {
      bytes = new Uint8Array(await res.arrayBuffer());
    }

    if (expectedSha) {
      const actual = await computeSha256(bytes);
      if (actual !== expectedSha) {
        throw new Error(`Model checksum mismatch for ${model}`);
      }
    }

    if (store) {
      const blob = new Blob([bytes.buffer as ArrayBuffer], {
        type: "application/octet-stream",
      });
      const headers: Record<string, string> = {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(blob.size),
      };
      if (expectedSha) {
        headers["X-Verified-Sha256"] = expectedSha;
      }
      await store
        .put(
          sameOriginUrl,
          new Response(blob, {
            status: 200,
            statusText: "OK",
            headers,
          })
        )
        .catch(() => {});
    }

    return bytes;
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
    onStage?: (info: StageEventInfo) => void
  ): Promise<OrtSession> {
    const key = `${model}:${device}:${lowRam ? "lr" : "std"}:${baseUrl}`;
    if (activeSession?.key === key) {
      return activeSession.real;
    }

    releaseActiveSession();

    let wasmPaths: string | { mjs: string; wasm: string } = `${baseUrl}ort/`;
    let revokeBlob: (() => void) | null = null;
    if (device === "webgpu") {
      const wg = await resolveWebGpuWasm(baseUrl);
      wasmPaths = { mjs: wg.mjs, wasm: wg.wasm };
      revokeBlob = wg.revoke;
    }

    const desiredThreads = resolveSafeWasmThreads(
      isCrossOriginIsolated(),
      getHardwareConcurrency(),
      lowRam
    );
    let actualThreads = desiredThreads;
    onStage?.({ stage: "model_load_start", backend: device, threads: desiredThreads });
    const tLoad = performance.now();

    const sessionOptions = {
      enableCpuMemArena: false,
      enableMemPattern: false,
      graphOptimizationLevel: "disabled",
    };

    try {
      const modelBytes = await fetchModelBytesSafe(model, baseUrl);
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
      });
      activeSession = { key, real, revokeBlob };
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
    lowRam: boolean;
    baseUrl: string;
    onStage?: (info: StageEventInfo) => void;
    onChunkProgress?: (chunk: number, totalChunks: number) => void;
  }): Promise<Float32Array[]> {
    // Fast fused Float32 MRX path with direct ort.Tensor.dispose()
    if (params.model === "mrx" && !customSeparateFn) {
      const session = await getOrCreateRealSession(
        "mrx",
        params.device,
        params.baseUrl,
        params.lowRam,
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
      model: params.model,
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
    const url = getHostedModelUrl(model);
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

    const res = await fetchFn(url, { mode: "cors", credentials: "omit" });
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
        const useWebGpu = !effectiveLowRam && msg.model === "tiger" && (await hasWebGpu());
        let backendUsed: "webgpu" | "wasm" = useWebGpu ? "webgpu" : "wasm";
        const reportStage = (info: StageEventInfo) => {
          post({ type: "stage", id: msg.id, ...info });
        };

        let finalChannels: Float32Array[];
        try {
          finalChannels = await runChunkCore({
            sliceData: msg.channelData,
            sampleRate: msg.sampleRate,
            model: msg.model,
            device: backendUsed,
            preset: msg.preset,
            sfxGain: msg.sfxGain,
            loudnorm: msg.loudnorm,
            postCleanup: msg.postCleanup ?? true,
            lowRam: effectiveLowRam,
            baseUrl: msg.baseUrl,
            onStage: reportStage,
          });
        } catch (err) {
          if (backendUsed === "webgpu") {
            backendUsed = "wasm";
            finalChannels = await runChunkCore({
              sliceData: msg.channelData,
              sampleRate: msg.sampleRate,
              model: msg.model,
              device: "wasm",
              preset: msg.preset,
              sfxGain: msg.sfxGain,
              loudnorm: msg.loudnorm,
              postCleanup: msg.postCleanup ?? true,
              lowRam: effectiveLowRam,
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
        const useWebGpu = !effectiveLowRam && msg.model === "tiger" && (await hasWebGpu());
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
              model: msg.model,
              device: backendUsed,
              preset: msg.preset,
              sfxGain: msg.sfxGain,
              loudnorm: applyLoudnorm,
              postCleanup: true,
              lowRam: effectiveLowRam,
              baseUrl: msg.baseUrl,
              onStage: reportStage,
              onChunkProgress: reportChunk,
            });
          } catch (err) {
            if (backendUsed === "webgpu") {
              backendUsed = "wasm";
              post({
                type: "progress",
                id: msg.id,
                pct: Math.round(basePct),
                detail: "Removing music…",
              });
              return await runChunkCore({
                sliceData,
                sampleRate: msg.sampleRate,
                model: msg.model,
                device: "wasm",
                preset: msg.preset,
                sfxGain: msg.sfxGain,
                loudnorm: applyLoudnorm,
                postCleanup: true,
                lowRam: effectiveLowRam,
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
          const winSec = msg.model === "tiger" ? 12.0 : WINDOW_SEC;
          const ovSec = msg.model === "tiger" ? 1.0 : OVERLAP_SEC;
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
          post(
            {
              type: "done",
              id: msg.id,
              channelData: finalChannels,
              sampleRate: msg.sampleRate,
              modelUsed: msg.model === "tiger" ? "TIGER-DnR (INT8)" : "MRX-DnR (INT8)",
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
